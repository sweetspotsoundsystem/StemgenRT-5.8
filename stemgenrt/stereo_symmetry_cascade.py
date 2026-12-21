"""Average inverse-mapped native cascade predictions under exact stereo symmetries."""
import math

import numpy as np
import torch

from . import checkpoint, drum_conditioned_bass as cascade
from .peer_readout_training import sha

SCHEMA = "stereo-symmetry-cascade-v1"
GROUPS = {"swap": ("identity", "swap"), "polarity": ("identity", "polarity"),
          "group": ("identity", "swap", "polarity", "swap_polarity")}


def transform(samples, operation):
    if operation not in GROUPS["group"] or samples.shape[-2] != 2:
        raise ValueError("Expected stereo samples and a registered symmetry")
    if operation in ("swap", "swap_polarity"):
        samples = samples.flip((-2,)) if isinstance(samples, torch.Tensor) else np.flip(samples, axis=-2)
    return -samples if operation in ("polarity", "swap_polarity") else samples


@torch.inference_mode()
def branches(peers, mix, device, gain, operations):
    """Apply each self-inverse change before separation and once again on its physical outputs."""
    members = {}
    for op in operations:
        wave = transform(mix, op)
        first, drums, vocals, change = cascade.outputs(peers, wave, device)
        bass = first + gain * change["second_pass"]
        members[op] = tuple(transform(t, op) for t in (drums, bass, vocals))
        if op == "identity":
            parent = (drums, first, vocals)
        del change, wave
    return parent, members


def direction(fields, group):
    baseline = fields["identity"].double()
    others = [fields[op].double() - baseline for op in GROUPS[group][1:]]
    return sum(others) / len(GROUPS[group])


def complete(mix, first_three):
    drums, bass, vocals = first_three.unbind(1)
    return torch.stack((drums, bass, vocals, mix - ((drums + bass) + vocals)), 1)


def fit_strength(moments):
    if moments.device.type != "cuda" or moments.shape != (2,) or moments.dtype != torch.float64:
        raise ValueError("Fit stereo symmetry strength in float64 on CUDA")
    curvature, cross = moments
    if not torch.isfinite(moments).all() or curvature < 0:
        raise ArithmeticError("Invalid curvature of stereo symmetry objective")
    return torch.where(curvature > 1e-30, (-cross / curvature.clamp_min(1e-30)).clamp(0, 1), torch.zeros_like(cross))


def load_weights(plan, path, digest, plan_sha, device):
    if sha(path) != digest:
        raise ValueError("Changed symmetry checkpoint")
    obj = torch.load(path, map_location="cpu", weights_only=True)
    weights = obj["weights"]
    if (obj["schema"] != plan["schema"] or obj["schema"] != SCHEMA or obj["plan_sha256"] != plan_sha
            or obj["peers"] != plan["peers"] or obj["teacher"] != plan["teacher"] or obj["device"] != "cuda:0"
            or tuple(weights) != tuple(GROUPS) or checkpoint.state_sha256(weights) != obj["state_sha256"]
            or any(w.shape != () or w.dtype != torch.float64 or not 0 <= float(w) <= 1 for w in weights.values())):
        raise ValueError("Invalid symmetry calibration or parent identity")
    return {k: w.to(device) for k, w in weights.items()}


@torch.inference_mode()
def render(peers, mix, device, gain, strength, arm):
    if arm not in GROUPS or not 0 <= float(strength) <= 1:
        raise ValueError("Expected a calibrated stereo symmetry arm")
    _, sources = branches(peers, mix, device, gain, GROUPS[arm])
    result = torch.empty((len(mix), 4, 2, mix.shape[-1]), dtype=torch.float32)
    for left in range(0, mix.shape[-1], cascade.BLOCK):
        section = slice(left, left + cascade.BLOCK)
        fields = {op: torch.stack([t[..., section].to(device) for t in children], 1) for op, children in sources.items()}
        merged = (fields["identity"].double() + float(strength) * direction(fields, arm)).float()
        result[..., section] = complete(mix[..., section].to(device), merged).cpu()
    return result


class StereoSymmetrySession:
    """Apply one shared second-pass ONNX session with independent streaming state per symmetry."""
    def __init__(self, session, info, group, strength):
        if (info.get("arm") != "second_pass" or info.get("graph_alignment_samples") != 256
                or info.get("sample_rate") != 44100 or info.get("hop_samples") != 128
                or group not in GROUPS or not math.isfinite(strength) or not 0 <= strength <= 1):
            raise ValueError("Incompatible graph or symmetry setting")
        self.session, self.contract = session, info["interface"]
        self.operations, self.strength = GROUPS[group], float(strength)
        self.reset()

    def reset(self):
        self.states = {op: [np.zeros(shape, np.float32) for shape in self.contract["input_shapes"][2:]] for op in self.operations}
        self.pending = [np.zeros((1, 2, 128), np.float32) for _ in range(2)]

    def step(self, chunk, valid):
        if chunk.shape != (1, 2, 128) or chunk.dtype != np.float32 or not isinstance(valid, (int, np.integer)) or not 0 <= valid <= 128:
            raise ValueError("Expected one float32 stereo hop and its valid sample count")
        physical = self.pending[0]
        next_input = chunk.copy()
        next_input[..., valid:] = 0
        fields, states = {}, {}
        for op in self.operations:
            inputs = [np.ascontiguousarray(transform(next_input, op)), np.array([valid], np.float32), *self.states[op]]
            result = self.session.run(None, dict(zip(self.contract["input_names"], inputs, strict=True)))
            fields[op] = transform(result[0][:, :3], op).astype(np.float64)
            states[op] = result[1:]
        original = fields["identity"]
        delta = sum(fields[op] - original for op in self.operations[1:]) / len(self.operations)
        merged = (original + self.strength * delta).astype(np.float32)
        drums, bass, vocals = (merged[:, i] for i in range(3))
        self.pending = [self.pending[1], next_input]
        self.states = states
        return np.concatenate((merged, (physical - ((drums + bass) + vocals))[:, None]), axis=1)
