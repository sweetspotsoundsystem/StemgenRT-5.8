"""Recover missed vocals from the established cascade's residual Other waveform."""
import numpy as np
import torch

from . import checkpoint, drum_conditioned_bass as cascade, residual_mining
from .peer_readout_training import read, sha

SCHEMA = "residual-vocal-only-v1"
ARMS = ("constant", "activity")
CONTROL = "frozen_vocal"


@torch.inference_mode()
def base_signals(peers, mix, device, bass_gain, *, block=None):
    options = {} if block is None else {"block": block}
    first, drums, vocals, directions = cascade.outputs(peers, mix, device, **options)
    bass = first + bass_gain * directions["second_pass"]
    residual = mix - ((drums + bass) + vocals)
    return drums, first, bass, vocals, residual


@torch.inference_mode()
def signals(peers, mix, device, bass_gain, arms=ARMS):
    if not arms or not set(arms) <= {*ARMS, CONTROL}:
        raise ValueError("Unknown vocal residual model")
    drums, first, bass, vocals, residual = base_signals(peers, mix, device, bass_gain)
    second = cascade.stream(peers["vocals"], residual, device)
    moves = {name: second for name in arms}
    if "activity" in moves:
        moves["activity"] = cascade.activity(mix, vocals, device)[:, None] * second
    return drums, first, bass, vocals, moves


def frozen_gain(p, device):
    ref = p["mining_control"]
    if sha(ref["plan"]) != ref["plan_sha256"]:
        raise ValueError("Changed original residual-mining plan")
    previous = read(ref["plan"])
    if previous["peers"] != p["peers"] or previous["teacher"] != p["teacher"]:
        raise ValueError("Different source models in the frozen control")
    return residual_mining.load_weights(previous, ref["checkpoint"], ref["checkpoint_sha256"],
                                        ref["plan_sha256"], device)["raw"][2]


def load_weights(p, path, digest, plan_sha, device):
    if sha(path) != digest:
        raise ValueError("Changed vocal residual checkpoint")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    weights = saved["weights"]
    if (p["schema"] != SCHEMA or saved["schema"] != SCHEMA or saved["plan_sha256"] != plan_sha
            or saved["peers"] != p["peers"] or saved["teacher"] != p["teacher"]
            or saved["control"] != p["mining_control"] or saved["device"] != "cuda:0"
            or tuple(weights) != (*ARMS, CONTROL) or checkpoint.state_sha256(weights) != saved["state_sha256"]
            or any(w.shape != () or w.dtype != torch.float64 or not 0 <= w.item() <= 1 for w in weights.values())
            or not torch.equal(weights[CONTROL], frozen_gain(p, "cpu"))):
        raise ValueError("Invalid vocal residual gains or checkpoint lineage")
    return {a: w.to(device) for a, w in weights.items()}


@torch.inference_mode()
def render(peers, mix, device, bass_gain, weights, arm):
    drums, _, bass, voice, moves = signals(peers, mix, device, bass_gain, (arm,))
    vocals = voice + float(weights[arm]) * moves[arm]
    return torch.stack((drums, bass, vocals, mix - ((drums + bass) + vocals)), 1)


class ResidualVocalSession(residual_mining.ResidualMiningSession):
    """Compose a two-hop cascade and one partitioned Vocals specialist with explicit flush."""
    def __init__(self, base, base_info, child, partition, parent_info, arm, weight):
        inputs = child.get_inputs()
        if (arm not in (*ARMS, CONTROL) or partition.get("source") != "vocals"
                or partition.get("parent_sha256") != parent_info["onnx_sha256"]
                or partition.get("input_names") != [v.name for v in inputs]
                or partition.get("output_names") != [v.name for v in child.get_outputs()]
                or partition.get("state_count") != len(inputs) - 1):
            raise ValueError("Mismatched vocal partition or composition")
        interface = dict(input_names=partition["input_names"], input_shapes=[v.shape for v in inputs])
        self.vocal_arm = arm
        self.fade = (.5 - .5 * np.cos(np.arange(cascade.HOP) * np.pi / (cascade.HOP - 1))).astype(np.float32)
        super().__init__(base, base_info, child, parent_info | {"interface": interface}, "raw", [0, 0, weight])

    def reset(self):
        super().reset()
        self.powers = np.zeros((16, 3), np.float64)
        self.position = 0
        self.previous_gate = np.float32(0)

    def combine(self, base, delta, wave, valid):
        extra = delta[:, 0]
        if self.vocal_arm == "activity":
            mixture, voice, remaining = np.sqrt(self.powers.mean(0))
            denom = max(mixture, 1e-8)
            present = np.clip((np.array([voice, remaining]) / denom - .02) / .08, 0., 1.)
            current = np.float32(present.prod() * np.clip((mixture - .002) / .008, 0., 1.))
            gate = self.previous_gate + (current - self.previous_gate) * self.fade
            extra = gate * extra
            self.previous_gate = current
            vocals = base[:, 2].copy()
            vocals[..., valid:] = 0
            sources = np.stack((wave, vocals, wave - vocals)).astype(np.float64)
            self.powers[self.position] = np.square(sources).mean((1, 2, 3))
            self.position = (self.position + 1) % len(self.powers)
        result = base.copy()
        result[:, 2] += self.weights[2] * extra
        return result
