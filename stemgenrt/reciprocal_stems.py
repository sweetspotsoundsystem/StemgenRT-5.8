"""Re-separate Drums and Bass from mixes with the other estimated stem removed."""
import torch

from . import checkpoint, drum_conditioned_bass as cascade
from .peer_readout_training import sha

ARMS = ("drums_only", "reciprocal")
KINDS = ("ordinary", "solo", "absent", "drum_solo", "drum_absent")
SCHEMA = "reciprocal-drums-bass-v1"


@torch.inference_mode()
def signals(peers, mixture, device, bass_gain):
    drums = cascade.stream(peers["drums"], mixture, device)
    vocals = cascade.stream(peers["vocals"], mixture, device)
    bass, reduced = cascade.stream(peers["bass"], torch.cat((mixture, mixture-drums)), device).split(len(mixture))
    bass_gate = cascade.activity(mixture, bass, device)[:, None]
    teacher = bass + bass_gain * (bass_gate * (reduced - bass))
    del reduced, bass_gate
    reverse = cascade.stream(peers["drums"], mixture-bass, device)
    drum_gate = cascade.activity(mixture, drums, device)[:, None]
    return drums, bass, vocals, teacher, drum_gate * (reverse-drums)


def mix_stems(mixture, drums, bass, vocals, correction, weights):
    overall, routed = weights
    drums = drums + overall * correction
    bass = bass - routed * correction
    return torch.stack((drums, bass, vocals, mixture - ((drums + bass) + vocals)), dim=1)


def solve(gram, rhs):
    """Minimize x'Gx-2h'x on the drum-only edge and on 0 <= v <= u <= 1."""
    if gram.device.type != "cuda" or rhs.device != gram.device or gram.dtype != torch.float64 or rhs.dtype != torch.float64:
        raise ValueError("Fit the reciprocal coefficients on CUDA in float64")
    if gram.shape != (2, 2) or rhs.shape != (2,) or not torch.isfinite(gram).all() or not torch.isfinite(rhs).all():
        raise ValueError("Invalid calibration geometry")
    gram = (gram + gram.T) * .5
    scale = gram.abs().max().clamp_min(1e-30)
    if torch.linalg.eigvalsh(gram)[0] < -1e-10 * scale:
        raise ValueError("Nonconvex calibration statistics")
    origin = torch.zeros_like(rhs)
    both = torch.ones_like(rhs)
    drum = torch.stack((both[0], origin[1]))

    def on_edge(start, direction):
        curvature = direction @ gram @ direction
        slope = direction @ (rhs - gram @ start)
        amount = torch.where(curvature > 1e-30, (slope/curvature.clamp_min(1e-30)).clamp(0, 1), (slope > 0).double())
        return start + amount * direction

    edge = on_edge(origin, drum)
    candidates = [edge, on_edge(origin, both), on_edge(drum, both-drum)]
    if torch.linalg.det(gram) > 1e-14 * scale.square():
        interior = torch.linalg.solve(gram, rhs)
        if 0 <= interior[1] <= interior[0] <= 1:
            candidates.append(interior)
    options = torch.stack(candidates)
    losses = ((options @ gram) * options - 2 * options * rhs).sum(1)
    return {"drums_only": edge, "reciprocal": options[torch.argmin(losses)]}


def load_weights(plan, path, digest, plan_digest, device):
    if sha(path) != digest:
        raise ValueError("Changed reciprocal checkpoint")
    record = torch.load(path, map_location="cpu", weights_only=True)
    if (record["schema"] != plan["schema"] or record["schema"] != SCHEMA or record["plan_sha256"] != plan_digest
            or record["device"] != "cuda:0" or record["peers"] != plan["peers"] or record["teacher"] != plan["teacher"]):
        raise ValueError("Wrong reciprocal model identity")
    weights = record["weights"]
    if (tuple(weights) != ARMS or checkpoint.state_sha256(weights) != record["state_sha256"]
            or any(v.dtype != torch.float64 or v.shape != (2,) or not 0 <= v[1] <= v[0] <= 1 for v in weights.values())
            or weights["drums_only"][1] != 0):
        raise ValueError("Invalid reciprocal coefficients")
    return {arm: w.to(device) for arm, w in weights.items()}


@torch.inference_mode()
def render(peers, mixture, device, bass_gain, weights):
    drums, _, vocals, teacher, correction = signals(peers, mixture, device, bass_gain)
    return mix_stems(mixture, drums, teacher, vocals, correction, weights.float().cpu())
