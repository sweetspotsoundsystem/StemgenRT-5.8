"""Occupy the existing second Bass pass with a routed and optionally polarity-inverted mixture."""
import torch

from . import drum_conditioned_bass as cascade

SCHEMA = "polarity-reused-bass-v1"
ARMS = ("refit", "flipped_donor", "ordinary_reuse", "flipped_reuse")
ROUTED = ("ordinary_reuse", "flipped_reuse")
FLIPPED = ("flipped_donor", "flipped_reuse")


def conditioned_input(mix, drums, gate, arm):
    if arm not in ARMS:
        raise ValueError("Unknown second-pass Bass conditioning")
    reduced = mix - (gate * drums if arm in ROUTED else drums)
    return -reduced if arm in FLIPPED else reduced


def difference(second, first, output_gate, arm):
    if arm not in ARMS:
        raise ValueError("Unknown second-pass Bass readout")
    physical = -second if arm in FLIPPED else second
    delta = physical - first
    return delta if arm in ROUTED else output_gate * delta


@torch.inference_mode()
def signals(peers, mix, device, arms):
    drums = cascade.stream(peers["drums"], mix, device)
    vocals = cascade.stream(peers["vocals"], mix, device)
    first = cascade.stream(peers["bass"], mix, device)
    gate = cascade.activity(mix, first, device)[:, None]
    directions = {}
    for arm in arms:
        second = cascade.stream(peers["bass"], conditioned_input(mix, drums, gate, arm), device)
        directions[arm] = difference(second, first, gate, arm)
    return first, drums, vocals, directions


def load_weights(p, path, digest, plan_sha, device):
    return cascade.calibrated(p, path, digest, device, plan_sha256=plan_sha, expected_schema=SCHEMA, expected_arms=ARMS)


@torch.inference_mode()
def render(peers, mix, device, weight, arm):
    original, drums, vocals, directions = signals(peers, mix, device, (arm,))
    bass = original + float(weight) * directions[arm]
    return torch.stack((drums, bass, vocals, mix - ((drums + bass) + vocals)), 1)
