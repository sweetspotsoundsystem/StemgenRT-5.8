"""Guard a fixed Bass transfer using two distances and a second frozen separator.

The input is one complete offline interval. The accompanying callable, if
needed, must warm the joint model on the same real history before returning
its aligned Drums, Bass, Vocals and Other estimates on this interval.
"""
import hashlib
import math

import torch

from . import bass_spectrum_agreement as spectrum
from .cuda_block_replay import identical
from .rhythm_measurements import power

ARMS = ("strong", "large", "both_distances", "same", "joint_only", "joint")
LARGE = .10
QUIET = .01
FIELDS = ("input", "bass", "other", "residual", "other_to_input", "residual_to_input",
          "drums", "vocals", "dry_low", "bass_low")
JOINT = ("joint_drums", "joint_vocals", "joint_sha256", "repeat_sha256")


def number(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0.


def large_proposal(data):
    if (any(not number(data[k]) for k in FIELDS) or data["dry_low"] > 1. or data["bass_low"] > 1.):
        raise ValueError("Invalid destination measurements")
    trigger = (data["input"] >= spectrum.MIN_ENERGY and data["dry_low"] < .5
               and data["bass_low"] < .5)
    return trigger, trigger and data["bass"] > LARGE*data["input"]


def decide(data):
    if set(data) != set(FIELDS + JOINT):
        raise ValueError("Missing or extra destination evidence")
    trigger, large = large_proposal(data)
    if large:
        digest = data["joint_sha256"]
        if (not number(data["joint_drums"]) or not number(data["joint_vocals"])
                or type(digest) is not str or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest) or digest != data["repeat_sha256"]):
            raise ValueError("Missing, changed or invalid joint playback")
        peer = data["joint_drums"] + data["joint_vocals"] <= QUIET*data["input"]
    else:
        if any(data[k] is not None for k in JOINT):
            raise ValueError("Do not treat an unused joint estimate as evidence")
        peer = False
    same = data["drums"] + data["vocals"] <= QUIET*data["input"]
    close = large and data["residual_to_input"] <= data["other_to_input"]
    quiet = data["residual"] <= data["other"]
    return dict(strong=trigger, large=large, both_distances=close and quiet,
                same=close and (quiet or same), joint_only=close and peer,
                joint=close and (quiet or peer))


def fingerprint(x):
    return hashlib.sha256(x.detach().contiguous().cpu().numpy()).hexdigest()


@torch.inference_mode()
def assess(dry, sources, reference):
    """Use no stem labels, ground truth, tracking state or fitted thresholds."""
    if (dry.shape != (1, 2, spectrum.LENGTH) or not callable(reference)
            or dry.requires_grad or sources.requires_grad):
        raise ValueError("Expected one frozen stereo interval and a joint reference")
    low, bass_low, flags = spectrum.describe(dry, sources)
    proposal = spectrum.transfer(dry, sources, flags["strong"], "strong")
    d, b, v, o = sources.unbind(1)
    candidate = proposal[:, 3]
    info = dict(input=power(dry).item(), bass=power(b).item(), other=power(o).item(),
                residual=power(candidate).item(), other_to_input=power(o.double()-dry.double()).item(),
                residual_to_input=power(candidate.double()-dry.double()).item(),
                drums=power(d).item(), vocals=power(v).item(), dry_low=low.item(), bass_low=bass_low.item(),
                **dict.fromkeys(JOINT))
    trigger, large = large_proposal(info)
    if trigger != bool(flags["strong"]):
        raise ArithmeticError("Changed spectrum gate")
    if large:
        primary = None
        for j in range(2):
            value = reference()
            if (not isinstance(value, torch.Tensor) or value.shape != sources.shape
                    or value.device != dry.device or value.dtype != dry.dtype or value.requires_grad
                    or not torch.isfinite(value).all()):
                raise ValueError("Invalid aligned joint estimate")
            if not j:
                primary = value.clone()
                info.update(joint_drums=power(primary[:, 0]).item(), joint_vocals=power(primary[:, 2]).item(),
                            joint_sha256=fingerprint(primary))
            else:
                if not identical(value, primary):
                    raise ArithmeticError("Joint estimate changed on repeat")
                info["repeat_sha256"] = fingerprint(value)
    return proposal, info, decide(info)


@torch.inference_mode()
def apply(dry, sources, reference, arm="joint"):
    """Return a fresh output only for the supplied interval. Leave all other samples to the caller."""
    if arm not in ARMS:
        raise ValueError("Unknown destination rule")
    proposal, _, decisions = assess(dry, sources, reference)
    return proposal if decisions[arm] else sources.clone()
