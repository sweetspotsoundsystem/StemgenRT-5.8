"""Constrain the two-pass Bass prediction's distance to the mixture on each physical hop."""
import torch
from torch.nn import functional as F

from . import checkpoint, drum_conditioned_bass as cascade
from .peer_readout_training import sha

SCHEMA = "hopwise-isolated-bass-v1"
RADII_DB = {"strict":0., "relaxed":.05}
STRENGTHS = (0., .5, 1., 1.5, 2.)
BOUNDS_MUTE = False
ARMS = tuple(RADII_DB)


def _hops(wave):
    return F.pad(wave, (0, (-wave.shape[-1]) % cascade.HOP)).unflatten(-1, (-1,cascade.HOP))


def energy(difference):
    return _hops(difference.double()).square().sum((1,3))


def project(mix, parent, proposal, radius_db):
    """Project stereo hops jointly, using only physical samples in a partial tail."""
    if (mix.ndim != 3 or mix.shape[1] != 2 or mix.shape[-1] == 0 or mix.shape != parent.shape
            or mix.shape != proposal.shape or any(x.dtype != torch.float32 for x in (mix,parent,proposal))
            or parent.device != mix.device or proposal.device != mix.device or radius_db not in RADII_DB.values()):
        raise ValueError("Expected equal stereo float32 waveforms and a registered radius")
    center = _hops(mix.double())
    offset = _hops(proposal.double()) - center
    power = offset.square().sum((1,3),keepdim=True)
    limit = (_hops(parent.double())-center).square().sum((1,3),keepdim=True) * (10**(radius_db/10))
    scale = (limit / power.clamp_min(torch.finfo(torch.float64).tiny)).clamp(max=1).sqrt()
    projected = (center + scale * offset).float()
    rounded = torch.where(power > limit, projected, _hops(proposal))
    # A double-precision boundary point can round just outside the ball in float32.
    rounded_power = (rounded.double()-center).square().sum((1,3),keepdim=True)
    inward = torch.nextafter(rounded, _hops(mix))
    corrected = torch.where(rounded_power > limit, inward, rounded)
    corrected_power = (corrected.double()-center).square().sum((1,3),keepdim=True)
    result = torch.where(corrected_power <= limit, corrected, _hops(parent))
    return result.flatten(-2)[...,:mix.shape[-1]]


def load_weights(plan, path, digest, plan_sha, device, *, expected_schema=SCHEMA, expected_arms=ARMS):
    if sha(path) != digest:
        raise ValueError("Changed projected Bass checkpoint")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved["schema"] != expected_schema or plan["schema"] != expected_schema or saved["device"] != "cuda:0"
            or saved["plan_sha256"] != plan_sha or saved["peers"] != plan["peers"] or saved["teacher"] != plan["teacher"]):
        raise ValueError("Unexpected projected Bass training lineage")
    weights = saved["weights"]
    if (tuple(weights) != tuple(expected_arms) or checkpoint.state_sha256(weights) != saved["state_sha256"]
            or any(x.shape != () or x.dtype != torch.float64 or float(x) not in STRENGTHS for x in weights.values())):
        raise ValueError("Invalid fitted correction strengths")
    return {k:x.to(device) for k,x in weights.items()}


@torch.inference_mode()
def render(peers, mix, gain, strength, arm, device, *, projector=project):
    if arm not in RADII_DB or float(strength) not in STRENGTHS:
        raise ValueError("Unregistered Bass projection")
    bass, drums, vocals, directions = cascade.outputs(peers,mix,device)
    refined = torch.empty_like(bass)
    for left in range(0,mix.shape[-1],cascade.BLOCK):
        region = slice(left,left+cascade.BLOCK)
        m = mix[...,region].to(device)
        b = bass[...,region].to(device)
        correction = gain * directions["second_pass"][...,region].to(device)
        refined[...,region] = projector(m,b,b+float(strength)*correction,RADII_DB[arm]).cpu()
    return torch.stack((drums,refined,vocals,mix-((drums+refined)+vocals)),1)
