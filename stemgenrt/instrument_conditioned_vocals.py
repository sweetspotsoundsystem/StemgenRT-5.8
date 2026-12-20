"""Refine Vocals after removing estimated instruments while retaining the confirmed Bass estimate."""
import torch

from . import checkpoint, drum_conditioned_bass as cascade
from .peer_readout_training import sha

SCHEMA = "instrument-conditioned-vocals-v1"
ARMS = ("remove_drums", "remove_drums_bass")
KINDS = ("ordinary", "vocal_solo", "vocal_absent", "bass_solo", "bass_absent")
PROPORTIONS = (.80, .075, .075, .025, .025)


def conditioning(mixture,drums,original_bass,arm):
    if mixture.shape != drums.shape or mixture.shape != original_bass.shape:
        raise ValueError("Mixture and independent stems must have the same physical geometry")
    reduced = mixture-drums
    if arm=="remove_drums":
        return reduced
    if arm=="remove_drums_bass":
        return reduced-original_bass
    raise ValueError("Unknown vocal conditioning assignment")


@torch.inference_mode()
def signals(peers,mixture,device,bass_gain,arms=ARMS):
    drums=cascade.stream(peers["drums"],mixture,device)
    original,after=cascade.stream(peers["bass"],torch.cat((mixture,mixture-drums)),device).split(len(mixture))
    protected=cascade.activity(mixture,original,device)
    bass=original+bass_gain*(protected[:,None]*(after-original))
    del after,protected
    voice=cascade.stream(peers["vocals"],mixture,device)
    gate=cascade.activity(mixture,voice,device)[:,None]
    moves={}
    for arm in arms:
        strip=conditioning(mixture,drums,original,arm)
        moves[arm]=gate*(cascade.stream(peers["vocals"],strip,device)-voice)
    return drums,original,bass,voice,moves


def load_weights(plan,path,digest,plan_sha,device):
    if sha(path)!=digest:raise ValueError("Changed calibrated vocal weights")
    saved=torch.load(path,map_location="cpu",weights_only=True)
    if (saved["schema"]!=SCHEMA or saved["schema"]!=plan["schema"] or saved["plan_sha256"]!=plan_sha or saved["peers"]!=plan["peers"]
            or saved["teacher"]!=plan["teacher"] or saved["device"]!="cuda:0"):
        raise ValueError("Wrong checkpoint lineage or training device")
    weights=saved["weights"]
    if tuple(weights)!=ARMS or checkpoint.state_sha256(weights)!=saved["state_sha256"] or any(
            v.shape!=() or v.dtype!=torch.float64 or not 0<=v.item()<=1 for v in weights.values()):
        raise ValueError("Invalid instrumental conditioning coefficients")
    return {arm:w.to(device) for arm,w in weights.items()}


@torch.inference_mode()
def render(peers,wav,device,bass_gain,weights,arm):
    drums,_,bass,voice,moves=signals(peers,wav,device,bass_gain,(arm,))
    vocal=voice+float(weights[arm])*moves[arm]
    return torch.stack((drums,bass,vocal,wav-((drums+bass)+vocal)),1)
