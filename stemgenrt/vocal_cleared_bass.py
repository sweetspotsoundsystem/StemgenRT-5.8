"""Clear estimated Vocals and Drums from the input of the existing second Bass pass."""
import math

import torch
from torch.nn import functional as F

from . import checkpoint, drum_conditioned_bass as cascade
from .peer_readout_training import sha

SCHEMA = "vocal-cleared-bass-v1"
LEVELS = (0., .25, .5, .75, 1.)
CANDIDATES = ("full_voice", "upper_voice")
CONTROLS = ("drums_only", "voice_only", "oracle_voice")
DEPLOYABLE = (*CANDIDATES, "drums_only", "voice_only")
SETTINGS = {"drums_only": ("full_voice", 0.),
            **{f"{arm}_{i}": (arm, level) for arm in CANDIDATES for i, level in enumerate(LEVELS) if i},
            "voice_only": ("voice_only", 1.), "oracle_voice": ("oracle_voice", 1.)}
TAPS = 256


def low_kernel(device):
    ticks = torch.arange(TAPS, dtype=torch.float64, device=device)
    coef = torch.exp((-2 * math.pi * 150 / 44100) * ticks)
    return (coef / coef.sum()).flip(0).float().reshape(1, 1, -1)


def upper_chunk(voice, history, kernel):
    if voice.ndim != 3 or voice.shape[1] != 2 or voice.shape[-1] == 0:
        raise ValueError("Require physical stereo vocal samples")
    joined = torch.cat((history, voice), -1)
    low = F.conv1d(joined.reshape(-1, 1, joined.shape[-1]), kernel).reshape_as(voice)
    return voice - low, joined[..., 1 - TAPS:].contiguous()


def upper_voice(voice, device):
    history = torch.zeros((len(voice),2,TAPS-1),device=device,dtype=torch.float32)
    kernel = low_kernel(device)
    out = torch.empty_like(voice, device="cpu")
    for left in range(0,voice.shape[-1],cascade.BLOCK):
        sl = slice(left,left+cascade.BLOCK)
        high,history = upper_chunk(voice[...,sl].to(device), history, kernel)
        out[...,sl] = high.cpu()
    return out


def reduced(mix, drums, voice, level, mode):
    if mode not in ("full_voice","upper_voice","voice_only","oracle_voice"):
        raise ValueError("Unknown vocal-removal mode")
    residual = mix if mode == "voice_only" else mix - drums
    return residual if level == 0. else residual - level * voice


@torch.inference_mode()
def signals(peers, mix, device, settings, reference=None):
    drums = cascade.stream(peers["drums"],mix,device)
    voice = cascade.stream(peers["vocals"],mix,device)
    original = cascade.stream(peers["bass"],mix,device)
    gate = cascade.activity(mix,original,device)[:,None]
    high = upper_voice(voice,device) if any(k=="upper_voice" and v for k,v in settings.values()) else None
    directions, cache = {}, {}
    for name,(mode,level) in settings.items():
        if level not in LEVELS or mode=="oracle_voice" and (reference is None or reference.shape!=mix.shape):
            raise ValueError("Unexpected removal fraction or absent diagnostic reference")
        key = ("full_voice",0.) if level == 0. and mode != "voice_only" else (mode,level)
        if key not in cache:
            donor = reference if mode=="oracle_voice" else high if mode=="upper_voice" else voice
            physical = reduced(mix,drums,donor,level,mode)
            cache[key] = gate * (cascade.stream(peers["bass"],physical,device) - original)
        directions[name] = cache[key]
    return original, drums, voice, directions


def select(linear, quadratic, blends):
    if (linear.device.type!="cuda" or quadratic.device!=linear.device or blends.device!=linear.device
            or any(w.dtype!=torch.float64 or w.shape!=(len(SETTINGS),) for w in (linear,quadratic,blends))):
        raise ValueError("Select vocal-removal fractions on the registered float64 CUDA objective")
    risks = 2*blends*linear + blends.square()*quadratic
    if not torch.isfinite(risks).all() or (quadratic<0).any():
        raise ArithmeticError("Invalid nested calibration risks")
    keys=list(SETTINGS)
    chosen={}
    for arm in CANDIDATES:
        group=["drums_only",*[f"{arm}_{i}" for i in range(1,len(LEVELS))]]
        ids=torch.tensor([keys.index(k) for k in group],device=linear.device)
        chosen[arm]=group[int(torch.argmin(risks[ids]))]
    chosen.update({k:k for k in CONTROLS})
    return chosen,risks


def load_selection(p,path,digest,plan_sha,device):
    if sha(path)!=digest:
        raise ValueError("Changed vocal-cleared Bass checkpoint")
    store=torch.load(path,map_location="cpu",weights_only=True)
    params=store["parameters"]
    if (p["schema"]!=SCHEMA or store["schema"]!=SCHEMA or store["plan_sha256"]!=plan_sha or store["device"]!="cuda:0"
            or store["peers"]!=p["peers"] or store["teacher"]!=p["teacher"] or store["runtime"]!=p["training_runtime"]
            or checkpoint.state_sha256(params)!=store["state_sha256"] or tuple(params)!=(*CANDIDATES,*CONTROLS)):
        raise ValueError("Invalid vocal-cleared Bass lineage or tensor identity")
    settings, blends = {},{}
    for arm,w in params.items():
        if w.shape!=(2,) or w.dtype!=torch.float64 or float(w[0]) not in LEVELS or not 0<=float(w[1])<=1:
            raise ValueError("Invalid vocal-cleared input or output gain")
        if arm in CONTROLS and float(w[0])!=SETTINGS[arm][1]:
            raise ValueError("The fixed vocal-removal control changed")
        level=float(w[0])
        mode=arm if arm in CANDIDATES else SETTINGS[arm][0]
        settings[arm]=(mode,level)
        blends[arm]=w[1].to(device)
    return settings,blends


@torch.inference_mode()
def render(peers,mix,device,settings,blends,arm):
    if arm not in DEPLOYABLE:
        raise ValueError("Select a reference-free vocal-cleared Bass arm")
    bass,drums,vocals,dirs=signals(peers,mix,device,{arm:settings[arm]})
    bass=bass+float(blends[arm])*dirs[arm]
    return torch.stack((drums,bass,vocals,mix-((drums+bass)+vocals)),1)
