"""Fit bounded gains on the existing gated drum waveform dictionary and fold them into its decoder."""
import copy
import hashlib

import numpy as np
import torch
from torch.nn import functional as F

from . import checkpoint
from .peer_readout_training import read, sha
from .specialist import SpecialistSeparator

SCHEMA = "drum-waveform-basis-calibration-v1"
ARMS = ("scalar", "basis")
CONDITIONS = ("drums", "other", "quiet_other", "isolated_drums", "absent_drums")
LOSS_WEIGHTS = np.array((.30, .30, .10, .20, .10))
LIMIT = .5
RIDGE = .5


def check_model(model):
    if (type(model) is not SpecialistSeparator or model.sources != ("drums",)
            or model.waveform_basis <= 0 or model.waveform_decode.bias is not None):
        raise ValueError("A drum specialist with a bias-free waveform decoder is required")


def positions(samples, track_id, offset, seed):
    if type(samples) is not int or samples <= 0 or samples % 128 or type(offset) is not int or offset < 0:
        raise ValueError("Expected a positive hop-aligned scoring length and a sample offset")
    tag = hashlib.sha256(f"{seed}/{track_id}/{offset}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(tag[:8], "little"))
    return np.arange(0,samples,128) + rng.integers(0,128,size=samples//128)


@torch.inference_mode()
def sampled_basis(model, audio, warm, sample_positions):
    """Return the original aligned drum plus each decoder column's contribution at the selected samples."""
    check_model(model)
    if (audio.ndim != 3 or audio.shape[1] != 2 or audio.dtype != torch.float32
            or audio.shape[-1] % 128 or type(warm) is not int or warm < 0 or warm % 128):
        raise ValueError("Expected hop-aligned stereo FP32 input")
    pos = torch.as_tensor(sample_positions,device=audio.device)
    if (pos.ndim!=1 or pos.dtype!=torch.int64 or pos.numel()==0
            or pos.min()<0 or pos.max()>=audio.shape[-1]-warm):
        raise ValueError("Invalid scored sample positions")
    net_input = F.pad(audio,(0,128))
    activation = []
    handle = model.waveform_decode.register_forward_pre_hook(lambda _module, args: activation.append(args[0].detach()))
    try:
        base = model.render(net_input)
    finally:
        handle.remove()
    if len(activation)!=1 or not torch.equal(base.delayed_mixture[...,warm+128:],audio[...,warm:]):
        raise ValueError("Lost the physical drum waveform alignment")
    z, = activation
    frame,phase = (warm+pos)//128+1,pos%128
    decoder = model.waveform_decode.weight.reshape(2,256,model.waveform_basis)
    window = model.synthesis.window
    x = (z[:,None,frame,:]*decoder[:,phase,:]*window[phase,None]
         + z[:,None,frame-1,:]*decoder[:,phase+128,:]*window[phase+128,None])
    actual = base.waveform[...,warm+128:][:,0,:,pos]
    if not torch.allclose(x.sum(-1),actual,rtol=2e-4,atol=2e-6):
        raise ValueError("The learned waveform directions do not reconstruct the actual drum branch")
    return base.deployed[:,0,:,warm+128:],x


@torch.no_grad()
def fold(parent, delta):
    check_model(parent)
    delta = np.asarray(delta,dtype=np.float64)
    if delta.shape != (parent.waveform_basis,) or not np.isfinite(delta).all() or (np.abs(delta)>LIMIT+1e-10).any():
        raise ValueError("Invalid drum waveform gain vector")
    result = copy.deepcopy(parent).eval().requires_grad_(False)
    result.waveform_decode.weight.mul_(torch.as_tensor(1.+delta,dtype=torch.float32,device=result.waveform_decode.weight.device))
    return result


def regularized(moment):
    q = np.asarray(moment,dtype=np.float64)
    if q.ndim!=2 or q.shape[0]!=q.shape[1] or len(q)<2 or not np.isfinite(q).all() or not np.allclose(q,q.T,atol=1.e-12):
        raise ValueError("A finite symmetric training moment is required")
    h = q[:-1,:-1].copy()
    scale = np.maximum(np.diag(h),max(np.trace(h)/len(h)*.1,1e-12))
    h[np.diag_indices_from(h)] += RIDGE*scale
    return h,q[:-1,-1].copy()


def solve(moment):
    """Fit a shared scalar and per-basis gains to the same regularized, box-constrained risk."""
    h,b = regularized(moment)
    diagonal = np.diag(h)
    delta = np.clip(np.linalg.solve(h,-b),-LIMIT,LIMIT)
    for _ in range(2000):
        grad = h@delta+b
        if np.max(np.abs(delta-np.clip(delta-grad/diagonal,-LIMIT,LIMIT))) <= 1e-10:
            break
        for j,d in enumerate(diagonal):
            value = float(np.clip(delta[j]-grad[j]/d,-LIMIT,LIMIT))
            change = value-delta[j]
            if change:
                delta[j] = value
                grad += change*h[:,j]
    else:
        raise ArithmeticError("The bounded drum fit failed its projected gradient check")
    common = np.clip(-b.sum()/h.sum(),-LIMIT,LIMIT)
    common_vector = np.full(len(delta),common)
    cost = lambda a: float(a@h@a+2*b@a)
    if cost(delta)>cost(common_vector)+1e-10 or cost(common_vector)>1e-10:
        raise ArithmeticError("The fitted waveform objective exceeds its nested control")
    return {"scalar":common_vector,"basis":delta}


def deploy(parent, peers, weights, digest, arm):
    check_model(parent)
    if arm not in ARMS or sha(weights)!=digest:
        raise ValueError("Supply the registered drum trial and its exact digest")
    w=read(weights)
    if (w.get("schema")!=SCHEMA or w["peers"]!=peers or peers.get("drums")!=checkpoint.state_sha256(parent.state_dict())
            or set(w["arms"])!=set(ARMS) or w["dimension"]!=parent.waveform_basis):
        raise ValueError("The drum calibration requires its original three streaming peers")
    record=w["arms"][arm]
    delta=np.asarray(record["delta"],dtype=np.float64)
    if arm=="scalar" and (delta.ndim!=1 or not len(delta) or not np.all(delta==delta[0])):
        raise ValueError("The matched scalar control requires one shared gain")
    model=fold(parent,delta)
    if checkpoint.state_sha256(model.state_dict())!=record["state_sha256"]:
        raise ValueError("Folded drum decoder differs from the training receipt")
    model.provenance={**checkpoint._raw_provenance(model.provenance),"checkpoint_weight_role":"drum_waveform_calibration",
        "drum_waveform_calibration":{"arm":arm,"training_sha256":digest,"plan_sha256":w["plan_sha256"],"peers":peers,
                                    "artists":sum(w["counts"].values()),"dimension":w["dimension"]}}
    return model
