"""Matched full recordings and short intervals for the four-stem rounding check."""
import math

import numpy as np
import torch
from torch.nn import functional as F

from . import native_origin_replay as native
from . import playback_differences as delta
from . import residual_rounding as repair

BLOCK = repair.bounds.BLOCK
NAMES = ("released", "raw", "inward", "repaired")
STRIDE = 32768


def checked(dry, wave):
    return native.full.rate_shift_ensemble.checked_render(dry, lambda _:wave)


@torch.inference_mode()
def recover(dry, controls, device):
    """Keep the original result as a byte-level control on every rounded block."""
    if set(("released","raw","inward")) - controls.keys():
        raise ValueError("Incomplete rounding control")
    native.full.rate_shift_ensemble.checked_mix(dry)
    for k in ("released","raw","inward"):
        checked(dry,controls[k])
    m,b,r,h = [torch.from_numpy(np.ascontiguousarray(v)).to(device)
               for v in (dry,controls["released"],controls["raw"],controls["inward"])]
    calls = []
    at = 0

    def observe(mix, base, raw):
        nonlocal at
        old, revised, fallback, saved = repair.comparison(mix,base,raw)
        offset = at
        size = mix.shape[0] * BLOCK
        at = min(h.shape[-1], offset + size)
        # The historical recording may finish part way through a block.
        ref = F.pad(h[...,offset:at], (0,offset+size-at)).reshape(4,2,-1,BLOCK).permute(2,0,1,3)
        changed = (old != revised).flatten(1).any(1)
        via = (revised != base).flatten(1).any(1)
        original_changed = (old != base).flatten(1).any(1)
        if (not torch.equal(ref,old) or (changed & ~saved).any()
                or (saved & ~fallback).any() or (original_changed & fallback).any()
                or (original_changed & ~via).any()):
            raise ArithmeticError("A recorded control or accepted block changed")
        calls.append(torch.stack((original_changed,fallback,saved,changed,via),1).cpu().numpy())
        return revised, via

    new,proof = repair.bounds._apply_blocks(m,b,r,BLOCK,observe)
    result = checked(dry,new.cpu().numpy())
    inequalities = native.verify_bounds(dry,controls["released"],result,proof)
    flags = np.concatenate(calls,axis=0)
    if (at != dry.shape[-1] or flags.shape != (math.ceil(at/BLOCK),5)
            or int(flags[:,4].sum()) != proof["changed_blocks"] or inequalities != 8 * len(flags)):
        raise ArithmeticError("Unexpected coverage of the rounded controls")
    return result, flags, dict(blocks=len(flags),original_changes=int(flags[:,0].sum()),
            fallbacks=int(flags[:,1].sum()),recovered=int(flags[:,2].sum()),altered=int(flags[:,3].sum()),
            final_changes=int(flags[:,4].sum()),inequalities=inequalities,accepted_preserved=True,
            previous_exact=True,exact_residual=True,hashes=native.stereo(result))


def disagreement(host, gpu):
    ref = gpu.astype(np.float64)
    diff = np.abs(host.astype(np.float64)-ref)
    return diff > delta.ABSOLUTE + delta.RELATIVE*np.abs(ref), diff


def counts(host, gpu, a, b):
    """Measure gains, new failures and failures colocated with a fallback change."""
    size = host["inward"].shape
    blocks = math.ceil(size[-1]/BLOCK)
    if (size[:2] != (4,2) or len(size) != 3 or size[-1]<=0
            or a.dtype!=np.bool_ or b.dtype!=np.bool_ or a.shape!=b.shape or a.shape!=(blocks,5)):
        raise ValueError("Missing fallback decisions")
    for bank in (host,gpu):
        for k in NAMES:
            w = bank[k]
            if w.shape!=size or w.dtype!=np.float32 or not np.isfinite(w).all():
                raise ValueError("Incomplete playback data")
    results = {k:dict(samples=host[k].size,peak=0.,outside=0) for k in NAMES}
    extra = dict(added=0,removed=0,retained=0,on_fallback_change=0,after_fallback_change=0,
                 before_on_clean=0,after_on_clean=0)
    for start in range(0,size[-1],STRIDE):
        sl = slice(start,start+STRIDE)
        masks = {}
        for k in NAMES:
            hit,diff = disagreement(host[k][...,sl],gpu[k][...,sl])
            results[k]["peak"] = max(results[k]["peak"],float(diff.max()))
            results[k]["outside"] += int(hit.sum())
            masks[k] = hit
        old,new = masks["inward"], masks["repaired"]
        clean = ~(masks["released"] | masks["raw"])
        extra["added"] += int((new & ~old).sum())
        extra["retained"] += int((new & old).sum())
        extra["removed"] += int((old & ~new).sum())
        extra["before_on_clean"] += int((old & clean).sum())
        extra["after_on_clean"] += int((new & clean).sum())
        offset = start//BLOCK
        width = math.ceil(old.shape[-1]/BLOCK)
        u,v = a[offset:offset+width],b[offset:offset+width]
        changed = np.repeat(u[:,1]^v[:,1],BLOCK)[:old.shape[-1]]
        final = np.repeat((u[:,1]&~u[:,2]) ^ (v[:,1]&~v[:,2]), BLOCK)[:old.shape[-1]]
        extra["on_fallback_change"] += int(old[...,changed].sum())
        extra["after_fallback_change"] += int(new[...,final].sum())
    return dict(comparison=results,locations=extra)


def pair(dry, host, gpu):
    """Use the native arithmetic with native inputs and CUDA with CUDA inputs."""
    native_output, a, p = recover(dry,host,"cpu")
    cuda_output, b, q = recover(dry,gpu,"cuda")
    results = counts(host|dict(repaired=native_output),gpu|dict(repaired=cuda_output),a,b)
    return results|dict(native=p,cuda=q), dict(native=native_output,cuda=cuda_output,
                                                 native_flags=a,cuda_flags=b)


def flatten(archive, expected):
    """Concatenate only complete padded blocks, maintaining the original time grid."""
    if (not expected or len(expected)>8 or len(set(expected))!=len(expected)
            or any(type(k) is not int or k<0 or k%BLOCK for k in expected)):
        raise ValueError("Invalid diagnostic regions")
    def join(name,shape):
        value = archive[name]
        if (value.shape!=(len(expected),*shape,BLOCK) or value.dtype!=np.float32
                or not np.isfinite(value).all()):
            raise ValueError("Invalid stereo fixture")
        return np.ascontiguousarray(np.concatenate(value,axis=-1))
    dry = join("input",(2,))
    def bank(source):
        return {k:checked(dry,join(source+"_"+k,(4,2))) for k in NAMES[:-1]}
    return dry,bank("native"),bank("cuda")
