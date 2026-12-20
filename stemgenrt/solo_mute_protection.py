"""Project a candidate separator onto source-wise silence and solo error bounds."""
import numpy as np
import torch
from torch.nn import functional as F

BLOCK = 1024
CYCLES = 48
FACTORS = (1., .5, .25, .125, .0625, 0.)
BATCH = 32


def _energy(x):
    return x.square().sum((-1, -2), keepdim=True)


def _ball(delta, center_offset, radius_sq):
    proposed = center_offset + delta
    square = _energy(proposed)
    scale = (radius_sq / square.clamp_min(1e-300)).clamp(0.,1.).sqrt()
    return delta + (scale - 1.) * proposed


def _restore(dry, original, delta, gain):
    primary = (original[:, :3] + gain * delta[:, :3]).float()
    drums, bass, vocals = primary.unbind(1)
    other = dry - ((drums + bass) + vocals)
    return torch.cat((primary, other[:, None]), dim=1)


def _certified(y, b, offsets, radii):
    actual = y.double()
    diff = actual - b
    verified = torch.ones((len(b),1,1,1), dtype=torch.bool, device=b.device)
    for off, radius in zip(offsets, radii, strict=True):
        shifted = off + diff
        # The product of sums and differences avoids cancellation near a tight bound.
        increase = (diff * (shifted + off)).sum((-1,-2),keepdim=True)
        passed = (_energy(shifted) <= radius) & (increase <= 0)
        verified = verified & passed.all(1,keepdim=True)
    return verified


def _direction_and_limit(dry, base, candidate):
    """Compute the mixture-consistent direction and its common energy limit."""
    b = base.double()
    offsets = (b, b - dry[:,None].double())
    radii = tuple(_energy(x) for x in offsets)
    delta = candidate.double() - b
    carry_sum, carry_zero, carry_solo = (torch.zeros_like(delta) for _ in range(3))
    for _ in range(CYCLES):
        proposal = delta + carry_sum
        carry_sum = proposal.mean(1, keepdim=True)
        delta = proposal - carry_sum
        proposal = delta + carry_zero
        delta = _ball(proposal, offsets[0], radii[0])
        carry_zero = proposal - delta
        proposal = delta + carry_solo
        delta = _ball(proposal, offsets[1], radii[1])
        carry_solo = proposal - delta
    delta = delta - delta.mean(1, keepdim=True)
    size = _energy(delta)
    gain = torch.ones((len(b),1,1,1), device=b.device,dtype=torch.float64)
    for shifted in offsets:
        numerator = -2 * (shifted * delta).sum((-1,-2),keepdim=True)
        bound = torch.where(size > 0., numerator / size.clamp_min(1e-300), 1.).clamp(0.,1.)
        gain = torch.minimum(gain, bound.amin(1,keepdim=True))
    gain *= .99
    return b, offsets, radii, delta, gain


def project_blocks(dry, base, candidate):
    """Use a stereo time block per row and four source-wise pairs of closed balls."""
    b, offsets, radii, delta, gain = _direction_and_limit(dry, base, candidate)
    done = torch.zeros_like(gain, dtype=torch.bool)
    result = base.clone()
    for factor in FACTORS[:-1]:
        proposal = _restore(dry, b, delta, gain * factor)
        ok = _certified(proposal, b, offsets, radii)
        result = torch.where(ok & ~done, proposal, result)
        done = done | ok
        if done.all():
            break
    if not _certified(result,b,offsets,radii).all():
        raise ArithmeticError("Uncertified source energy or solo error")
    changed = (result != base).flatten(1).any(1)
    return result, changed


def protect(dry, released, candidate, *, block_samples=BLOCK):
    """Preserve the exact returned float32 mixture residual on every full and partial block."""
    return _apply_blocks(dry, released, candidate, block_samples, project_blocks)


@torch.inference_mode()
def _apply_blocks(dry, released, candidate, block_samples, projector):
    if (dry.dtype != torch.float32 or released.dtype != torch.float32 or candidate.dtype != torch.float32
            or dry.ndim != 2 or dry.shape[0] != 2 or released.shape != (4,*dry.shape)
            or candidate.shape != released.shape or not dry.shape[-1] or dry.device != released.device or candidate.device != dry.device):
        raise ValueError("Expected four aligned stereo float32 estimates")
    for x in (released,candidate):
        if not torch.isfinite(x).all() or not torch.equal(x[3],dry-((x[0]+x[1])+x[2])):
            raise ValueError("Input estimate does not close to the dry signal")
    if not isinstance(block_samples,int) or block_samples<1:
        raise ValueError("Choose a positive stereo block length")
    batch_size = min(BATCH, max(1, BATCH * BLOCK // block_samples)) * block_samples
    n = dry.shape[1]
    out = torch.empty_like(released)
    altered = total = 0
    for left in range(0,n,batch_size):
        right = min(n,left+batch_size)
        pad = -(right-left) % block_samples
        m = F.pad(dry[:,left:right],(0,pad)).reshape(2,-1,block_samples).permute(1,0,2)
        def blockify(a):
            return F.pad(a[...,left:right],(0,pad)).reshape(4,2,-1,block_samples).permute(2,0,1,3)
        fixed, changed = projector(m,blockify(released),blockify(candidate))
        altered += int(changed.sum().item())
        total += len(changed)
        out[...,left:right] = fixed.permute(1,2,0,3).reshape(4,2,-1)[...,:right-left]
    return out, dict(blocks=total,changed_blocks=altered,source_inequalities=8*total,violations=0)


def half(dry,base,raw):
    p = (base[:3].double() + .5 * (raw[:3].double()-base[:3].double())).float()
    d,b,v=p
    return torch.stack((d,b,v,dry-((d+b)+v)))


def render_fitted(wave,separator,weights,*,block_samples=BLOCK):
    from . import reverse_context_fusion as fusion
    base,extra=fusion.passes(wave,separator,("reverse",))
    raw=fusion.blend(wave,base,extra["reverse"],weights)
    out,_=protect(torch.from_numpy(np.asarray(wave)),torch.from_numpy(base),torch.from_numpy(raw),block_samples=block_samples)
    return out.numpy()
