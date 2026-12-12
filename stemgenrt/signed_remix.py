"""Offline tests of polarity changes made to groups of estimated sources.

Each callback starts a fresh separator on the full physical waveform. The
signed proposals are auditable without any source labels. This deliberately
costs additional passes and is not part of the streaming model.
"""
import torch
from torch.nn import functional as F

from . import inward_protection as bounds
from . import rate_shift_ensemble as ensemble
from . import pair_protection as guard
from .solo_mute_protection import BLOCK

# Together with the all-positive row these form a Hadamard matrix.
SIGNS = ((1, 1, -1, -1), (1, -1, 1, -1), (1, -1, -1, 1))
METHODS = ("polarity", "rhythm", "coded", "mirror", "blend")


def require_stems(x, y):
    if (x.ndim != 2 or x.shape[0] != 2 or x.size(-1) < 1 or x.dtype != torch.float32
            or y.shape != (4, *x.shape) or y.dtype != x.dtype or y.device != x.device
            or not torch.isfinite(x).all() or not torch.isfinite(y).all()
            or not torch.equal(y[3], x - ((y[0] + y[1]) + y[2]))):
        raise ValueError("Require finite aligned stereo sources and the exact residual")


def two_polarities(wave, render, forward=None):
    """Keep only the component odd under simultaneous polarity reversal."""
    pos = render(wave) if forward is None else forward
    neg = render(-wave)
    require_stems(wave, pos)
    require_stems(-wave, neg)
    return .5 * (pos.double() - neg.double())


def recode(dry, sources, render, signs=SIGNS):
    """Reflect two sources using the original dry waveform, then undo their signs."""
    require_stems(dry, sources)
    if signs != SIGNS and signs != SIGNS[:1]:
        raise ValueError("Expected the three distinct bipartitions or the rhythm split")
    outputs = []
    for row in signs:
        s = dry.new_tensor(row)[:, None, None]
        # Express this as dry minus twice the predicted negative pair. In
        # particular, leave any small mixture reconstruction remainder intact.
        negative = [k for k, sign in enumerate(row) if sign < 0]
        probe = (dry.double() - 2.*sources[negative].double().sum(0)).float()
        outputs.append(s * two_polarities(probe, render))
    return torch.stack(outputs)


def candidate(dry, parent, change):
    """Project a proposed displacement onto the mixture-consistent subspace."""
    require_stems(dry, parent)
    if (change.shape != parent.shape or change.device != dry.device
            or change.dtype != torch.float64 or not torch.isfinite(change).all()):
        raise ValueError("Invalid polarity response")
    offset = change - change.mean(0, keepdim=True)
    d, b, v = (parent[:3].double() + .5*offset[:3]).float()
    result = torch.stack((d, b, v, dry - ((d+b)+v)))
    require_stems(dry, result)
    return result


def proposals(dry, parent, polarity, responses):
    """Offset ensemble as common parent. Hold the gain at one half throughout."""
    if (polarity.shape != parent.shape or responses.shape != (len(SIGNS), *parent.shape)
            or polarity.dtype != torch.float64 or responses.dtype != torch.float64):
        raise ValueError("Require paired full-length responses and three decoded signals")
    decoded = responses.mean(0)
    return {
        "polarity": candidate(dry, parent, polarity - parent),
        "rhythm": candidate(dry, parent, responses[0] - polarity),
        "coded": candidate(dry, parent, decoded - polarity),
        "mirror": candidate(dry, parent, polarity - decoded),
        "blend": candidate(dry, parent, decoded - parent),
    }


def baseline(dry, render):
    """Use the existing offset ensemble without changing its floating point schedule."""
    def physical(x):
        audio = torch.from_numpy(x).to(dry.device)
        stems = render(audio)
        require_stems(audio, stems)
        return stems.detach().cpu().numpy()
    collection = ensemble.offline_views(dry.detach().cpu().numpy(), physical, ("offset",))
    return tuple(torch.from_numpy(collection[key]).to(dry.device) for key in ("original", "offset"))


def protect(dry, parent, proposed):
    """Use the backward-pass guard and recheck both bounds with an inward margin."""
    value, certificate = bounds.protect(dry, parent, proposed)
    n, width = dry.size(-1), BLOCK
    def blocks(x):
        return F.pad(x, (0, -n % width)).unflatten(-1, (-1, width)).movedim(-2, 0)
    a, b, x = blocks(value), blocks(parent), blocks(dry)[:, None]
    approved = guard.return_certified(a, b, x)
    changed = int((approved != b).flatten(1).any(1).sum().item())
    if changed > certificate["changed_blocks"]:
        raise ArithmeticError("Invalid fallback")
    out = approved.movedim(0, -2).flatten(-2)[..., :n]
    require_stems(dry, out)
    return out, certificate | {"changed_blocks": changed}


@torch.inference_mode()
def separate(dry, render, method="coded"):
    """Apply one selected fixed rule with the same inward 1,024-sample guard."""
    if method not in METHODS:
        raise ValueError("Unknown polarity method")
    single, parent = baseline(dry, render)
    if method == "blend":
        change = recode(dry, parent, render).mean(0) - parent
    else:
        polarity = two_polarities(dry, render, single)
        if method == "polarity":
            change = polarity - parent
        else:
            rows = SIGNS[:1] if method == "rhythm" else SIGNS
            change = recode(dry, parent, render, rows).mean(0) - polarity
            if method == "mirror":
                change = -change
    raw = candidate(dry, parent, change)
    return protect(dry, parent, raw)
