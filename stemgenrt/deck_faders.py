"""Physical DJ controls with independent decks or a single post-mix separator.

Every action uses the physical dry signal for passthrough. The three named
stems give all seven nontrivial binary partitions up to taking a complement.
"""
from collections.abc import Callable

import torch

from . import mask_competition_data as data

SOURCES = ("drums","bass","vocals")
MOVES = ((0,),(1,),(2,),(0,1),(0,2),(1,2),(0,1,2))
NAMES = tuple("_".join(SOURCES[i] for i in group) for group in MOVES)
VIEWS = ("a","b","swap","fade_pre","fade_post","cut_pre","cut_post")
OPENING = 4096


def error_energies(errors):
    """Seven direct sums and the three by three Gram matrix, in double precision."""
    if (errors.ndim!=4 or errors.size(0)<1 or errors.shape[1:3]!=(3,2)
            or errors.size(-1)<1 or errors.dtype!=torch.float64 or errors.requires_grad
            or not torch.isfinite(errors).all()):
        raise ValueError("Expected fixed stereo errors for Drums, Bass and Vocals")
    a,b,v = errors.unbind(dim=1)
    direct = torch.stack([x.square().sum((1,2)) for x in (a,b,v,a+b,a+v,b+v,a+b+v)],dim=-1)
    rows = errors.flatten(2)
    matrix = torch.bmm(rows,rows.transpose(1,2))
    if not torch.isfinite(direct).all() or not torch.isfinite(matrix).all():
        raise ArithmeticError("Nonfinite remix error")
    return direct,matrix


def terms(dry,truth,estimates):
    """Use the same reference for a stem and its physical complement."""
    if (dry.ndim!=2 or dry.size(0)!=2 or not dry.size(1) or truth.shape!=(4,*dry.shape)
            or not estimates or any(not isinstance(k,str) or not k for k in estimates)
            or any(z.shape!=truth.shape for z in estimates.values())
            or any(z.device!=dry.device or z.dtype!=torch.float32 or z.requires_grad
                   or not torch.isfinite(z).all() for z in (dry,truth,*estimates.values()))):
        raise ValueError("Expected fixed aligned stereo tracks on a common device")
    return torch.stack([v[:3].double()-truth[:3].double() for v in estimates.values()])


def summarize(methods,errors,signals):
    """Normalize later, after grouping the two directions. Preserve original energy sums."""
    if (len(methods)!=errors.size(0) or len(set(methods))!=len(methods) or errors.size(-1)<OPENING
            or len(signals) not in (1,2) or any(x.device!=errors.device or x.shape!=errors.shape[-2:]
            or x.dtype!=torch.float32 or x.requires_grad or not torch.isfinite(x).all() for x in signals)):
        raise ValueError("Invalid label set, dry track or excerpt length")
    result = {}
    for label,n in (("whole",errors.size(-1)),("first",OPENING)):
        direct,gram = error_energies(errors[...,:n])
        energy = sum(float(x[...,:n].double().square().sum()) for x in signals)
        result[label] = dict(dry=energy,error=dict(zip(methods,direct.tolist(),strict=True)),
                             gram=dict(zip(methods,gram.tolist(),strict=True)))
    return result


def swap(a,b):
    """Transfer a set of stems from A to B while retaining B's physical complement."""
    if a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device:
        raise ValueError("Mismatched deck errors")
    return a-b


@torch.no_grad()
def measure_direction(p,first,second,render: Callable):
    """Run A and B separately and compare with the identical physical fade and cut.

    Pass two (mixture, references) tuples including the original pre-roll.
    render(label, mixture, references) must start each stream at zero, verify
    alignment and return the same ordered mapping of estimates for each call.
    Only the callback uses references for verification. Model input is audio.
    """
    data.require_cuda(p)
    for x,t in (first,second):
        if (x.shape!=(2,data.LENGTH) or t.shape!=(4,2,data.LENGTH)
                or any(v.device!=data.DEVICE or v.requires_grad or v.dtype!=torch.float32
                       or not torch.isfinite(v).all() for v in (x,t))):
            raise ValueError("Expected two complete CUDA decks")
    start = data.WARM
    def predict(tag,audio):
        data.require_cuda(p)
        result = render(tag,*audio)
        if not result:raise ValueError("Empty prediction")
        for v in result.values():
            if (v.shape!=audio[1].shape or v.dtype!=torch.float32 or v.requires_grad
                    or v.device!=data.DEVICE or not torch.isfinite(v).all()
                    or not torch.equal(v[3],audio[0]-((v[0]+v[1])+v[2]))):
                raise ArithmeticError("Unaligned output or different physical residual")
        return result
    ya,yb = predict("a",first),predict("b",second)
    methods = tuple(ya)
    def inspect(audio,y):
        if tuple(y)!=methods:
            raise ValueError("The comparison requires identical method order")
        return terms(*audio,y)[...,start:]
    a,b = inspect(first,ya),inspect(second,yb)
    x1,x2 = first[0][...,start:],second[0][...,start:]
    rows = dict(a=summarize(methods,a,(x1,)),b=summarize(methods,b,(x2,)),
                swap=summarize(methods,swap(a,b),(x1,x2)))
    for mode in data.MODES:
        master = data.transition(first,second,mode)
        y = predict(mode,master)
        # Fade the two independently aligned outputs with precisely the same gains.
        before = {k:data.transition((first[0],ya[k]),(second[0],yb[k]),mode)[1] for k in methods}
        for suffix,outputs in (("_pre",before),("_post",y)):
            rows[mode+suffix] = summarize(methods,inspect(master,outputs),(master[0][...,start:],))
    if tuple(rows)!=VIEWS:raise ArithmeticError("Incomplete routing comparison")
    data.require_cuda(p)
    return rows
