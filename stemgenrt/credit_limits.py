"""Allow only realized reductions in silence and solo error to fund later corrections.

The two accounts are separate for each foreground. In the temporal arm a block retains
half its own reduction and gives the rest once to the next sixteen
hops in equal parts. The saved quantities depend on the projected filter,
never on its past spending. A whole training cut can run in parallel.
"""
import torch

from . import selective_remix as edges

H, edge_weights = edges.H, edges.edge_weights
HISTORY, SHARE = 16, .50
EPS, ROUND_DB = 1.e-18, .005
ROUND = 10.**(ROUND_DB/10.)-1.
PRODUCTS = 1+3*(8+2)+1+3*4*2


def radial(q,request,budget):
    """Return q directly when feasible, including at the neutral filter."""
    ratio = budget.clamp_min(EPS)/torch.maximum(request,budget).clamp_min(EPS)
    return torch.where(request<=budget,q,q*ratio.sqrt())


def intersection(x,p,q,w):
    """Project q onto balls about zero and x with radii from p.

    Here p is the incumbent. The norm uses the taper as a weight. The
    intersection of the spheres lies in the plane through p orthogonal
    to x. Ignore zero-weight edge samples, which are restored later.
    """
    def inner(v,s):
        return ((w*v)*s).sum((-1,-2),keepdim=True)
    def power(t):
        return inner(t,t)
    silence,solo = power(p),power(p-x)
    zero = radial(q,power(q),silence)
    dry = q+(radial(q-x,power(q-x),solo)-(q-x))
    # Preserve identity when q is feasible without adding and removing x.
    # The zero-centered projection below is the first choice in a tie.
    length = power(x).clamp_min(EPS)
    center = x*(inner(p,x)/length)
    transverse = q-x*(inner(q,x)/length)
    circle = center+radial(transverse,power(transverse),power(p-center))
    alternate = torch.where(power(dry)<=silence,dry,circle)
    return torch.where(power(zero-x)<=solo,zero,alternate)


def energies(signal,x):
    def power(y):
        return y.square().sum((-1,-2))
    return torch.stack((power(signal),power(signal-x)),dim=-1)


def distribute(saved,history,carry):
    """Make the previous queue available without future reads or recursive spending."""
    queue = torch.cat((history,saved),dim=1)
    previous = sum(queue[:,i:i+saved.size(1)] for i in range(HISTORY))
    share = SHARE if carry else 0.
    usable = (1.-share)*saved+(share/HISTORY)*previous
    return usable,queue[:,-HISTORY:].contiguous()


def protect(dry,old,proposal,window,history,carry):
    """Certify the taper and interpolate toward the full request within both allowances."""
    if not torch.jit.is_tracing():
        if (old.ndim!=4 or old.shape[1:3]!=(3,2) or min(old.shape)<=0 or old.size(-1)%H
                or proposal.shape!=old.shape or dry.shape!=old[:,0].shape
                or window.shape!=(H,) or type(carry) is not bool
                or history.shape!=(old.size(0),HISTORY,3,2)
                or any(t.dtype!=torch.float32 or t.device!=old.device
                       for t in (dry,old,proposal,window,history))):
            raise ValueError("Aligned stereo foregrounds, taper and 16 prior savings required")
    # Use a contiguous stereo reduction per hop for both individual calls
    # and batched playback. Keep the saved values independent of block size.
    p = edges.frames(old).contiguous()
    q = edges.frames(proposal).contiguous()
    x = edges.frames(dry[:,None]).contiguous()
    z = intersection(x,p,q,window)
    limited = p+window*(z-p)
    full = p+window*(q-p)
    ref = energies(p,x)
    spent = energies(limited,x)
    valid = (spent<=(1.+ROUND)*ref).all(-1)
    limited = torch.where(valid[...,None,None],limited,p)
    spent = torch.where(valid[...,None],spent,ref)
    reduction = (ref-spent).clamp_min(0.)
    # The initial discarded block must never finance the audible prefix.
    present = x.square().sum((-1,-2))>0.
    reduction = torch.where(present[...,None],reduction,torch.zeros_like(reduction))
    available,next_queue = distribute(reduction,history,carry)
    cost = (energies(full,x)-spent).clamp_min(0.)
    # Squared norms are convex. Only the increase above the projected state costs credit.
    scale = torch.where(cost>available,available/torch.maximum(available,cost).clamp_min(EPS),
                        torch.ones_like(cost)).amin(-1)
    blended = limited+scale[...,None,None]*(full-limited)
    ok = (energies(blended,x)<=spent+available+ROUND*ref).all(-1)
    out = torch.where(ok[...,None,None],blended,limited)
    return edges.flatten(out),next_queue
