"""Learn how much of the correction rejected by the two distance limits to recover."""
import torch
from torch import nn

from . import stem_projection as fixed
from . import credit_limits as balls

STEP,EDGE,ROUND_DB = fixed.STEP,fixed.EDGE,fixed.ROUND_DB
blocks,taper = fixed.blocks,fixed.taper
ARMS = ("local","joint","blend")
MIN_SHARE,FULL_SHARE = 1./64.,1./8.
MAX_STEP = .40
FLOOR,WEIGHT = 1.e-5,.10
GROUPS,INPUTS,HIDDEN = 8,8*24+3*5,32
MESSAGE = STEP*4+2


def power(x):
    return x.square().sum((-1,-2))


def evidence(energy,dry):
    """Require both endpoints to be distant and both components to explain input energy."""
    quiet,original = energy.unbind(-1)
    fraction = torch.minimum(torch.minimum(quiet,original),dry-torch.maximum(quiet,original))
    t = (fraction/dry.clamp_min(balls.EPS)-MIN_SHARE)/(FULL_SHARE-MIN_SHARE)
    u = t.clamp(0.,1.)
    return u.square()*(3.-2.*u)


def head():
    out = nn.Sequential(nn.Linear(INPUTS,HIDDEN),nn.SiLU(),nn.Linear(HIDDEN,3))
    nn.init.zeros_(out[2].weight)
    nn.init.zeros_(out[2].bias)
    return out


def features(weights,x,low,direction,energy,dry):
    """Pool eight frequency regions and describe movement relative to each endpoint."""
    w = weights.detach()
    context = w.reshape(w.size(0),w.size(1),GROUPS,16,24).mean(3).flatten(-2)
    quiet,original = energy.unbind(-1)
    amount = power(direction)
    scale = dry.clamp_min(balls.EPS)
    def cosine(t,budget):
        den = (budget.clamp_min(balls.EPS)*amount.clamp_min(balls.EPS)).sqrt()
        return ((direction*t).sum((-1,-2))/den).clamp(-1.,1.)
    band = torch.stack(((quiet/scale).clamp_max(1.),(original/scale).clamp_max(1.),
                        .1*torch.log1p(10000.*amount/scale),
                        cosine(low,quiet),cosine(low-x,original)),dim=-1)
    return torch.cat((context,band.transpose(1,2).flatten(-2)),dim=-1)


def limit(dry,original,candidate,window,weights,readout,arm,training):
    """Move along the part discarded by strict projection. Verify both distances at output."""
    protected = fixed.protect(dry,original,candidate,window,True)
    if arm=="local" and not training:
        return protected,None
    if not torch.jit.is_tracing():
        if (arm not in ARMS or readout is None or type(training) is not bool
                or weights.shape!=(dry.size(0),dry.size(-1)//STEP,128,24)
                or weights.device!=dry.device or weights.dtype!=torch.float32):
            raise ValueError("Expected aligned spectral transfers and one registered limit")
    p,q,low = blocks(original),blocks(candidate),blocks(protected)
    x = blocks(dry[:,None])
    before = balls.energies(p,x)
    scale = power(x)
    room = evidence(before,scale)
    delta = p+window*(q-p)-low
    length2 = power(delta)
    budget = MAX_STEP**2*before.amin(-1)
    shortened = balls.radial(delta,length2[...,None,None],budget[...,None,None])
    direction = room[...,None,None]*shortened
    messages = None
    if arm=="joint" or training:
        # The head learns from the realized proposal without modifying its own inputs.
        with torch.no_grad():
            inputs = features(weights,x,low,direction,before,scale)
        logits = readout(inputs).transpose(1,2)
        if training:
            messages = torch.cat((low.detach().flatten(-2),direction.detach().flatten(-2),
                                  scale.expand_as(logits).unsqueeze(-1),logits.unsqueeze(-1)),dim=-1)
    if arm=="local":
        return protected,messages
    gain = torch.sigmoid(logits)[...,None,None] if arm=="joint" else .5
    trial = low+gain*direction
    radius = 1.+MAX_STEP*room*(.5 if arm=="blend" else 1.)
    ceiling = (1.+balls.ROUND)*radius.square().unsqueeze(-1)*before
    valid = (balls.energies(trial,x)<=ceiling).all(-1)
    checked = torch.where(valid[...,None,None],trial,low)
    return checked.transpose(2,3).flatten(-2),messages


def hindsight(messages,truth):
    """On each stereo block, find the best point of the segment for that foreground."""
    if (messages.ndim!=4 or messages.shape[1]!=3 or messages.shape[3]!=MESSAGE
            or truth.shape!=(messages.size(0),4,2,messages.size(2)*STEP) or min(messages.shape)<1
            or messages.dtype!=torch.float32 or messages.device!=truth.device or truth.dtype!=messages.dtype):
        raise ValueError("One cropped decision and reference per foreground and block required")
    low,delta,dry,logits = messages.split((2*STEP,2*STEP,1,1),dim=-1)
    with torch.no_grad():
        goal = blocks(truth[:,:3]).flatten(-2)
        cost = delta.square().sum(-1)
        score = (delta*(goal-low)).sum(-1)
        best = (score/cost.clamp_min(balls.EPS)).clamp(0.,1.)
        weight = cost/(cost+FLOOR*dry[...,0]).clamp_min(balls.EPS)
    return (weight*(torch.sigmoid(logits[...,0])-best).square()).mean()
