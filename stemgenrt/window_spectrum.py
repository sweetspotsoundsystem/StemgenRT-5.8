"""Power, stereo width and inter-source phase on a shared perceptual frequency grid."""
import torch

SIZE, STEP, LOW = 2048,512,1024
GROUPS = 32
WIDTHS = (1,3,8,20)
BANDS = GROUPS*len(WIDTHS)
CHANNELS = 32
PAIRS = ((0,0,0,1,1,2),(1,2,3,2,3,3))
EPS = 1.e-10


def coordinates():
    """The first 32 bands have one bin each. Nyquist passes through unchanged."""
    widths = torch.tensor(WIDTHS,dtype=torch.float32).repeat_interleave(GROUPS)
    freq = widths.cumsum(0)-.5*(1.+widths)
    return torch.stack([freq/LOW,torch.log1p(freq)/7.,widths/WIDTHS[-1]],dim=-1)


def group(x):
    """Mean along the bin dimension without a sparse scatter."""
    b,t = x.shape[:2]
    pieces = x.split(tuple(GROUPS*w for w in WIDTHS),dim=2)
    return torch.cat([v.reshape(b,t,GROUPS,w,-1).mean(3) for v,w in zip(pieces,WIDTHS,strict=True)],2)


def spread(x):
    """Restore per-bin coefficients. Each gradient reduces over its own slice."""
    b,t = x.shape[:2]
    return torch.cat([v.unsqueeze(3).expand(-1,-1,-1,w,-1).reshape(b,t,GROUPS*w,-1)
                      for v,w in zip(x.split(GROUPS,dim=2),WIDTHS,strict=True)],dim=2)


def analyze(z,coordinates,pairs,phase):
    """All normalizers use only one window of one deck.

    z is batch, time, bins, source, stereo, real/imaginary. No true
    sources, layer states, future dry samples or fitted scalers enter.
    """
    power = z.square().sum((-1,-2))
    side = .5*(z[...,0,:]-z[...,1,:]).square().sum(-1)
    first,second = (z.index_select(3,p) for p in pairs.unbind(0))
    real = (first*second).sum((-1,-2))
    imag = (first[...,1]*second[...,0]-first[...,0]*second[...,1]).sum(-1)
    coarse = group(torch.cat([power,side,real,imag],-1))
    energy,side,re,im = coarse.split((4,4,6,6),dim=-1)
    total = energy.sum(-1,keepdim=True)
    levels = power.mean(2)
    all_levels = levels.sum(-1,keepdim=True)
    relative = levels/(all_levels+EPS)
    floor = all_levels[:, :,None,:]*1.e-4+EPS
    density = energy/(total+floor)
    local = torch.log1p(32.*energy/(floor+all_levels[:,:,None,:]))*.25
    amplitude = torch.sqrt(energy+floor)
    scale = amplitude.index_select(3,pairs[0])*amplitude.index_select(3,pairs[1])
    phase_cues = torch.cat([side/(energy+floor),re/scale,im/scale],-1)
    if not phase:
        phase_cues = torch.zeros_like(phase_cues)
    frame = relative[:,:,None,:].expand(-1,-1,BANDS,-1)
    tilt = torch.log1p(total/(all_levels[:,:,None,:]+EPS))*.25
    fixed = coordinates.reshape(1,1,BANDS,3).expand(z.size(0),z.size(1),-1,-1)
    features = torch.cat([density.sqrt(),local,phase_cues,frame.sqrt(),tilt,fixed],-1)
    # Attenuate corrections to quiet foregrounds and to nearly isolated ones.
    others = (all_levels-levels).clamp_min(0.)
    receive = levels/(levels+.004*all_levels+EPS)
    mixed = others/(others+.06*all_levels+EPS)
    return features, (receive*mixed)[...,:3].sqrt()


def transfer(z,weights,gate):
    """Apply the same complex 3-by-4 linear transfer to left and right."""
    a,b = z.unbind(-1)
    real,imag = spread(weights).reshape(z.size(0),z.size(1),LOW,3,4,2).unbind(-1)
    scale = gate[:,:,None,:,None]
    # Use pointwise products and fixed reductions. The order never depends on batch length.
    def apply(w,x):
        return (w.unsqueeze(-1)*x.unsqueeze(-3)).sum(dim=-2)
    r = (apply(real,a)-apply(imag,b))*scale
    i = (apply(real,b)+apply(imag,a))*scale
    return torch.stack((r,i),-1).permute(0,1,3,4,2,5)


def synthesize(frames,history):
    """Keep all six delayed quarters separate for identical overlap order on a restart."""
    halves = [v.permute(0,2,3,1,4).flatten(-2) for v in frames.split(STEP,dim=-1)]
    current = halves[0]
    length = current.size(-1)
    tails = []
    for window,prior in zip(halves[1:],history.split((STEP,2*STEP,3*STEP),dim=-1),strict=True):
        chunk = torch.cat((prior,window),dim=-1)
        current = current+chunk[...,:length]
        tails.append(chunk[...,length:])
    return current,torch.cat(tails,dim=-1)
