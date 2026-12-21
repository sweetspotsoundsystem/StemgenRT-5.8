"""One causal spectral estimate for every 128 output samples, using only the current call."""
import torch

SIZE, STEP, LOW = 512,128,256
GROUPS = 8
WIDTHS = (1,3,8,20)
BANDS = GROUPS*len(WIDTHS)
CHANNELS = 32
PAIRS = ((0,0,0,1,1,2),(1,2,3,2,3,3))
# Keep phase normalization stable on the nearly silent first output.
EPS = 1.e-7


def coordinates():
    """The first eight bands have one bin each. Nyquist passes through unchanged."""
    widths = torch.tensor(WIDTHS,dtype=torch.float32).repeat_interleave(GROUPS)
    freq = widths.cumsum(0)-.5*(1.+widths)
    return torch.stack([freq/LOW,torch.log1p(freq)/7.,widths/WIDTHS[-1]],dim=-1)


def group(x):
    """Mean over bins in each of the 32 bands."""
    b,t = x.shape[:2]
    pieces = x.split(tuple(GROUPS*w for w in WIDTHS),dim=2)
    return torch.cat([v.reshape(b,t,GROUPS,w,-1).mean(3) for v,w in zip(pieces,WIDTHS,strict=True)],2)


def spread(x):
    """Restore per-bin coefficients. Each gradient reduces over its own slice."""
    b,t = x.shape[:2]
    return torch.cat([v.unsqueeze(3).expand(-1,-1,-1,w,-1).reshape(b,t,GROUPS*w,-1)
                      for v,w in zip(x.split(GROUPS,dim=2),WIDTHS,strict=True)],dim=2)


def _amplitude(x):
    """Use a zero subgradient for exact silence without changing any amplitude.

    The argument is a nonnegative energy ratio. At exact zero the square
    root derivative is singular, even when the incoming gradient is zero.
    Replace the unused input before taking a square root. This matters when
    training through the worker waveforms, including after a hard cut.
    """
    if not x.requires_grad or torch.jit.is_tracing():
        return x.sqrt()
    silent = x==0
    return x.masked_fill(silent,1.).sqrt().masked_fill(silent,0.)


def analyze(z,coordinates,pairs):
    """All normalizers use only one window of one stream.

    z is batch, time, bins, source, stereo, real/imaginary. No true
    sources, layer states, later calls or fitted scalers enter.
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
    floor = all_levels[:, :,None,:]*1.e-3+EPS
    density = energy/(total+floor)
    local = torch.log1p(32.*energy/(floor+all_levels[:,:,None,:]))*.25
    amplitude = torch.sqrt(energy+floor)
    scale = amplitude.index_select(3,pairs[0])*amplitude.index_select(3,pairs[1])
    phase_cues = torch.cat([side/(energy+floor),re/scale,im/scale],-1)
    frame = relative[:,:,None,:].expand(-1,-1,BANDS,-1)
    tilt = torch.log1p(total/(all_levels[:,:,None,:]+EPS))*.25
    fixed = coordinates.reshape(1,1,BANDS,3).expand(z.size(0),z.size(1),-1,-1)
    features = torch.cat([_amplitude(density),local,phase_cues,_amplitude(frame),tilt,fixed],-1)
    # Attenuate corrections to quiet foregrounds and to nearly isolated ones.
    others = (all_levels-levels).clamp_min(0.)
    receive = levels/(levels+.004*all_levels+EPS)
    mixed = others/(others+.06*all_levels+EPS)
    return features, _amplitude((receive*mixed)[...,:3])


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
