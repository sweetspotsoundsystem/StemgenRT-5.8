"""A full short spectrum and finer bass frequencies from previous decoder output."""
import math
import torch

SIZE, STEP, SHORT, LOW = 512,128,256,288
GROUPS = 8
WIDTHS = (1,3,8,20,1,3)
BANDS = GROUPS*len(WIDTHS)
CHANNELS = 32
PAIRS = ((0,0,0,1,1,2),(1,2,3,2,3,3))
# Keep phase normalization stable on the nearly silent first output.
EPS = 1.e-7
SCALE = .25


def coordinates():
    """Mark the two resolutions separately at their actual bin centers."""
    blocks = []
    for widths,scale in ((WIDTHS[:4],1.),(WIDTHS[4:],SCALE)):
        w = torch.tensor(widths,dtype=torch.float32).repeat_interleave(GROUPS)
        freq = (w.cumsum(0)-.5*(1.+w))*scale
        indicator = w/20. if scale==1. else -1.+w*scale/20.
        blocks.append(torch.stack([freq/SHORT,torch.log1p(freq)/7.,indicator],-1))
    return torch.cat(blocks,0)


def order():
    """Sort the bands by frequency, preferring the short estimate on an exact tie."""
    centers = coordinates()[:,0].tolist()
    permutation = sorted(range(BANDS),key=centers.__getitem__)
    return dict(order=torch.tensor(permutation),slot=torch.tensor([permutation.index(i) for i in range(BANDS)]))


def group(x):
    """Mean over bins in each of the 48 bands."""
    b,t = x.shape[:2]
    pieces = x.split(tuple(GROUPS*w for w in WIDTHS),dim=2)
    return torch.cat([v.reshape(b,t,GROUPS,w,-1).mean(3) for v,w in zip(pieces,WIDTHS,strict=True)],2)


def spread(x):
    """Restore per-bin coefficients. Each gradient reduces over its own slice."""
    b,t = x.shape[:2]
    return torch.cat([v.unsqueeze(3).expand(-1,-1,-1,w,-1).reshape(b,t,GROUPS*w,-1)
                      for v,w in zip(x.split(GROUPS,dim=2),WIDTHS,strict=True)],dim=2)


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
    # The current full-band estimates determine which sources can receive energy.
    levels = power[:,:,:SHORT].mean(2)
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


H,K,PAST=128,32,14
POINTS=H*(PAST+2)
STRIDE=2*K+1
CARRY=PAST*STRIDE


def constants(control=False):
    def phase(t):
        return t[:,None]*torch.arange(K,dtype=torch.float64)[None]*(2.*math.pi/POINTS)
    samples=torch.arange(H,dtype=torch.float64)
    omega=phase(samples)
    tap=torch.arange(PAST+2,dtype=torch.float64)
    shift=phase(tap*H)
    rise=.5-.5*torch.cos(math.pi*((tap+.5)/10.).clamp_max(1.))
    rotations=torch.stack((torch.cos(shift),-torch.sin(shift)),-1)*rise[:,None,None]
    if control:
        # Keep the short observation in the same frequency grid.
        # Only the two immediately preceding 128-sample summaries may contribute.
        rotations[:PAST-2].zero_()
        factor=.5-.5*torch.cos(math.pi*(torch.arange(2,dtype=torch.float64)+.5)/2.)
        rotations[PAST-2:PAST]*=factor[:,None,None]
    first=torch.stack([omega.cos(),-omega.sin()],-1).flatten(1)
    down=.5+.5*torch.cos(math.pi*(samples+1.)/H)
    back=phase(samples+PAST*H)
    inverse=torch.stack([back.cos(),-back.sin()],-1)
    inverse[:,1:]*=2
    return dict(partial=first.float(),fade=down.float(),rotation=rotations.float(),
                waveform=(inverse.flatten(1).t()/POINTS).float().contiguous())


def compress(x,partial):
    return torch.cat((x@partial,x.square().sum(-1,keepdim=True)),dim=-1)


def spectrum(current,pending,past,partial,fade,rotation,control=False):
    """Inputs [B,4,2,T,128] and [B,4,2,14*65]. Uses FP32 matrix products."""
    b,_,_,n,_=current.shape
    first=compress(current,partial)
    last=compress(pending*fade,partial)
    history=torch.cat((past.reshape(b,4,2,PAST,STRIDE),first),3)
    rows=[history[:,:,:,j:j+n] for j in range(PAST+1)]+[last]
    real,imag=rotation.unbind(-1)
    def move(q,i):
        a=q[...,:2*K:2]
        c=q[...,1:2*K:2]
        return a*real[i]-c*imag[i],c*real[i]+a*imag[i]
    # Sum in a fixed order for every length and saved-state boundary.
    u,v=move(rows[0],0)
    ref=rows[0][...,-1]
    for idx in range(1,PAST+2):
        x,y=move(rows[idx],idx)
        u,v=u+x,v+y
        if idx<PAST:
            ref=ref+rows[idx][...,-1]
    # Limit low-frequency action into quiet destinations from the
    # current output. Both channels share one confidence factor.
    if control:
        prior=.5*(rows[PAST-2][...,-1]+rows[PAST-1][...,-1]).sum(2)
    else:
        prior=ref.sum(2)/PAST
    now=first[...,-1].sum(2)
    guard=(4.*now/(prior+1.e-10)).clamp_max(1.)
    z=torch.stack([u,v],-1).permute(0,3,4,1,2,5)
    return z,guard.transpose(1,2),history[:,:,:,n:].flatten(3).contiguous()


def reconstruct(z,waveform):
    return z.flatten(-2)@waveform
