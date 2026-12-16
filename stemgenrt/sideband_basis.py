"""Resolve temporal phase on ten low bands, move energy only between Drums and Bass."""
import math
import torch
from torch.nn import functional as F

BINS, TIME, CENTER = 10,16,12
SHAPE = (TIME+3,BINS,4,2,2)
ARMS = ("local","joint","short")
EPS = 1.e-10
DENSE = ((48,24),(72,24),(24,8))
CAP = .35


def constants(arm):
    """Real matrices for a time Fourier transform phased at the frame of interest.

    The analysis hop is one fourth of the FFT length. A tone at the center
    of bin b advances b/4 cycles per hop. Frequency q is an offset in steps
    of 1/16 cycles per hop. The reference time is three hops behind input.
    Summation across q returns that exact frame in all three bases.
    """
    if arm not in ARMS:
        raise ValueError("Unknown temporal basis")
    b = torch.arange(1,BINS+1,dtype=torch.float64)[:,None,None]
    q = torch.arange(-TIME//2,TIME//2,dtype=torch.float64)[None,None,:]
    lag = torch.arange(TIME,dtype=torch.float64)[None,:,None]-CENTER
    radians = -2.*math.pi*lag*(b/4.+q/TIME)
    weight = (lag.abs()<=3).double() if arm=="short" else torch.ones_like(lag)
    c,s = (fn(radians)*weight/TIME for fn in (torch.cos,torch.sin))
    # [Re, Im] row vector times [[c,s],[-s,c]].
    basis = torch.stack((c,s,-s,c),-1).reshape(BINS,TIME,TIME,2,2)
    matrix = basis.permute(0,1,3,2,4).contiguous().reshape(BINS,2*TIME,2*TIME)
    reference = (-2.*math.pi/TIME)*lag
    return dict(basis=matrix.float(),lag=reference.float(),offset=q.reshape(TIME).float())


def frequency(x,arm):
    """Estimate a signed offset in cycles per 16 frames from four lag-16 pairs.

    A constant lower-frequency tone and its higher harmonics
    need not agree. All four estimates and both channels vote together
    within each carrier. At zero power default to the fixed grid.
    """
    past = x[:,:-TIME]
    now = x[:,TIME:]
    dot = (now*past).sum((-1,-2,-3))
    cross = (now[...,1]*past[...,0]-now[...,0]*past[...,1]).sum((-1,-2))
    power = (now.square()+past.square()).sum((-1,-2,-3))
    def four(a):
        return (a[:,:-3]+a[:,1:-2])+(a[:,2:-1]+a[:,3:])
    real,imag = four(dot),four(cross)
    energy = .5*four(power)
    # Bias by a small fraction of local energy when the lag nearly cancels.
    re = real+.01*energy+EPS
    if arm=="local":
        return torch.zeros_like(real)
    tiny = (re.abs()+imag.abs())<EPS
    safe = torch.where(tiny,torch.ones_like(re),re)
    # A quotient of two nonnegative values keeps export away from 0/0.
    rise = imag.abs()
    run = safe.abs()
    angle = torch.atan(torch.minimum(run,rise)/torch.maximum(run,rise))
    angle = torch.where(rise>run,.5*math.pi-angle,angle)
    angle = torch.where(safe<0.,math.pi-angle,angle)
    return torch.where(imag<0.,-angle,angle)/(2.*math.pi)


def rotate(sequence,shift,lag):
    angle = shift[:,:,None,:]*lag
    c,s = (fn(angle)[:,:,:,:,None,None] for fn in (torch.cos,torch.sin))
    a,b = sequence.unbind(-1)
    return torch.stack((a*c-b*s,a*s+b*c),-1)


def split(z,old,basis,lag,arm,export=False):
    """One complex 16-point spectrum per channel, source, time and carrier."""
    b,n = z.shape[:2]
    x = torch.cat((old,z[:,:,1:BINS+1]),1)
    shift = frequency(x,arm)
    segment = x[:,4:]
    if export:
        sequence = torch.stack([segment[:,i:i+TIME] for i in range(n)],dim=1)
    else:
        sequence = segment.unfold(1,TIME,1).movedim(-1,2)
    sequence = rotate(sequence,shift,lag)
    flat = sequence.permute(3,0,1,4,5,2,6).reshape(BINS,-1,TIME*2)
    sub = torch.matmul(flat,basis).reshape(BINS,b,n,4,2,TIME,2)
    return sub.permute(1,2,0,5,3,4,6),shift,x[:,n:].contiguous()


def analyze(sub,carrier,shift,offset):
    """Features and a present-energy limit. Both depend only on the original estimates."""
    energy = sub.square().sum((-1,-2))
    side = .5*(sub[...,0,:]-sub[...,1,:]).square().sum(-1)
    cell = energy.sum(-1,keepdim=True)
    previous = cell.sum(3,keepdim=True)
    current = carrier[:,:,1:BINS+1].square().sum((-1,-2,-3)).unsqueeze(-1).unsqueeze(-1)
    floor = (previous+current)*1.e-5+EPS
    local = (energy/(cell+floor)).sqrt()
    share = (energy/(previous+floor)).sqrt()
    width = side/(energy+floor)
    a,b = sub[:,:,:,:,0],sub[:,:,:,:,1]
    scale = ((energy[...,0]+floor[...,0])*(energy[...,1]+floor[...,0])).sqrt()
    real = (a*b).sum((-1,-2))/scale
    imag = (a[...,1]*b[...,0]-a[...,0]*b[...,1]).sum(-1)/scale
    phase = (shift.unsqueeze(-1)+offset)*(2.*math.pi/TIME)
    xy = torch.stack((torch.cos(phase),torch.sin(phase)),-1)
    features = torch.cat([local,share,width,real.unsqueeze(-1),imag.unsqueeze(-1),xy],-1)
    gate = current/(current+.10*previous+EPS)
    return features,gate


def coefficients(features,shared,layers):
    """Use each bin's common 32 channels and its own temporal spectrum."""
    first,near,last = layers
    context = shared[:,:,1:BINS+1,None,:].expand(-1,-1,-1,TIME,-1)
    x = F.silu(first(torch.cat((features,context),-1)))
    # Frequency along an analysis trajectory is cyclic.
    left = torch.cat((x[:,:,:,-1:],x[:,:,:,:-1]),3)
    right = torch.cat((x[:,:,:,1:],x[:,:,:,:1]),3)
    h = x+F.silu(near(torch.cat((left,x,right),-1)))
    return CAP*torch.tanh(last(h))


def move(sub,weights,presence,gate):
    """Apply one complex weight to each source, identically on both stereo channels."""
    re,im = weights.reshape(*weights.shape[:-1],4,2).unbind(-1)
    real,imag = sub.unbind(-1)
    def total(c,x):
        return (c.unsqueeze(-1)*x).sum(-2).sum(3)
    a = total(re,real)-total(im,imag)
    b = total(re,imag)+total(im,real)
    keep = (gate[:,:,0]*gate[:,:,1]).sqrt()[:,:,None,None,None]
    delta = torch.stack((a,b),-1)*(presence*keep)
    return delta.permute(0,1,3,2,4)


def add(spectrum,delta):
    """Restrict redistribution to positive low bins. Leave DC and all higher bins untouched."""
    drums,bass,vocals = spectrum.unbind(2)
    change = F.pad(delta,(0,0,1,spectrum.size(-2)-BINS-1))
    return torch.stack((drums+change,bass-change,vocals),dim=2)
