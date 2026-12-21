"""Exchange sound within the stereo sum and difference separately."""
import torch

from . import window_spectrum as bank

CUES = 12


def coherence(z,pairs):
    """Return real and imaginary side cross-products for all six unordered pairs.

    Normalize by total stereo energy so a nearly mono input receives small
    cues. Each complex product uses the conjugate of the second source.
    These features are invariant to exchanging left and right.
    """
    # Sum each complex channel before adding the two powers. Exchanging
    # channels then preserves even the floating-point reduction order.
    a,b = z.square().sum(-1).unbind(-1)
    power = a+b
    side = z[...,0,:]-z[...,1,:]
    left,right = (side.index_select(3,p) for p in pairs.unbind(0))
    real = .5*(left*right).sum(-1)
    imag = .5*(left[...,1]*right[...,0]-left[...,0]*right[...,1])
    bands = bank.group(torch.cat((power,real,imag),dim=-1))
    energy,re,im = bands.split((4,6,6),dim=-1)
    floor = power.mean(2).sum(-1,keepdim=True)[:,:,None,:]*1.e-4+bank.EPS
    amplitude = torch.sqrt(energy+floor)
    scale = amplitude.index_select(3,pairs[0])*amplitude.index_select(3,pairs[1])
    return torch.cat((re/scale,im/scale),dim=-1)


def transfer(z,mid,side,gate):
    """One complex 3 by 4 transfer per axis, with no cross-feed between axes."""
    l,r = z.unbind(-2)
    axes = torch.stack((.5*(l+r),.5*(l-r)),dim=-2)
    a,b = axes.unbind(-1)
    def matrix(coefficients):
        return bank.spread(coefficients).reshape(z.size(0),z.size(1),bank.LOW,3,4,2)
    real,imag = torch.stack((matrix(mid),matrix(side)),dim=-2).unbind(-1)
    def apply(weights,x):
        return (weights*x.unsqueeze(-3)).sum(-2)
    re = apply(real,a)-apply(imag,b)
    im = apply(real,b)+apply(imag,a)
    center,width = torch.stack((re,im),dim=-1).unbind(-2)
    result = torch.stack((center+width,center-width),dim=-2)*gate[:,:,None,:,None,None]
    return result.permute(0,1,3,4,2,5)
