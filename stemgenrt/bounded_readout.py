"""A same-hop Bass/Vocals readout with exact isolated- and absent-source error budgets."""
import math

import torch
from torch import nn
from . import bass_mask_pilot as paired,checkpoint

HOP=128
SCALES=8
RECIPE=paired.PairedHeadRecipe("bounded-haar-bass-vocal-v1",("shared","subband"),("physical_other",))
STEPS=192
LR=.015
SOLO_LIMIT=10**(.08/20)-1
ABSENT_LIMIT=10**(.20/20)-1
SQRT_HALF=math.sqrt(.5)


def haar(blocks):
    details=[]
    low=blocks
    for _ in range(7):
        left,right=low[...,::2],low[...,1::2]
        details.append((left-right)*SQRT_HALF)
        low=(left+right)*SQRT_HALF
    return (low,*reversed(details))


def inverse(bands):
    low=bands[0]
    for high in bands[1:]:
        low=torch.stack(((low+high)*SQRT_HALF,(low-high)*SQRT_HALF),dim=-1).flatten(-2)
    return low


def boundary_taper():
    taper=torch.ones(HOP)
    rise=(.5-.5*torch.cos(torch.arange(16,dtype=torch.float64)*math.pi/16)).float()
    taper[:16]=rise
    taper[-16:]=rise.flip(0)
    return taper


class BoundedReadout(nn.Module):
    def __init__(self,arm):
        super().__init__()
        if arm not in RECIPE.arms:raise ValueError("Unknown bounded readout arm")
        self.arm=arm
        self.coefficients=nn.Parameter(torch.zeros(2,2,1 if arm=="shared" else SCALES))
        self.register_buffer("taper",boundary_taper())
        self.provenance={}

    def forward(self,mixture,drums,bass,vocals):
        """Operate on full emitted hops, preserving the first and last sample of every source hop."""
        other=mixture-((drums+bass)+vocals)
        blocks=torch.stack((mixture,drums,bass,vocals,other)).unflatten(-1,(-1,HOP))
        gains=self.coefficients.tanh()
        proposed=[]
        for i,band in enumerate(haar(blocks)):
            sources=band[1:]
            energies=sources.square().sum(dim=2,keepdim=True)
            w=energies[1:3]/energies.sum(0).clamp_min(1e-12)
            source=sources[1:3]
            coeff=gains[:,:,0 if self.arm=="shared" else i]
            receive=coeff[:,0].reshape(2,1,1,1,1)*w*(band[0]-source)
            give=coeff[:,1].reshape(2,1,1,1,1)*(1-w)*source
            proposed.append(receive-give)
        change=inverse(proposed)*self.taper
        base=blocks[2:4]
        def norm(x):return x.square().sum(dim=(2,4),keepdim=True).sqrt()
        bound=torch.minimum(SOLO_LIMIT*norm(blocks[0]-base),ABSENT_LIMIT*norm(base))
        scale=torch.minimum(torch.ones_like(bound),bound/change.square().sum(dim=(2,4),keepdim=True).clamp_min(1e-24).sqrt())
        updated=(base+scale*change).flatten(-2)
        return updated[0],updated[1]

    def specification(self):
        return {"schema":RECIPE.schema,"arm":self.arm,"additional_states":0,
                "parameters":self.coefficients.numel(),"solo_error_budget_db":.08,"absent_level_budget_db":.20,
                "coefficient_sha256":checkpoint.state_sha256({"coefficients":self.coefficients}),
                "training":self.provenance}


def parameters(readout):
    return {"coefficients":readout.coefficients}


def deploy(path,digest,arm,peers):
    if checkpoint.file_sha256(path)!=digest or arm not in RECIPE.arms:raise ValueError("Unknown bounded readout checkpoint or arm")
    saved=paired.validated_payload(torch.load(path,map_location="cpu",weights_only=True),recipe=RECIPE,learning_rate=LR)
    if (saved["step"]!=saved["steps"] or saved["steps"]!=STEPS or saved["parents"]!=peers or set(peers)!={"drums","bass","vocals"}
            or len(saved["rng"]["cuda"])!=1 or any(r.get("training_device")!="cuda:0" for r in saved["history"])):
        raise ValueError("Require a fully GPU-trained bounded readout with its exact three peers")
    readout=BoundedReadout(arm).eval().requires_grad_(False)
    paired.apply_heads(readout,saved["arms"][arm]["parameters"],parameters=parameters)
    readout.provenance={"plan_sha256":saved["plan_sha256"],"checkpoint_sha256":digest,"updates":STEPS,"parents":dict(peers)}
    return readout
