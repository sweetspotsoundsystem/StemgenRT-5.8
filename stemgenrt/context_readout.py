"""Learn bounded Bass and Vocal waveform directions from the current estimates and causal mixture history."""
import torch
from torch import nn
from . import bass_mask_pilot as paired, bounded_readout as bounded, checkpoint

HOP=128
HISTORY=6*HOP
STEPS=1152
LR=.0015
RECIPE=paired.PairedHeadRecipe("bounded-context-waveform-v1",("current","context"),("projected_waveform",))


class ContextReadout(nn.Module):
    def __init__(self,arm,*,device=None):
        super().__init__()
        if arm not in RECIPE.arms:
            raise ValueError("Unknown contextual waveform readout")
        self.arm=arm
        self.sources=nn.Linear(8*HOP,64,bias=False,device=device)
        self.mixture=nn.Linear(2*HOP,24,bias=False,device=device)
        self.hidden=nn.Linear(64+3*24,96,bias=False,device=device)
        self.decoder=nn.Linear(96,2*HOP,bias=False,device=device)
        nn.init.zeros_(self.decoder.weight)
        self.register_buffer("taper",bounded.boundary_taper().to(device=device))
        self.provenance={}

    def direction(self,mix,drums,bass,vocals,history):
        """Return two stereo correction directions with unit norm at most one per hop."""
        blocks=torch.stack((mix,drums,bass,vocals),dim=2).unflatten(-1,(-1,HOP))
        scale=blocks.square().mean((1,2,4),keepdim=True).clamp_min(1e-10).sqrt()
        current=(blocks/scale).transpose(2,3)
        stereo=torch.cat((current,current.flip((1,))),dim=3).flatten(-2)
        source_code=torch.tanh(self.sources(stereo))
        audio=torch.cat((history,mix),dim=-1).unflatten(-1,(-1,HOP))
        normalized=audio/audio.square().mean((1,3),keepdim=True).clamp_min(1e-10).sqrt()
        pair=torch.cat((normalized,normalized.flip((1,))),dim=-1)
        code=torch.tanh(self.mixture(pair))
        present=code[:,:,6:]
        previous=(code[:,:,:-6],code[:,:,3:-3]) if self.arm=="context" else (present,present)
        hidden=torch.tanh(self.hidden(torch.cat((source_code,*previous,present),dim=-1)))
        direction=self.decoder(hidden).unflatten(-1,(2,HOP)).permute(3,0,1,2,4)*self.taper
        return direction/torch.sqrt(1+direction.square().sum((2,4),keepdim=True))

    def apply_direction(self,mix,bass,vocals,unit):
        base=torch.stack((bass,vocals)).unflatten(-1,(-1,HOP))
        x=mix.unflatten(-1,(-1,HOP))
        norm=lambda v:v.square().sum((2,4),keepdim=True).sqrt()
        radius=torch.minimum(bounded.SOLO_LIMIT*norm(x-base),bounded.ABSENT_LIMIT*norm(base))
        y=(base+radius*unit).flatten(-2)
        return y[0],y[1],radius

    def forward(self,mix,drums,bass,vocals,history):
        direction=self.direction(mix,drums,bass,vocals,history)
        bass,vocals,_=self.apply_direction(mix,bass,vocals,direction)
        return bass,vocals

    def specification(self):
        return {"schema":RECIPE.schema,"arm":self.arm,"additional_states":0,"history_samples":HISTORY if self.arm=="context" else 0,
                "parameters":sum(t.numel() for t in self.parameters()),"solo_error_budget_db":.08,"absent_level_budget_db":.20,
                "coefficient_sha256":checkpoint.state_sha256(parameters(self)),"training":self.provenance}


def parameters(model):
    return dict(model.named_parameters())


def deploy(path,digest,arm,peers):
    if checkpoint.file_sha256(path)!=digest or arm not in RECIPE.arms:
        raise ValueError("Require the registered contextual readout checkpoint and arm")
    payload=paired.validated_payload(torch.load(path,map_location="cpu",weights_only=True),recipe=RECIPE,learning_rate=LR)
    if (payload["step"]!=STEPS or payload["steps"]!=STEPS or payload["parents"]!=peers
            or set(peers)!={"drums","bass","vocals"} or len(payload["rng"]["cuda"])!=1
            or any(row.get("training_device")!="cuda:0" for row in payload["history"])):
        raise ValueError("Require the completed contextual CUDA fit and its three matching peers")
    model=ContextReadout(arm).eval().requires_grad_(False)
    paired.apply_heads(model,payload["arms"][arm]["parameters"],parameters=parameters)
    model.provenance={"plan_sha256":payload["plan_sha256"],"checkpoint_sha256":digest,"updates":STEPS,"parents":dict(peers)}
    return model
