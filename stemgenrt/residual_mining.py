"""Recover source-shaped errors from residual Other using the original independent specialists."""
import numpy as np
import torch

from . import checkpoint, drum_conditioned_bass as cascade, fader_null
from .peer_readout_training import sha

SCHEMA="mine-residual-other-v1"
ARMS=("raw","odd","reference_background")
PRACTICAL=ARMS[:2]


@torch.inference_mode()
def signals(peers,mix,device,gain,arms,clean_other=None):
    if not arms or not set(arms)<=set(ARMS) or "reference_background" in arms and (clean_other is None or clean_other.shape!=mix.shape):
        raise ValueError("Unknown residual-mining arm or absent clean background")
    first,drums,vocals,direction=cascade.outputs(peers,mix,device)
    bass=first+gain*direction["second_pass"]
    other=mix-((drums+bass)+vocals)
    moves={arm:[] for arm in arms}
    for name in fader_null.SOURCES[:3]:
        child=peers[name]
        raw=cascade.stream(child,other,device)
        if "raw" in arms:
            moves["raw"].append(raw)
        if "odd" in arms:
            opposite=cascade.stream(child,-other,device)
            moves["odd"].append(.5*(raw-opposite))
        if "reference_background" in arms:
            moves["reference_background"].append(raw-cascade.stream(child,clean_other,device))
    return first,(drums,bass,vocals,other),moves


def apply(mix,three,correction,weights):
    stems=three+weights.to(three.dtype).reshape(1,3,1,1)*correction
    drums,bass,vocals=stems.unbind(1)
    return torch.cat((stems,(mix-((drums+bass)+vocals))[:,None]),1)


def load_weights(p,path,digest,plan_sha,device):
    if sha(path)!=digest:
        raise ValueError("Changed residual-mining checkpoint")
    obj=torch.load(path,map_location="cpu",weights_only=True)
    weights=obj["weights"]
    if (p["schema"]!=SCHEMA or obj["schema"]!=SCHEMA or obj["plan_sha256"]!=plan_sha or obj["peers"]!=p["peers"]
            or obj["teacher"]!=p["teacher"] or obj["device"]!="cuda:0" or tuple(weights)!=ARMS or checkpoint.state_sha256(weights)!=obj["state_sha256"]
            or any(w.shape!=(3,) or w.dtype!=torch.float64 or not ((w>=0)&(w<=1)).all() for w in weights.values())):
        raise ValueError("Invalid residual-mining coefficients or source identities")
    return {name:w.to(device) for name,w in weights.items()}


@torch.inference_mode()
def render(peers,mix,device,gain,weights,arm):
    if arm not in PRACTICAL:
        raise ValueError("Use a reference-free residual-mining arm")
    _,sources,directions=signals(peers,mix,device,gain,(arm,))
    result=torch.empty((len(mix),4,2,mix.shape[-1]),dtype=torch.float32)
    for left in range(0,mix.shape[-1],cascade.BLOCK):
        sl=slice(left,left+cascade.BLOCK)
        pack=lambda src:torch.stack([x[...,sl].to(device) for x in src],1)
        result[...,sl]=apply(mix[...,sl].to(device),pack(sources[:3]),pack(directions[arm]),weights).cpu()
    return result


class ResidualMiningSession:
    """Compose the fitted two-pass graph and independent specialist graph at three-hop delay."""
    def __init__(self,base_session,base_info,residual_session,residual_info,arm,weights):
        if (arm not in PRACTICAL or base_info.get("arm")!="second_pass" or base_info.get("graph_alignment_samples")!=256
                or residual_info.get("graph_alignment_samples")!=128 or base_info.get("child_weight_sha256")!=residual_info.get("child_weight_sha256")
                or any(s.get("sample_rate")!=44100 or s.get("hop_samples")!=128 for s in (base_info,residual_info))):
            raise ValueError("Mismatched residual and primary streaming graphs")
        self.base,self.base_contract=base_session,base_info["interface"]
        self.residual,self.res_contract=residual_session,residual_info["interface"]
        self.arm=arm
        self.weights=np.array(weights,dtype=np.float32,copy=True)
        if self.weights.shape!=(3,) or not np.all((self.weights>=0)&(self.weights<=1)):
            raise ValueError("Incorrect residual-mining gains")
        self.reset()

    def reset(self):
        self.base_state=[np.zeros(s,np.float32) for s in self.base_contract["input_shapes"][2:]]
        self.res_states=[[np.zeros(s,np.float32) for s in self.res_contract["input_shapes"][1:]] for _ in range(2 if self.arm=="odd" else 1)]
        self.inputs=[None,None]
        self.pending=None

    def combine(self,base,delta,wave,valid):
        return base+self.weights.reshape(1,3,1,1)*delta

    def step(self,chunk,valid):
        if chunk.shape!=(1,2,128) or chunk.dtype!=np.float32 or not isinstance(valid,(int,np.integer)) or not 0<=valid<=128:
            raise ValueError("Expected a stereo hop and its valid sample count")
        current=chunk.copy()
        current[...,valid:]=0
        feeds=[current,np.array([valid],np.float32),*self.base_state]
        separated,*state=self.base.run(None,dict(zip(self.base_contract["input_names"],feeds,strict=True)))
        physical=self.inputs[0]
        output=np.zeros((1,4,2,128),np.float32)
        next_res=self.res_states
        next_pending=self.pending
        if physical is not None:
            wave,count=physical
            other=separated[:,3].copy()
            other[...,count:]=0
            estimates,next_res=[],[]
            for sign,branch in zip((1,-1),self.res_states):
                estimate,*branch_state=self.residual.run(None,dict(zip(self.res_contract["input_names"],[sign*other,*branch],strict=True)))
                estimates.append(estimate[:,:3])
                next_res.append(branch_state)
            if self.pending is not None:
                delayed,base,previous_valid=self.pending
                delta=estimates[0] if self.arm=="raw" else .5*(estimates[0]-estimates[1])
                output[:,:3]=self.combine(base,delta,delayed,previous_valid)
                output[:,:3,...,previous_valid:]=0
                output[:,3]=delayed-((output[:,0]+output[:,1])+output[:,2])
            next_pending=(wave,separated[:,:3],count)
        self.base_state,self.res_states,self.pending=state,next_res,next_pending
        self.inputs=[self.inputs[1],(current,valid)]
        return output
