"""Calibrate separate stereo mid and side gains for the projected early vocal correction."""
from itertools import product

import torch

from . import bounded_residual_vocals as bounds, checkpoint, drum_conditioned_bass as cascade, dual_bound_bass
from . import parallel_residual_vocals as early, residual_vocal, vocal_correction_shrinkage as shrink
from .peer_readout_training import read,sha

SCHEMA = "stereo-vocal-correction-gain-v1"
GRID = (0.,.25,.5,.625,.75,.875,1.,1.125,1.25)
ARMS = ("tied","mid_side")
BASE = "early_075"


def grid():
    return sorted(product(GRID,repeat=2),key=lambda w:((w[0]-.75)**2+(w[1]-.75)**2,abs(w[0]-w[1]),w))


def label(values):
    return "g_"+str(GRID.index(values[0]))+str(GRID.index(values[1]))


def passages(trained,bands,uniform,continuation,tracks,seed):
    used=trained|{"schedule":[*trained["schedule"],*continuation]}
    prior={"fit":[*bands["fit"],*uniform["fit"]]}
    return shrink.passages(used,prior,tracks,seed)


def previous(p):
    ref=p["early_source"]
    if sha(ref["plan"])!=ref["plan_sha256"]:raise ValueError("Changed early vocal source")
    old=read(ref["plan"])
    if old["schema"]!=early.SCHEMA or any(old[k]!=p[k] for k in ("teacher","teacher_gain","peers","shrinkage","projected_reference")):
        raise ValueError("The stereo calibration must use the original parallel caller")
    return old


def output(mix,voice,projected,fraction,values):
    """Mix the two stereo components in double precision and check the emitted FP32 hop."""
    if (not values or any(tuple(w) not in PAIRS for w in values) or mix.shape!=voice.shape or mix.shape!=projected.shape
            or mix.ndim!=3 or mix.shape[1]!=2 or mix.shape[-1]<1
            or any(x.dtype!=torch.float32 or x.device!=mix.device for x in (mix,voice,projected))
            or fraction.shape!=(len(mix),(mix.shape[-1]+127)//128) or fraction.device!=mix.device):
        raise ValueError("Expected registered gain pairs and matching stereo waveforms")
    d=projected.double()-voice.double()
    middle=(d[:,0]+d[:,1])*.5
    side=(d[:,0]-d[:,1])*.5
    results=[None]*len(values)
    tied=[i for i,(a,b) in enumerate(values) if a==b and a<=1.]
    if tied:
        knots=torch.tensor([[values[i][0]]*3 for i in tied],device=mix.device,dtype=torch.float64)
        for i,y in zip(tied,shrink.estimate(mix,voice,projected,fraction,knots),strict=True):
            results[i]=y
    remaining=[i for i in range(len(values)) if i not in tied]
    if remaining:
        gains=torch.tensor([values[i] for i in remaining],device=mix.device,dtype=torch.float64)
        mid=gains[:,0,None,None]*middle
        lateral=gains[:,1,None,None]*side
        proposal=(voice.double()+torch.stack((mid+lateral,mid-lateral),2)).float()
        count=len(remaining)
        repeat=lambda wave:wave[None].expand(count,*wave.shape).reshape(-1,2,wave.shape[-1])
        y=dual_bound_bass.project(repeat(mix),repeat(voice),proposal.flatten(0,1),bounds.BOUND_DB)
        for i,w in zip(remaining,y.unflatten(0,(count,len(mix))),strict=True):results[i]=w
    return torch.stack(results)


PAIRS=frozenset(product(GRID,repeat=2))


@torch.inference_mode()
def signals(peers,mix,device,bass_gain,donor,choices):
    drums,first,bass,v,_=residual_vocal.base_signals(peers,mix,device,bass_gain)
    extra=cascade.stream(donor,mix-((drums+first)+v),device)
    out={k:torch.empty_like(v) for k in choices}
    cert={k:torch.zeros((len(mix),3,2),dtype=torch.float64,device=device) for k in choices}
    history=torch.zeros((len(mix),2,15),device=device,dtype=torch.float64)
    names=list(choices)
    for left in range(0,mix.shape[-1],cascade.BLOCK):
        sl=slice(left,left+cascade.BLOCK)
        m,voice,add=(x[...,sl].to(device) for x in (mix,v,extra))
        full=bounds.project(m,voice,add,"nearest_waveform",.7)
        frac,history=shrink.activity(m,voice,history)
        fixed=[]
        for x in (drums,bass):
            y=x[...,sl].to(device);fixed.append(bounds.bound_ratios(m,y,y))
        for at in range(0,len(names),4):
            keys=names[at:at+4]
            rendered=output(m,voice,full,frac,[choices[k] for k in keys])
            for name,y in zip(keys,rendered,strict=True):
                out[name][...,sl]=y.cpu()
                maxima=torch.stack((*fixed,bounds.bound_ratios(m,voice,y)),1)
                cert[name]=torch.maximum(cert[name],maxima)
    return (drums,first,bass,v,{}),out,cert


def load(p,path,digest,plan_sha):
    if p["schema"]!=SCHEMA or sha(path)!=digest:raise ValueError("Changed stereo gain checkpoint")
    w=torch.load(path,map_location="cpu",weights_only=True)
    state=w["weights"]
    if (w["schema"]!=SCHEMA or w["device"]!="cuda:0" or w["plan_sha256"]!=plan_sha or w["early_source"]!=p["early_source"]
            or w["weights_sha256"]!=checkpoint.state_sha256(state) or tuple(state)!=ARMS or w["peers"]!=p["peers"]):
        raise ValueError("Changed stereo gain lineage or CUDA fit")
    choices={}
    for a,v in state.items():
        if v.shape!=(2,) or v.dtype!=torch.float64 or tuple(v.tolist()) not in PAIRS or a=="tied" and v[0]!=v[1]:
            raise ValueError("Invalid fitted stereo coefficients")
        choices[a]=tuple(v.tolist())
    return choices


def render(peers,mix,device,gain,donor,values):
    (d,_,b,_,_),vocals,_=signals(peers,mix,device,gain,donor,{"output":values})
    v=vocals["output"]
    return torch.stack((d,b,v,mix-((d+b)+v)),1)


class StereoGainSession(early.ParallelSession):
    @classmethod
    def from_calibration(cls,plan_path,plan_sha,checkpoint_path,checkpoint_sha,arm):
        if sha(plan_path)!=plan_sha or arm not in ARMS:raise ValueError("Changed stereo gain plan or arm")
        p=read(plan_path)
        value=load(p,checkpoint_path,checkpoint_sha,plan_sha)[arm]
        old=previous(p);ref=old["projected_reference"]
        known=early.load_settings(old,old["shrinkage"]["checkpoint"],old["shrinkage"]["checkpoint_sha256"],"cpu")
        expected=dict(arm="projected_objective",plan_sha256=ref["plan_sha256"],checkpoint_sha256=ref["checkpoint_sha256"])
        host=cls.from_graphs(old["parallel_graphs"],old["teacher_gain"],known,"projected_vocal_expert",expected)
        host.gains=value
        return host

    def vocal_output(self,mix,voice,extra):
        frac,self.history=shrink.activity(mix,voice,self.history)
        full=bounds.project(mix,voice,extra,"nearest_waveform",.7)
        return output(mix,voice,full,frac,[self.gains])[0]
