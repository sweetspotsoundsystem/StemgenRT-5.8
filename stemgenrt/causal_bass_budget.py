"""Spend earlier reductions in isolated-Bass error within bounded, causal hop intervals."""
import torch
from torch.nn import functional as F

from . import drum_conditioned_bass as cascade, hopwise_solo_bass as single
from .peer_readout_training import read, sha

SCHEMA="causal-bass-error-budget-v1"
HORIZONS={"short":16,"half_second":172}
ARMS=tuple(HORIZONS)
STRENGTHS=single.STRENGTHS
BOUNDS_MUTE=False


def step(mix,parent,proposal,width,state=None):
    """Return the physical output, carry for the next aligned block, and prefix-bound diagnostics."""
    if (width not in HORIZONS.values() or mix.ndim!=3 or mix.shape[1]!=2 or mix.shape[-1]==0
            or any(x.shape!=mix.shape or x.dtype!=torch.float32 or x.device!=mix.device for x in (mix,parent,proposal))):
        raise ValueError("Expected physical stereo float32 inputs and a registered horizon")
    m,b,y=(single._hops(x) for x in (mix,parent,proposal))
    center=m.double();zero=mix.new_zeros((len(mix),),dtype=torch.float64)
    if state is None:
        phase,credit,spent,baseline=0,zero,zero,zero
    else:
        phase,credit,spent,baseline,closed=state
        if (closed or not 0<=phase<width or any(x.shape!=zero.shape or x.device!=mix.device or x.dtype!=zero.dtype for x in (credit,spent,baseline))):
            raise ValueError("The preceding budget history ends at a partial hop or has the wrong geometry")
    def power(x):
        return (x.double()-center).square().sum((1,3))
    original=power(b);proposed=power(y);hops=original.shape[-1]
    right=(-(phase+hops))%width
    def grouped(values,initial):
        rows=F.pad(values,(phase,right)).reshape(len(mix),-1,width)
        rows[:,0,phase]+=initial
        return rows
    def physical(rows):
        return rows.flatten(1)[:,phase:phase+hops]
    increments=grouped(original-proposed,credit)
    total=increments.cumsum(-1)
    # Reflection at zero computes all per-hop balances without a per-hop host loop.
    balance=total-total.cummin(-1).values.clamp(max=0)
    incoming=physical(F.pad(balance[...,:-1],(1,0))).clone()
    incoming[:,0]=credit
    limit=(original+incoming).clamp_min(0)
    scale=(limit/proposed.clamp_min(torch.finfo(torch.float64).tiny)).clamp(max=1).sqrt()
    boundary=(center+(y.double()-center)*scale[:,None,:,None]).float()
    rounded=torch.where((proposed<=limit)[:,None,:,None],y,boundary)
    inward=torch.nextafter(rounded,m)
    corrected=torch.where((power(rounded)>limit)[:,None,:,None],inward,rounded)
    output=torch.where((power(corrected)<=limit)[:,None,:,None],corrected,b)
    penalty=physical(grouped(power(output)-original,spent).cumsum(-1))
    original_prefix=physical(grouped(original,baseline).cumsum(-1))
    fraction=(penalty/(3e-6*original_prefix).clamp_min(3e-12)).amax(-1).clamp_min(0)
    next_phase=(phase+hops)%width
    carry=(next_phase,physical(balance)[:,-1].clone() if next_phase else zero,
           penalty[:,-1].clone() if next_phase else zero,original_prefix[:,-1].clone() if next_phase else zero,
           bool(mix.shape[-1]%cascade.HOP))
    used=(proposed>original)&(incoming>0)
    accepted=used&(proposed<=limit)
    diagnostics=dict(maximum_rounding_fraction=fraction,credit_used_hops=used.sum(1),extra_accepted_hops=accepted.sum(1),hops=hops)
    return output.flatten(-2)[...,:mix.shape[-1]],carry,diagnostics


def load_weights(p,path,digest,plan_sha,device):
    return single.load_weights(p,path,digest,plan_sha,device,expected_schema=SCHEMA,expected_arms=ARMS)


def controls(p,device):
    ref=p["single_ball"];prior=read(ref["plan_path"])
    if sha(ref["plan_path"])!=ref["plan_sha256"] or prior["peers"]!=p["peers"] or prior["teacher"]!=p["teacher"]:
        raise ValueError("Changed original hopwise strict control")
    weight=single.load_weights(prior,ref["checkpoint_path"],ref["checkpoint_sha256"],ref["plan_sha256"],device)["strict"]
    return {"strict":("strict",float(weight))}


@torch.inference_mode()
def render(peers,mix,gain,strength,arm,device):
    if arm not in HORIZONS or float(strength) not in STRENGTHS:raise ValueError("Unregistered budget model")
    b,d,v,directions=cascade.outputs(peers,mix,device);out=torch.empty_like(b,device="cpu");state=None
    for left in range(0,mix.shape[-1],cascade.BLOCK):
        sl=slice(left,left+cascade.BLOCK)
        m,base,delta=(x[...,sl].to(device) for x in (mix,b,directions["second_pass"]))
        y,state,diagnostics=step(m,base,base+float(strength)*(gain*delta),HORIZONS[arm],state)
        if torch.any(diagnostics["maximum_rounding_fraction"]>1):raise ArithmeticError("Causal error budget exceeded")
        out[...,sl]=y.cpu()
    return torch.stack((d,out,v,mix-((d+out)+v)),1)
