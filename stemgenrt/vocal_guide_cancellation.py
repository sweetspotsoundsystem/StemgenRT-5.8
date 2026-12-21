"""Condition the residual vocal expert on a partial voice guide and remove its direct response."""
import torch

from . import bounded_residual_vocals as bounds, drum_conditioned_bass as cascade
from . import parallel_residual_vocals as early, residual_vocal, vocal_correction_shrinkage as shrink
from .peer_readout_training import read, sha

SCHEMA = "vocal-guide-cancellation-v1"
ARMS = ("direct_guide", "guide_response")
BASE = "parallel"
GUIDE_GAIN = .5


def previous(p):
    source = p["early_source"]
    if sha(source["plan"]) != source["plan_sha256"]:
        raise ValueError("The original parallel caller changed")
    old = read(source["plan"])
    if (p["schema"] != SCHEMA or old["schema"] != early.SCHEMA or p["guide_gain"] != GUIDE_GAIN
            or any(p[k] != old[k] for k in ("peers","teacher","shrinkage","projected_reference","parallel_graphs","correction_gain","teacher_gain"))):
        raise ValueError("The guided and original callers must use the same five frozen specialists")
    return old


def remove_guide(combined, voice, response, arm):
    if arm == "direct_guide":
        return combined - GUIDE_GAIN*voice
    if arm == "guide_response" and response is not None:
        return combined - response
    raise ValueError("Select physical or estimated guide removal")


@torch.inference_mode()
def signals(peers, mix, device, teacher_gain, donor, knots, arms):
    if not arms or len(arms)!=len(set(arms)) or not set(arms)<=set((*ARMS,BASE)):
        raise ValueError("Select distinct registered guide callers")
    d, first, bass, v, _ = residual_vocal.base_signals(peers, mix, device, teacher_gain)
    e = mix-((d+first)+v)
    reference = cascade.stream(donor,e,device) if BASE in arms else None
    use_guides = any(a in ARMS for a in arms)
    guide = GUIDE_GAIN*v if use_guides else None
    combined = cascade.stream(donor,e+guide,device) if use_guides else None
    response = cascade.stream(donor,guide,device) if "guide_response" in arms else None
    outputs = {a: torch.empty_like(v) for a in arms}
    cert = {a: torch.zeros((len(mix),3,2),dtype=torch.float64,device=device) for a in arms}
    history = torch.zeros((len(mix),2,shrink.WINDOW-1),dtype=torch.float64,device=device)
    for at in range(0,mix.shape[-1],cascade.BLOCK):
        sl = slice(at,at+cascade.BLOCK)
        m,voice = (w[...,sl].to(device) for w in (mix,v))
        fraction,history = shrink.activity(m,voice,history)
        fixed = torch.stack([bounds.bound_ratios(m,w[...,sl].to(device),w[...,sl].to(device)) for w in (d,bass)],1)
        total = combined[...,sl].to(device) if use_guides else None
        isolated = response[...,sl].to(device) if response is not None else None
        for arm in arms:
            extra = reference[...,sl].to(device) if arm==BASE else remove_guide(total,voice,isolated,arm)
            y = early.correction(m,voice,extra,fraction,knots)
            outputs[arm][...,sl] = y.cpu()
            cert[arm][:,:2] = torch.maximum(cert[arm][:,:2],fixed)
            cert[arm][:,2] = torch.maximum(cert[arm][:,2],bounds.bound_ratios(m,voice,y))
    return (d,first,bass,v,{}),outputs,cert


def render(peers,mix,device,gain,donor,knots,arm):
    (d,_,b,_,_),vocals,_ = signals(peers,mix,device,gain,donor,knots,(arm,))
    v = vocals[arm]
    return torch.stack((d,b,v,mix-((d+b)+v)),1)


class GuidedSession(early.ParallelSession):
    """Advance each guide input on its own recurrent history and cancel the aligned response."""
    worker_count = 3

    @classmethod
    def from_caller(cls,plan_path,plan_sha,arm,*,trace=None):
        if sha(plan_path)!=plan_sha or arm not in ARMS:
            raise ValueError("Changed vocal guide plan or arm")
        p = read(plan_path)
        old = previous(p)
        settings = early.load_settings(old,old["shrinkage"]["checkpoint"],old["shrinkage"]["checkpoint_sha256"],"cpu")
        ref = old["projected_reference"]
        expectation = dict(arm="projected_objective",plan_sha256=ref["plan_sha256"],checkpoint_sha256=ref["checkpoint_sha256"])
        host = cls.from_graphs(old["parallel_graphs"],old["teacher_gain"],settings,"projected_vocal_expert",expectation,trace=trace)
        host.arm = arm
        return host

    def __init__(self,parent,bass,donor,bass_gain,knots,*,trace=None):
        self.guide_branch = early._Branch(donor)
        self.arm = "guide_response"
        super().__init__(parent,bass,donor,bass_gain,knots,trace=trace)

    def reset(self):
        super().reset()
        self.guide_branch.reset()

    def submit_vocals(self,early_audio,voice):
        guide = GUIDE_GAIN*voice
        combined = self.workers.submit(self._call,"guided_vocals",self.donor,early_audio+guide)
        if self.arm=="direct_guide":
            return (combined,)
        isolated = self.workers.submit(self._call,"isolated_guide",self.guide_branch,guide)
        return combined,isolated

    def vocal_residual(self,estimates,voice):
        response = estimates[1] if self.arm=="guide_response" else None
        return remove_guide(estimates[0],voice,response,self.arm)
