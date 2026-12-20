from types import SimpleNamespace

import pytest
import torch

from stemgenrt import drum_conditioned_bass as cascade, shared_bass_training as model


def test_activity_matches_the_original_operator_and_has_finite_derivatives_at_silence():
    g=torch.Generator().manual_seed(970)
    m=torch.randn(3,2,128*24+81,generator=g)*.3
    m[0].zero_()
    b=(.06*m).clone()
    b[1]=m[1]
    b.requires_grad_()
    actual=cascade.activity(m,b,"cpu",output_device="cpu")
    powers=[]
    for x in (m,b.detach(),m-b.detach()):
        x=torch.nn.functional.pad(x,(0,(-x.shape[-1])%128)).double().unflatten(-1,(-1,128))
        power=x.square().mean((1,3))
        past=torch.stack([power[:,max(0,i-16):i].sum(1)/16 for i in range(power.shape[-1])],1)
        powers.append(past.sqrt())
    mr,br,rr=powers;clip=lambda x:((x-.02)/.08).clamp(0,1)
    gate=(clip(br/mr.clamp_min(1e-8))*clip(rr/mr.clamp_min(1e-8))*((mr-.002)/.008).clamp(0,1)).float()
    prev=torch.nn.functional.pad(gate[:,:-1],(1,0))
    fade=(.5-.5*torch.cos(torch.arange(128,dtype=torch.float64)*(torch.pi/127))).float()
    expected=(prev[...,None]+(gate-prev)[...,None]*fade).flatten(1)[...,:m.shape[-1]]
    torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-7)
    gradient,=torch.autograd.grad(actual.sum(),b)
    assert gradient.isfinite().all() and not gradient[0].any() and not gradient[1].any() and gradient[2].abs().max()>0


def test_both_training_passes_match_physical_cascade_alignment_and_interventions():
    class Child:
        def render(self,x,state=None):
            last=torch.zeros_like(x[...,:128]) if state is None else state
            aligned=torch.cat((last,x),-1)[...,:x.shape[-1]]
            return SimpleNamespace(delayed_mixture=aligned,deployed=(.07*torch.tanh(1.4*aligned))[:,None],state=x[...,-128:])
    x=torch.randn(2,2,128*23,generator=torch.Generator().manual_seed(80))*.2
    drums=.2*x
    direct,actual,second=model.capture(Child(),x,drums,128*17,.53)
    first=cascade.stream(Child(),x,"cpu");conditioned=cascade.stream(Child(),x-drums,"cpu")
    gate=cascade.activity(x,first,"cpu")[:,None]
    sl=slice(128*17,None)
    torch.testing.assert_close(direct,first[...,sl]);torch.testing.assert_close(second,conditioned[...,sl])
    torch.testing.assert_close(actual,(first+.53*(gate*(conditioned-first)))[...,sl])
    # A legitimate closed gate sends the upstream derivative entirely to the direct output.
    a=x.detach().clone().requires_grad_();b=x.detach().clone().requires_grad_()
    for g in (torch.zeros_like(x),torch.full_like(x,.85)):
        combined=a+.53*(g*(b-a))
        upstream,l,r=torch.autograd.grad(combined.square().mean(),(combined,a,b))
        weight=(upstream*.53)*g
        torch.testing.assert_close(l,upstream-weight);torch.testing.assert_close(r,weight)
        assert bool(r.count_nonzero())==bool(g.count_nonzero())

    media={"mixture":x[0],"bass":x[0]*.3,"other":x[0]*.27}
    for guard in ("bass_solo","bass_absent"):
        w,b,o=model.views(media,guard)
        assert torch.equal(w[1],-w[0]) and torch.equal(b[1],-b[0]) and torch.equal(o[1],-o[0])
        if guard=="bass_solo":assert torch.equal(w[2],b[2]) and not o[2].any()
        else:assert not b[2].any() and torch.equal(w[2],w[0]-b[0]) and torch.equal(o[2],o[0])
    with pytest.raises(ValueError,match="intervention"):model.views(media,"x")
