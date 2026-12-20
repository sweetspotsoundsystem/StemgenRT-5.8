import pytest
import torch

from stemgenrt import bass_recurrent_mask_interpolation as model
from stemgenrt.bass_interpolation_training import select,views


def test_signed_tensor_scales_reproduce_native_endpoints_and_tie_order():
    g=torch.Generator().manual_seed(58)
    a=torch.randn(3,5,generator=g);b=torch.randn(3,5,generator=g)
    assert model.mix_tensor(a,b,0) is a and model.mix_tensor(a,b,1) is b
    torch.testing.assert_close(model.mix_tensor(a,b,-.5),(a.double()-.5*(b.double()-a.double())).float(),rtol=0,atol=0)
    pairs=model.controls();assert len(set(pairs))==25 and pairs[0]==(0.,0.) and len({model.name(s) for s in pairs})==25
    with pytest.raises(RuntimeError,match="CUDA"):select([],"tied","cpu")
    with pytest.raises(ValueError):model.mix_tensor(a,b,1.5)
    with pytest.raises(ValueError):model.mix_tensor(a,b[:1],0)


def test_fresh_calibration_addresses_stay_outside_optimizer_and_each_other():
    tracks=[];schedule=[]
    for i in range(24):
        t=dict(id=str(i),name="Song "+str(i),artist="Artist "+str(i),root=str(i%2),frames=128*250)
        tracks.append(t);schedule.append({"id":t["id"],"offset":128*52})
    old=dict(fit=tracks,schedule=schedule,warmup_samples=128*4,train_scored_samples=128*8)
    result=model.passages(old,67,128*3,128*13)
    assert model.passages(old,67,128*3,128*13)==result and len(result)==24
    for artist in result:
        intervals=sorted((r["offset"],r["offset"]+16*128) for r in artist["clips"])
        assert len(intervals)==4 and all(e<=52*128 or b>=64*128 for b,e in intervals)
        assert all(u[1]<=v[0] for u,v in zip(intervals,intervals[1:]))
    media={k:torch.randn(2,11,generator=torch.Generator().manual_seed(j)) for j,k in enumerate(("mixture","drums","bass","vocals","other"))}
    mix,truth=views(media)
    assert torch.equal(mix[1],media["bass"]) and torch.equal(mix[2],media["mixture"]-media["bass"])
    for k,rows in truth.items():
        assert torch.equal(rows[0],media[k])
        assert torch.equal(rows[1 if k=="bass" else 2],media[k]) and not rows[2 if k=="bass" else 1].any()
