import json

import numpy as np
import pytest
import torch

from stemgenrt import checkpoint, drum_waveform_calibration as method
from stemgenrt.specialist import SpecialistSeparator


def drum():
    torch.manual_seed(65)
    return SpecialistSeparator(source="drums",band_width=16,global_width=16,layers=1,waveform_basis=12).eval()


def test_basis_reconstructs_folded_scored_samples_and_flush():
    parent=drum()
    with torch.no_grad():
        parent.waveform_decode.weight.mul_(60)
    audio=torch.randn(2,2,12*128)*.2
    pos=np.r_[method.positions(8*128,"song",1024,87),8*128-1].astype(np.int64)
    original,basis=method.sampled_basis(parent,audio,4*128,pos)
    delta=np.linspace(-.45,.45,parent.waveform_basis)
    model=method.fold(parent,delta)
    with torch.inference_mode():
        stream=model.render(torch.nn.functional.pad(audio,(0,128)))
        out=stream.deployed[:,0,:,5*128:]
        torch.testing.assert_close(original[:,:,pos]+basis@torch.tensor(delta,dtype=torch.float32),out[:,:,pos],atol=2e-6,rtol=2e-5)
        first=model.render(audio[...,:5*128]);tail=model.render(torch.nn.functional.pad(audio[...,5*128:],(0,128)),first.state)
        torch.testing.assert_close(tail.deployed[:,0],out,atol=2e-6,rtol=2e-5)
    assert all(torch.equal(value,model.state_dict()[name]) for name,value in parent.state_dict().items() if name!="waveform_decode.weight")
    assert checkpoint.state_sha256(method.fold(parent,np.zeros(12)).state_dict())==checkpoint.state_sha256(parent.state_dict())


def test_paired_fit_optimizes_the_same_bounded_objective():
    rng=np.random.default_rng(18)
    x=rng.normal(size=(50,8));x[:,2]+=x[:,1]
    y=x@np.array([1.,-1.2,.6,.15,-.3,.72,0.,.25])
    b=np.column_stack((x,-y));q=b.T@b
    fits=method.solve(q);h,g=method.regularized(q)
    basis,scalar=fits["basis"],fits["scalar"]
    np.testing.assert_allclose(basis,np.clip(basis-(h@basis+g)/np.diag(h),-.5,.5),atol=2e-9)
    assert np.all(scalar==scalar[0])
    assert scalar[0]==pytest.approx(np.clip(-g.sum()/h.sum(),-.5,.5))
    assert np.max(np.abs(basis))==pytest.approx(.5)
    assert basis@h@basis+2*g@basis < scalar@h@scalar+2*g@scalar


def test_training_receipt_binds_drum_weights_and_both_peers(tmp_path):
    parent=drum();peers={"drums":checkpoint.state_sha256(parent.state_dict()),"vocals":"a"*64,"bass":"b"*64}
    arms={}
    for name,x in (("scalar",np.full(12,.2)),("basis",np.linspace(-.2,.2,12))):
        arms[name]={"delta":x.tolist(),"state_sha256":checkpoint.state_sha256(method.fold(parent,x).state_dict())}
    path=tmp_path/"fit.json"
    path.write_text(json.dumps({"schema":method.SCHEMA,"peers":peers,"arms":arms,"dimension":12,
                                "plan_sha256":"e"*64,"counts":{"musdb":12,"moises":10}}))
    digest=checkpoint.file_sha256(path)
    model=method.deploy(parent,peers,path,digest,"basis")
    assert model.provenance["drum_waveform_calibration"]["artists"]==22
    with pytest.raises(ValueError,match="original"):
        method.deploy(parent,peers|{"vocals":"c"*64},path,digest,"basis")
    with pytest.raises(ValueError,match="digest"):
        method.deploy(parent,peers,path,"f"*64,"scalar")
    with pytest.raises(ValueError,match="gain vector"):
        method.fold(parent,np.full(12,np.nan))
