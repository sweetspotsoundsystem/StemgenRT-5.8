import numpy as np
import pytest
import torch
from torch.nn import functional as F

from stemgenrt import stereo_wiener as model
from stemgenrt.stereo_wiener_training import select


def audio(n):
    t=torch.arange(n)*.055
    first=torch.stack((torch.sin(t),torch.sin(t)))*.18
    second=torch.stack((torch.cos(t),-torch.cos(t)))*.18
    zero=torch.zeros_like(first)
    return torch.stack((first+second,first,second,zero,zero))[None]


def test_prior_stereo_covariance_recovers_coincident_mid_and_side_sources():
    x=audio(128*32);window=model.analysis_window("cpu")
    y,st=model.changes(x,None,window)
    lo=128*20
    assert y["spatial"][...,:128].allclose(y["power"][...,:128],atol=2e-7)
    a=y["spatial"][:,:2,...,lo:].square().mean()
    b=y["power"][:,:2,...,lo:].square().mean()
    assert a < .04*b and b>1e-5
    for changed,restore in ((-x,lambda z:-z),(x.flip((2,)),lambda z:z.flip((2,)))):
        alt,_=model.changes(changed,None,window)
        for role in model.ARMS:torch.testing.assert_close(restore(alt[role]),y[role],atol=2e-6,rtol=2e-5)
    state=None;parts=[]
    for chunk in x.split(3*128,-1):
        d,state=model.changes(chunk,state,window)
        parts.append(d)
    for role in model.ARMS:torch.testing.assert_close(torch.cat([v[role] for v in parts],-1),y[role],atol=2e-6,rtol=2e-5)
    assert all(torch.equal(q,t) for q,t in zip(st,state))
    with pytest.raises(RuntimeError,match="CUDA"):select([],"spatial","cpu")


def test_wiener_runtime_aligns_the_partial_hop_and_resets():
    class Base:
        def run(self,names,x):
            old=x["old"]
            d,b,v=.13*old,.18*old,.08*old
            return np.stack((d,b,v,old-((d+b)+v)),1),x["new"],x["input"]
    shape=(1,2,128);info=dict(arm="second_pass",graph_alignment_samples=256,sample_rate=44100,hop_samples=128,
                             interface=dict(input_names=["input","valid","old","new"],input_shapes=[shape,[1],shape,shape]))
    wave=audio(128*22+17)[:,0]
    wave[...,400:800]=0
    d,b,v=.13*wave,.18*wave,.08*wave
    data=torch.stack((wave,d,b,v,wave-((d+b)+v)),1)
    base=data[:,1:4]
    for arm in model.ARMS:
        dir_,_=model.changes(F.pad(data,(0,111)),None,model.analysis_window("cpu"),(arm,))
        corrected=model.project(wave,base,dir_[arm][...,:wave.shape[-1]],.5)
        assert torch.equal(model.project(wave,base,dir_[arm][...,:wave.shape[-1]],0.),base)
        model.certify(wave,base,corrected)
        expected=model.complete(wave,corrected)
        host=model.StereoWienerSession(Base(),info,arm,.5)
        def run():
            blocks=[]
            for piece in wave.split(128,-1):
                n=piece.shape[-1];blocks.append(host.step(F.pad(piece,(0,128-n)).numpy(),n))
            blocks.extend(host.step(np.zeros(shape,np.float32),0) for _ in range(2))
            assert not np.any(blocks[:2]) and not np.any(blocks[-1][...,17:])
            return np.concatenate(blocks[2:],axis=-1)[...,:wave.shape[-1]]
        out=run()
        np.testing.assert_allclose(expected.numpy(),out,rtol=2e-5,atol=3e-6)
        host.reset();np.testing.assert_array_equal(run(),out)
        np.testing.assert_array_equal(out[:,3],wave.numpy()-((out[:,0]+out[:,1])+out[:,2]))
