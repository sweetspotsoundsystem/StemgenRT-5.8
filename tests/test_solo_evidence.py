import numpy as np
import pytest
import torch

from stemgenrt import solo_evidence as model, solo_evidence_training as training


def test_causal_context_streaming_tail_and_active_samples():
    gen=torch.Generator().manual_seed(103)
    m,b,d,v=(torch.randn(2,2,5123,generator=gen) for _ in range(4))
    w,active,_=model.evidence(m,b,d,v)
    chunks=[];mask=[];state=None
    for start,end in ((0,128),(128,3072),(3072,5123)):
        x,a,state=model.evidence(*(t[...,start:end] for t in (m,b,d,v)),state)
        chunks.append(x);mask.append(a)
    torch.testing.assert_close(w,torch.cat(chunks,1),rtol=1e-11,atol=1e-12)
    assert torch.equal(active,torch.cat(mask,1))
    for j,window in enumerate(model.WINDOWS):
        s=max(0,(w.shape[1]-window)*128)
        mixture=m[0,:,s:].double().numpy();res=(m-b)[0,:,s:].double().numpy()
        ratio=.5*np.log10((np.square(res).mean()+1e-8)/(np.square(mixture).mean()+1e-8))
        assert w[0,-1,j*5].item()==pytest.approx(np.clip(ratio,-4,1),abs=1e-10)
    silent=torch.zeros(1,2,129)
    _,on,_=model.evidence(silent,silent,silent,silent)
    assert not on.any()


def test_routing_switches_only_across_physical_hops_and_sees_quiet_peers():
    f=torch.zeros(1,3,15,dtype=torch.float64)
    f[:,:1,10:13]=-2
    weights=dict(linear=torch.zeros(15,dtype=torch.float64),bias=torch.tensor(2.,dtype=torch.float64),
        ratio_thresholds=torch.tensor([.5,1.],dtype=torch.float64),discriminant_thresholds=torch.tensor([0.,1.],dtype=torch.float64))
    all_gates,_=model.routing(f,weights)
    first,state=model.routing(f[:,:1],weights);second,_=model.routing(f[:,1:],weights,state)
    for k,g in all_gates.items():
        assert torch.equal(g,torch.cat((first[k],second[k]),1))
        assert g[:,0].item()==0 and g[:,127].item()==1
    assert all_gates["ratio"][:,255].item()==0
    assert all_gates["discriminant"][:,-1].item()==1


def test_calibration_rejects_a_cpu_device_before_an_update():
    with pytest.raises(RuntimeError,match="CUDA"):
        training.fit_router({},[],[],"cpu")
