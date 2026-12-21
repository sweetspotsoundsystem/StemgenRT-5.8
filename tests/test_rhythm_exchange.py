from collections import Counter

import numpy as np
import pytest
import torch

from stemgenrt import rhythm_exchange as model
from stemgenrt.rhythm_exchange_schedule import make_schedule
from stemgenrt.rhythm_exchange_training import students,views


def test_bidirectional_exchange_respects_all_four_balls_and_a_partial_hop():
    rng=torch.Generator().manual_seed(392)
    m,d,b=(torch.randn(5,2,271,generator=rng)*.2 for _ in range(3))
    d[0]=m[0];b[1].zero_()
    x=2*torch.randn(d.shape,generator=rng)
    l,r=model.transfer(m,d,b,x)
    v=m*.13
    model.stems.certify(m,torch.stack((d,b,v),1),torch.stack((l,r,v),1))
    torch.testing.assert_close(l+r,d+b,atol=1.2e-7,rtol=1e-6)
    assert torch.equal(l[0],d[0]) and torch.equal(r[1],b[1]) and not torch.equal(l[2:],d[2:])
    unchanged=model.transfer(m,d,b,torch.zeros_like(d))
    assert torch.equal(unchanged[0],d) and torch.equal(unchanged[1],b)
    with pytest.raises(RuntimeError,match="CUDA"):students(torch.device("cpu"))


def test_training_interventions_keep_physical_source_targets_and_schedule():
    m=torch.tensor([[.25,.36],[-.21,.42]])
    ds=m*.12;bs=m*.27
    for s,expected in (("drums_solo",(ds,ds,torch.zeros_like(bs))),("drums_absent",(m-ds,torch.zeros_like(ds),bs)),
                       ("bass_solo",(bs,torch.zeros_like(ds),bs)),("bass_absent",(m-bs,ds,torch.zeros_like(bs)))):
        mix,d,b=views(dict(mixture=m,drums=ds,bass=bs),1.5,s)
        for value,truth in zip((mix[2],d[2],b[2]),expected,strict=True):torch.testing.assert_close(value,truth)
        torch.testing.assert_close(mix[1]-mix[0],bs*.5)
    rows=[dict(track_id=str(i),root_id=str(i%2),name="artist"+str(i)+" - song"+str(i),effective_frames=128*128,
               files={"mixture":{"sha256":str(i)}}) for i in range(12)]
    held=[{"artist":"Artist 0","name":"Artist 1 - song2","mixture_fingerprint":"3"}]
    s=make_schedule(rows,held,120,32,256,256)
    assert s==make_schedule(rows,held,120,32,256,256) and Counter(v["root"] for v in s)=={"0":16,"1":16}
    assert not {v["id"] for v in s}&{"0","1","2","3"}
    for key in {v["id"] for v in s}:
        offs=sorted(v["offset"] for v in s if v["id"]==key)
        assert all(b-a>=512 for a,b in zip(offs,offs[1:]))


def test_frequency_features_and_real_output_keep_physical_time_across_host_calls():
    class Graph:
        def run(self,unused,feeds):
            old,now=feeds["a"],feeds["hop"]
            d=.23*old+.03*np.tanh(old*4);b=.16*old;v=.04*old
            return [np.stack((d,b,v,old-((d+b)+v)),1),feeds["b"].copy(),now.copy()]
    c={"arm":"second_pass","sample_rate":44100,"hop_samples":128,"graph_alignment_samples":256,
       "interface":{"input_names":["hop","valid","a","b"],"input_shapes":[[1,2,128],[1],[1,2,128],[1,2,128]]}}
    rng=np.random.default_rng(370)
    raw=rng.normal(0,.2,(1,2,128*15+77)).astype(np.float32)
    w=torch.from_numpy(raw);d=.23*w+.03*torch.tanh(4*w);b=.16*w;v=.04*w
    field,cue,_=model.spectra(torch.nn.functional.pad(d,(0,51)),torch.nn.functional.pad(b,(0,51)))
    for a in model.RECIPE.arms:
        head=model.RhythmExchange(a)
        with torch.no_grad():
            head.offset[:,0]=.47
            if a=="context":head.cues[:,1,0]=.3
        expected=model.transfer(w,d,b,head(field,cue)[...,:w.shape[-1]])
        session=model.RhythmExchangeSession(Graph(),c,head)
        def run():
            result=[]
            for x in range(0,raw.shape[-1],128):
                part=raw[...,x:x+128];n=part.shape[-1]
                result.append(session.step(np.pad(part,((0,0),(0,0),(0,128-n))),n))
            result.extend(session.step(np.zeros((1,2,128),np.float32),0) for _ in range(2))
            assert not np.any(result[:2]) and not np.any(result[-1][...,77:])
            return np.concatenate(result[2:],axis=-1)[...,:raw.shape[-1]]
        out=run()
        session.reset();np.testing.assert_array_equal(out,run())
        for i,t in enumerate((*expected,v)):
            np.testing.assert_allclose(out[:,i],t.detach().numpy(),rtol=1e-5,atol=2e-7)
        np.testing.assert_array_equal(out[:,3],raw-((out[:,0]+out[:,1])+out[:,2]))
