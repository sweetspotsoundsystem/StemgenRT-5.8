"""Check exact trace order and transport, paired aggregation and live waveform contracts."""
from copy import deepcopy
import io
import json

import numpy as np
import pytest

from stemgenrt import paired_playback_diagnostic as runner
from stemgenrt import playback_trace_sources as src


def payload(n):
    rng=np.random.default_rng(n+1)
    return {k:rng.normal(size=src._shape(k,n)).astype("f") for k in src.PAYLOAD}


def bank(n):
    mix=np.random.default_rng(n).normal(size=(2,n)).astype("f")*.05
    values=payload(n)
    for k in src.differences.ARMS:
        if k=="inward":
            values[k]=values["released"].copy()
        else:
            values[k]*=np.float32(.02)
        a,b,c=values[k][:3]
        values[k][3]=mix-((a+b)+c)
    return mix,values


@pytest.mark.parametrize("n",[1,127,128,129,2001,32768,32769])
def test_transport(n):
    values=payload(n)
    doc=src.manifest(n,values)
    raw=io.BytesIO()
    for item in values.values():
        src.native.write_audio(raw,item)
    assert raw.tell()==doc["bytes"]==n*128==src.nbytes(n)
    raw.seek(0)
    result=src.receive(raw,doc)
    assert not raw.read() and tuple(result)==src.PAYLOAD
    for k,v in result.items():
        np.testing.assert_array_equal(v,values[k])


def test_truncated_and_corrupt_waveforms():
    values=payload(15)
    buf=b"".join(v.tobytes() for v in values.values())
    doc=src.manifest(15,values)
    with pytest.raises(EOFError):
        src.receive(io.BytesIO(buf[:-1]),doc)
    with pytest.raises(ValueError):
        src.receive(io.BytesIO(bytes([buf[0]^1])+buf[1:]),doc)
    with pytest.raises(ValueError):
        src.receive(io.BytesIO(buf),doc|{"bytes":7})
    with pytest.raises(ValueError):
        src.manifest(15,dict(reversed(list(values.items()))))
    values["raw"][1,0,0]=np.nan
    with pytest.raises(ValueError):
        src.manifest(15,values)


@pytest.mark.parametrize("n",[-1,0,True,1.,None])
def test_invalid_size(n):
    with pytest.raises(ValueError):
        src.nbytes(n)


def test_delay_buffers_belong_to_the_correct_physical_hop():
    class Constant:
        def __init__(self,level):
            self.level=level
        def run(self,audio):
            return np.full((1,1,2,128),self.level,"f")
        def reset(self):
            pass
    class Host:
        graph_alignment_samples=256
        flush_hops=2
        bass=Constant(2)
        donor=Constant(4)
        pending=None
        def reset(self):
            self.bass.reset()
            self.donor.reset()
            self.pending=None
        def step(self,block,valid):
            self.bass.run(block)
            self.donor.run(block)
            self.pending=(np.ones_like(block),np.zeros_like(block),np.ones_like(block),np.full_like(block,3.),None,valid)
            return np.zeros((1,4,2,128),"f")
    h=Host()
    saved=h.bass,h.donor
    block=np.zeros((1,2,128),"f")
    with src.Observation(h,np.ones((2,131),"f")) as tap:
        tap.reset()
        tap.step(block,128)
        tap.step(block,3)
        tap.step(block,0)
        assert tap.at==131
        for i,x in enumerate(tap.extras.values()):
            assert np.all(x==i+1)
    assert (h.bass,h.donor)==saved
    with pytest.raises(ArithmeticError):
        with src.Observation(h,np.zeros((2,128),"f")) as tap:
            tap.reset()
            tap.step(block,128)
            tap.step(block,0)
    assert (h.bass,h.donor)==saved


@pytest.mark.parametrize("n",[1,127,128,1024,1025,32771])
def test_numerical_postprocessing_at_partial_tails(n):
    dry,signals=bank(n)
    result=runner.protect(dry,signals,"cpu")
    assert result.shape==(4,2,n)
    np.testing.assert_array_equal(result[3],dry-((result[0]+result[1])+result[2]))
    for start in range(0,n,1024):
        sl=slice(start,start+1024)
        for center in (0.,dry[:,sl].astype("d")):
            for a,b in zip(result,signals["released"],strict=True):
                before=np.square(b[:,sl].astype("d")-center).sum()
                after=np.square(a[:,sl].astype("d")-center).sum()
                assert after<=before+1.e-12*max(1.,before)
    signals["first_vocals"]=np.zeros_like(dry)
    signals["residual_vocals"]=np.zeros_like(dry)
    assert not runner.voice(dry,signals,"cpu").any()


def test_archive_only_selected_blocks(tmp_path):
    dry,signals=bank(33771)
    device=deepcopy(signals)
    assert runner.selection(signals,device)["selected"]==[]
    path=tmp_path/"fixture.npz"
    assert runner.capture(path,dry,signals,device,{"selected":[]}) is None
    assert not path.exists()
    signals["original"][0,0,:12]+=.005
    signals["inward"][2,1,-10:]+=.005
    match=runner.selection(signals,device)
    assert match["selected"]==[0,33771//1024*1024]
    f=runner.capture(path,dry,signals,device,match)
    assert f["sha256"]==src.sha(path) and f["valid"]==[1024,33771%1024]
    with np.load(path,allow_pickle=False) as archive:
        assert len(archive.files)==17
        np.testing.assert_array_equal(archive["input"][0],dry[:,:1024])
        assert not archive["native_original"][-1,:,:,f["valid"][-1]:].any()
    with pytest.raises(FileExistsError):
        runner.capture(path,dry,signals,device,match)


def test_region_quota_combined_with_priority():
    _,h=bank(30000)
    g=deepcopy(h)
    for i in range(10):
        h["original"][0,0,1024*i:1024*i+1+i]+=.01
        h["inward"][1,1,1024*(i+12):1024*(i+12)+1+i]+=.01
    assert runner.selection(h,g)["selected"]==[v*1024 for v in (9,8,7,6,21,20,19,18)]


def test_replay_checks_stereo_and_channel_hashes():
    _,signals=bank(333)
    ref={k:src.native.stereo(y) for k,y in signals.items() if k in src.differences.ARMS}
    arms={k:signals[k] for k in ref}
    src.verify_native(arms,dict(native_sha256=ref))
    assert runner.channel_hashes(arms["released"])==[[src.native.digest(y) for y in x] for x in arms["released"]]
    arms["raw"][0,0,1]=.9
    with pytest.raises(ArithmeticError):
        src.verify_native(arms,dict(native_sha256=ref))


def test_fixed_counts_and_no_implicit_case_substitution():
    _,h=bank(333)
    g=deepcopy(h)
    ref=dict(comparison={k:dict(samples=8*333,outside=0,peak=0.) for k in src.differences.ARMS})
    rows=runner.observed_comparisons(h,g,ref)
    assert list(rows)==list(src.differences.ARMS)
    g["released"][0,0,1]=1
    with pytest.raises(ArithmeticError):
        runner.observed_comparisons(h,g,ref)
    summary=[]
    for i,(panel,kind) in enumerate(src.CASES):
        summary.append(dict(panel=panel,kind=kind,index=i,measurements=rows,comparable_vocal_chunks=True,
                optimizer_updates=0,exact_residual=True,device="cuda:0",regions=dict(selected=[]),
                internal={k:dict(outside=5) for k in src.INTERNAL}))
    measured=runner.summarize(summary)
    assert measured["outside_by_intermediate"]["first_bass"]==20 and measured["complete_inputs"]==4
    with pytest.raises(ValueError):
        runner.summarize(summary[::-1])
    with pytest.raises(ValueError):
        runner.summarize(summary[:-1])


def test_voice_incomplete_and_incompatible_crossover():
    dry,v=bank(19)
    with pytest.raises(ValueError):
        runner.voice(dry,v|{"first_vocals":dry[:,:10]},"cpu")
    data={"inward":{"outside":12,"peak":.1,"samples":152}}
    record=dict(protection={"actual":dict(data["inward"])},vocal_chunk_comparison={"native":{"outside":0}})
    assert runner.check_limits(v,v,data,record)
    record["vocal_chunk_comparison"]["native"]["outside"]=3
    assert not runner.check_limits(v,v,data,record)
    record["protection"]["actual"]["peak"]+=1
    with pytest.raises(ArithmeticError):
        runner.check_limits(v,v,data,record)


def miniature(tmp_path):
    def bound(name,doc):
        path=tmp_path/(name+".json")
        path.write_text(json.dumps(doc))
        return dict(path=str(path),sha256=src.sha(path))
    rules=dict(target_source={},reverse_endpoint={},native_graph={},gpu_uuid="GPU-testid",training_runtime={},
               assessments={},manifest={},peers={},models={},teacher_gain=.1,whole_song_schedule=dict(sha256="source"),seed=1)
    prior=bound("prior",rules|dict(stop_files=[],objective={"tolerance":[2.e-5,2.e-4]}))
    references=[]
    for i,(label,kind) in enumerate(src.CASES):
        a=bound(f"song{i}",dict(plan_sha256="source",device="cuda:0",views={kind:dict(frames=128,exact_residual=True)}))
        b=bound(f"host{i}",dict(panel=label,kind=kind,index=0,device="cuda:0",native_device="cpu",
            optimizer_updates=0,exact_residual=True,repeat_matched=True,plan_sha256=prior["sha256"],source_sha256="source",
            scored_sha256=a["sha256"],frames=128))
        references.append(dict(native=b,cuda=a))
    p=rules|dict(prior_catalogue=prior,schema=src.SCHEMA,objective=src.DETAIL,optimizer_updates=0,analytic_fits=0,
                 fit_device=None,score_device="cuda",stop_files=[],observations=references,transport_bytes=128*4*128)
    return p,bound


@pytest.mark.parametrize("field,value",[("transport_bytes",0),("teacher_gain",0.),("schema",""),
                                         ("fit_device","cpu"),("score_device","cpu"),("optimizer_updates",1),
                                         ("analytic_fits",1),("observations",[]),("objective",{}),("seed",1234)])
def test_registered_protocol_and_unexpected_inputs(tmp_path,field,value):
    p,save=miniature(tmp_path)
    f=save("experiment",p)
    assert len(src.validate(p,f["sha256"],f["path"]))==4
    p[field]=value
    f=save("experiment",p)
    with pytest.raises(ValueError):
        src.validate(p,f["sha256"],f["path"])


def test_historical_pair_is_frozen(tmp_path):
    p,save=miniature(tmp_path)
    f=save("experiment",p)
    src_path=tmp_path/"host0.json"
    src_path.write_text(src_path.read_text()+" ")
    with pytest.raises(ValueError):
        src.validate(p,f["sha256"],f["path"])
