"""Check the file graph with deterministic test audio and frozen initialized models."""
import json

import pytest
import torch

from stemgenrt import file_remix_export as file
from stemgenrt.banded import BandSeparator
from stemgenrt.specialist import SpecialistSeparator


@pytest.fixture(scope="module")
def models():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(89123)
        peers = {k: SpecialistSeparator(source=k) for k in ("drums","bass")}
        peers["vocals"] = BandSeparator()
        for peer in peers.values():
            peer.eval().requires_grad_(False)
        out = {"release":file.Original(peers)}
        for module,kind,cls in [(file.bank,"filters",file.bank.AdaptiveRemix),
                                (file.periodic,"periodic",file.periodic.PeriodicRemix),
                                (file.spill,"spill",file.spill.SpillRemix),
                                (file.allocation,"allocation",file.allocation.AllocationRemix)]:
            for arm in module.ARMS:
                adapter = cls(arm).eval().requires_grad_(False)
                if kind=="allocation":
                    adapter.other_filter.weight.normal_(std=.12)
                    for shape in adapter.shares:
                        shape.weight.normal_(std=.14)
                for layer in (*adapter.filters,*getattr(adapter,"mixers",())):
                    layer.weight.normal_(std=.12)
                out[kind+"-"+arm] = module.StreamingRemix(peers,adapter)
        return out


@pytest.mark.parametrize("bad",[0,-1,True,False,2.,3,11,64,None,"8"])
def test_reject_unlisted_or_noninteger_sizes(models,bad):
    with pytest.raises(ValueError):
        file.interface(models["release"],bad)


@pytest.mark.parametrize("n",file.SIZES)
@pytest.mark.parametrize("key",["release","filters-local","filters-joint","filters-open",
                                 "periodic-local","periodic-joint","periodic-smooth",
                                 "spill-local","spill-joint","spill-latent",
                                 "allocation-local","allocation-joint","allocation-equal"])
@torch.no_grad()
def test_chunk_state_alignment_and_originals(n,key,models):
    model = models[key]
    api = file.interface(model,n)
    assert api["input_shapes"][0]==[1,2,128*n]
    assert api["output_names"][0]=="separated_chunk"
    assert ("original_chunk" in api["output_names"])==(key!="release")
    assert api["output_names"][-len(api["state_names"]):]==["next_"+v for v in api["state_names"]]
    graph = file.Chunk(model,n).eval()
    rng = torch.Generator().manual_seed(1218)
    x = torch.randn(1,2,128*(23+n),generator=rng)*.14
    initial = model.initial_state(1)
    _,before = model(x[...,:23*128],*initial)
    part = x[...,23*128:]
    out,*rest = graph(part,*before)
    expected,end = model(part,*before)
    torch.testing.assert_close(out,expected,atol=2.e-5,rtol=2.e-4)
    if key!="release":
        original = models["release"](part,*before[:13])[0]
        torch.testing.assert_close(rest.pop(0),original,atol=2.e-5,rtol=2.e-4)
    dry = x[...,22*128:-128]
    assert torch.equal(out[:,3],dry-((out[:,0]+out[:,1])+out[:,2]))
    assert len(rest)==len(end)==len(api["state_names"])
    for a,b in zip(rest,end,strict=True):
        torch.testing.assert_close(a,b,atol=2.e-5,rtol=2.e-4)
    # A change late in the chunk must not reach earlier hops.
    alt = part.clone()
    alt[...,-128:]*=-1.
    assert torch.equal(graph(alt,*before)[0][...,:-128],out[...,:-128])


@pytest.mark.parametrize("key,n",[("release",1),("release",8),("release",32),
                                  ("filters-joint",4),("filters-local",8),("filters-open",16),
                                  ("periodic-local",2),("periodic-joint",8),("periodic-smooth",32),
                                  ("spill-local",1),("spill-joint",8),("spill-latent",16),
                                  ("allocation-local",32),("allocation-joint",8),("allocation-equal",4)])
@torch.no_grad()
def test_onnx_complete_audio_and_restarts(key,n,models):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    model = models[key]
    rng = torch.get_rng_state()
    data,meta = file.export_bytes(model,n)
    assert torch.equal(torch.get_rng_state(),rng)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    rt = ort.InferenceSession(data,sess_options=opts,providers=["CPUExecutionProvider"])
    assert json.loads(rt.get_modelmeta().custom_metadata_map["stemgenrt.experimental"])==meta
    assert meta["chunk_samples"]==128*n and meta["alignment_samples"]==128
    assert meta["flush_hops"]==1 and not meta["native_host_qualified"]
    assert meta["model_sha256"]==file.model_state_sha256(model)
    names = meta["interface"]["input_names"]
    # Deliberately use a partial last hop. Pad for a single flush, then to the chunk size.
    size = 41*128+17
    samples = torch.randn(1,2,size,generator=torch.Generator().manual_seed(845))*.04
    samples[...,21*128:24*128]=0.
    padding = 128+(-(size+128))%(128*n)
    x = torch.nn.functional.pad(samples,(0,padding))
    state = model.initial_state(1)
    values = [z.numpy() for z in state]
    audio,reference = [],[]
    for block in x.split(128*n,-1):
        inputs = dict(zip(names,(block.numpy(),*values),strict=True))
        output,*values = rt.run(None,inputs)
        originals,baseline = [],[]
        for piece in block.split(128,-1):
            y,state = model(piece,*state)
            baseline.append(y)
            if key!="release":
                originals.append(state[13])
        reference.append(torch.cat(baseline,dim=-1))
        audio.append(torch.from_numpy(output))
        if key!="release":
            torch.testing.assert_close(torch.from_numpy(values.pop(0)),torch.cat(originals,-1),
                                       atol=2.e-5,rtol=2.e-4)
        for z,q in zip(state,values,strict=True):
            torch.testing.assert_close(z,torch.from_numpy(q),atol=3.e-5,rtol=3.e-4)
        if len(audio) in (1,2):
            again = rt.run(None,{k:v.copy() for k,v in inputs.items()})
            assert (output==again[0]).all()
            for a,b in zip(values,again[-len(values):],strict=True):
                assert (a==b).all()
    actual = torch.cat(audio,dim=-1)
    torch.testing.assert_close(actual,torch.cat(reference,dim=-1),atol=2.e-5,rtol=2.e-4)
    cropped = actual[...,128:128+size]
    assert cropped.shape==(1,4,2,size)
    assert torch.equal(cropped[:,3],samples-((cropped[:,0]+cropped[:,1])+cropped[:,2]))


def test_protect_target_and_check_inputs(models,tmp_path):
    dest = tmp_path/"prior.onnx"
    dest.write_bytes(b"protected")
    with pytest.raises(ValueError):
        file.export_fp32(models["release"],8,dest)
    assert dest.read_bytes()==b"protected"
    with pytest.raises(ValueError):
        file.interface(torch.nn.Identity(),4)
    plan = tmp_path/"plan.json"
    plan.write_text("{}")
    with pytest.raises(ValueError):
        file.load_fitted(plan,"different","missing","joint")
    assert sorted(p.name for p in tmp_path.iterdir())==["plan.json","prior.onnx"]


def test_export_to_new_path_without_large_disk_fixture(models,tmp_path,monkeypatch):
    # The actual ORT round trips above exercise the full in-memory serializer.
    monkeypatch.setattr(file,"export_bytes",lambda m,n:(b"serialized bytes",{"hops":n}))
    path = tmp_path/"new"/"graph.onnx"
    result = file.export_fp32(models["filters-local"],8,path)
    assert result["hops"]==8 and path.read_bytes()==b"serialized bytes"
    assert result["onnx_sha256"]==file.sha(path) and result["bytes"]==len(path.read_bytes())
    with pytest.raises(ValueError):
        file.export_fp32(models["filters-local"],4,path)
