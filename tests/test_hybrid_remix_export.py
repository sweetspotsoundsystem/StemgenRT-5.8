"""Export initialized graphs and compare streaming output and every state."""
import json
import numpy as np
import pytest
import torch

from stemgenrt import inline_output, hybrid_remix as link, hybrid_remix_export as export
from stemgenrt.specialist import SpecialistSeparator
from stemgenrt.banded import BandSeparator


@pytest.mark.parametrize("arm",link.ARMS)
def test_export_one_hop_and_restart(arm,tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    with torch.random.fork_rng(devices=[]),torch.no_grad():
        torch.manual_seed(708)
        peers = {k:SpecialistSeparator(source=k).eval() for k in ("drums","bass")}
        peers["vocals"] = BandSeparator().eval()
        for m in peers.values():
            m.requires_grad_(False)
        a = link.HybridRemix(arm)
        a.layers[-1].weight.normal_(std=.03)
        a.projection[-1].weight.normal_(std=.025)
        model = link.StreamingRemix(peers,a)
        graph = tmp_path/"experimental.onnx"
        rng = torch.get_rng_state()
        stats = export.export_fp32(model,graph)
        assert torch.equal(rng,torch.get_rng_state())
        assert stats["architecture"]["lookahead_added_samples"]==0
        assert stats["architecture"]["algorithmic_latency_samples"]==255
        assert stats["architecture"]["graph_alignment_samples"]==127
        assert stats["architecture"]["embedded_inline_output"]
        assert not stats["architecture"]["host_postprocessing"]
        assert stats["architecture"]["arm"]==arm and not stats["native_host_qualified"]
        assert len(stats["interface"]["state_names"])==15
        with pytest.raises(ValueError):
            export.export_fp32(model,graph)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(graph),sess_options=options,providers=["CPUExecutionProvider"])
        saved = session.get_modelmeta().custom_metadata_map["stemgenrt.experimental"]
        assert json.loads(saved)=={k:v for k,v in stats.items() if k not in ("onnx_sha256","bytes")}
        names = stats["interface"]["input_names"]
        state = model.initial_state(1)
        current = [x.numpy() for x in state]
        received = []
        emitted = []
        for i in range(23):
            x = torch.randn(1,2,128)*.02 if i<22 else torch.zeros(1,2,128)
            y,state = model.process_inline(x,*state)
            inputs = dict(zip(names,(x.numpy(),*current),strict=True))
            z,*current = session.run(None,inputs)
            received.append(x.numpy())
            emitted.append(z.copy())
            if i in (0,3,16,22):
                again = session.run(None,{k:v.copy() for k,v in inputs.items()})
                for r,s in zip((z,*current),again,strict=True):
                    assert np.array_equal(r,s)
            np.testing.assert_allclose(y.numpy(),z,atol=2.e-5,rtol=2.e-4)
            for expected,actual in zip(state,current,strict=True):
                np.testing.assert_allclose(expected.numpy(),actual,atol=3.e-5,rtol=3.e-4)

        full = np.concatenate(received,axis=-1)
        wave = np.concatenate(emitted,axis=-1)
        expected = np.pad(full,((0,0),(0,0),(127,0)))[...,:full.shape[-1]]
        np.testing.assert_allclose(((wave[:,0]+wave[:,1])+wave[:,2])+wave[:,3],
                                   expected,atol=1.e-6,rtol=2.e-6)
        assert full.shape[-1]==23*128
        for i in (1,4,9,16,22):
            altered = full.copy()
            altered[...,128*i:] = .15-altered[...,128*i:]
            state = model.initial_state(1)
            steps = []
            for piece in torch.from_numpy(altered).split(128,dim=-1):
                out,state = model.process_inline(piece,*state)
                steps.append(out)
            causal = torch.cat(steps,dim=-1).numpy()
            np.testing.assert_allclose(causal[...,:128*i],wave[...,:128*i],atol=2.e-5,rtol=2.e-4)



def test_reject_unsupported_family(tmp_path):
    with pytest.raises(ValueError):
        inline_output.export_inline(object(),tmp_path/"bad.onnx")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("family,api",inline_output.FAMILIES[2:])
def test_conditioned_live_families_use_same_output_rule(family,api,tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    with torch.random.fork_rng(devices=[]),torch.no_grad():
        torch.manual_seed(377)
        peers = {k:SpecialistSeparator(source=k).eval() for k in ("drums","bass")}
        peers["vocals"] = BandSeparator().eval()
        for m in peers.values():
            m.requires_grad_(False)
        cls = family.HybridRemix if family is link else family.WorkerRemix
        a = cls("joint")
        a.layers[-1].weight.normal_(std=.04)
        a.projection[-1].weight.normal_(std=.025)
        model = family.StreamingRemix(peers,a)
        path = tmp_path/"embedded.onnx"
        if family is not link:
            with pytest.raises(ValueError):
                export.export_fp32(model,path)
        reference = tmp_path/"reference.onnx"
        previous = api._export_reference(model,reference)
        info = inline_output.export_inline(model,path)
        assert previous["model_sha256"]==info["model_sha256"]
        assert previous["interface"]==info["interface"]
        meta = info["architecture"]
        assert meta["algorithmic_latency_samples"]==255 and meta["graph_alignment_samples"]==127
        session = ort.SessionOptions()
        session.intra_op_num_threads = session.inter_op_num_threads = 1
        runner = ort.InferenceSession(str(path),sess_options=session,providers=["CPUExecutionProvider"])
        original = ort.InferenceSession(str(reference),sess_options=session,providers=["CPUExecutionProvider"])
        state = model.initial_state(1)
        actual = [t.numpy() for t in state]
        for _ in range(9):
            block = torch.randn(1,2,128)*.05
            raw,state = model(block,*state)
            expected = api.emit_inline(raw,block,state)
            values = (block.numpy(),*actual)
            names = info["interface"]["input_names"]
            audio,*actual = runner.run(None,dict(zip(names,values,strict=True)))
            np.testing.assert_allclose(audio,expected.numpy(),atol=2.e-5,rtol=2.e-4)
            # The accumulated band features depend on the backend's FFT
            # rounding. Compare the two ONNX state paths bit for bit.
            aligned,*prior = original.run(None,dict(zip(names,values,strict=True)))
            inline = api.emit_inline(torch.from_numpy(aligned),block,
                                     tuple(torch.from_numpy(t) for t in prior)).numpy()
            for a,b in zip((inline,*prior),(audio,*actual),strict=True):
                np.testing.assert_array_equal(a.view(np.uint32),b.view(np.uint32))
            for y,z in zip(state[:-1],actual[:-1],strict=True):
                np.testing.assert_allclose(z,y.numpy(),atol=3.e-5,rtol=3.e-4)


@pytest.fixture(scope="module")
def atom_peers():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(194)
        group = {k:SpecialistSeparator(source=k).eval() for k in ("drums","bass")}
        group["vocals"] = BandSeparator().eval()
        return {k:v.requires_grad_(False) for k,v in group.items()}


def waveform(arm,peers):
    from stemgenrt import atom_remix as atom
    with torch.random.fork_rng(devices=[]),torch.no_grad():
        torch.manual_seed(209)
        adapter = atom.AtomRemix(arm)
        for k in (*adapter.filters,*adapter.static,adapter.adjust):
            k.weight.normal_(std=.004)
            k.bias.normal_(std=.01)
        return atom.StreamingRemix(peers,adapter).eval()


@pytest.mark.parametrize("arm",["local","joint","cosine"])
@torch.no_grad()
def test_live_waveform_first_filtered_sample(arm,atom_peers):
    from stemgenrt import atom_inline
    model = waveform(arm,atom_peers)
    state = model.initial_state(2)
    inputs = torch.randn(17,2,2,128,generator=torch.Generator().manual_seed(641))*.03
    inputs[5:7].zero_()
    inputs[-1].zero_()
    raw,inline = [],[]
    for x in inputs:
        y,state = model(x,*state)
        shift = atom_inline.emit_inline(y,x,state)
        torch.testing.assert_close(shift[...,:127],y[...,1:],atol=0,rtol=0)
        raw.append(y)
        inline.append(shift)
    a,b = [torch.cat(blocks,-1) for blocks in (raw,inline)]
    torch.testing.assert_close(a[...,1:],b[...,:-1],rtol=1.e-6,atol=1.e-7)
    mix = ((b[:,0]+b[:,1])+b[:,2])+b[:,3]
    torch.testing.assert_close(mix[...,127:-1],torch.cat(list(inputs[:-1]),-1),rtol=1.e-6,atol=1.e-7)
    # The old coefficients matter even when the new transform starts at zero.
    x = inputs[1]
    y,state = model(x,*model.initial_state(2))
    noisy = (*state[:-1],state[-1]+.01)
    assert not torch.equal(atom_inline.emit_inline(y,x,noisy),atom_inline.emit_inline(y,x,state))


@pytest.mark.parametrize("fault",["block","audio","history","coefficients","tail","count","edge","window"])
def test_waveform_output_requires_known_boundary(fault,atom_peers,tmp_path):
    from stemgenrt import atom_inline
    model = waveform("joint",atom_peers)
    states = list(model.initial_state(1))
    y,x = torch.zeros(1,4,2,128),torch.zeros(1,2,128)
    if fault in ("window","edge"):
        getattr(model.adapter,fault)[0] = .5
        with pytest.raises(ValueError):
            inline_output.export_inline(model,tmp_path/"broken.onnx")
        assert not list(tmp_path.iterdir())
        return
    if fault=="count":
        states.pop()
    elif fault=="audio":
        x = x[...,:127]
    elif fault=="block":
        y = y[...,:127]
    else:
        index = {"history":13,"coefficients":14,"tail":8}[fault]
        states[index] = states[index][...,:1]
    with pytest.raises(ValueError):
        atom_inline.emit_inline(y,x,states)


@torch.no_grad()
def test_waveform_graph_carries_all_fifteen_states(tmp_path,atom_peers):
    from stemgenrt import atom_remix_export as atom_export
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    model = waveform("joint",atom_peers)
    raw,live = tmp_path/"raw.onnx",tmp_path/"inline.onnx"
    prior = atom_export.export_fp32(model,raw)
    current = inline_output.export_inline(model,live)
    assert prior["model_sha256"]==current["model_sha256"] and prior["interface"]==current["interface"]
    spec = current["architecture"]
    assert spec["graph_alignment_samples"]==spec["graph_alignment"]==127
    assert spec["embedded_inline_output"] and spec["algorithmic_latency_samples"]==255
    assert spec["sample_rate"]==44100 and spec["hop_samples"]==128 and spec["flush_hops"]==1
    assert not spec["host_postprocessing"] and not spec["extra_queue_samples"]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    a,b = [ort.InferenceSession(str(p),sess_options=opts,providers=["CPUExecutionProvider"]) for p in (raw,live)]
    names = current["interface"]["input_names"]
    state = [v.numpy() for v in model.initial_state(1)]
    previous = None
    for x in np.random.default_rng(818).normal(0.,.1,(16,1,2,128)).astype("f"):
        args = dict(zip(names,(x,*state),strict=True))
        output,*original = a.run(None,args)
        inline,*state = b.run(None,args)
        np.testing.assert_array_equal(output[...,1:],inline[...,:-1])
        if previous is not None:
            np.testing.assert_allclose(previous,output[...,0],rtol=1.e-6,atol=1.e-7)
        assert len(state)==len(original)==15
        for u,v in zip(original,state,strict=True):
            np.testing.assert_array_equal(u.view("u4"),v.view("u4"))
        previous = inline[...,-1]
