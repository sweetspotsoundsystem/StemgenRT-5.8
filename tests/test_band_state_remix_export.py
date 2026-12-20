"""Export initialized graphs and compare streaming output and every state."""
import json
import numpy as np
import pytest
import torch

from stemgenrt import inline_output, band_state_remix as link, band_state_remix_export as export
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
        a = link.BandStateRemix(arm)
        a.layers[-1].weight.normal_(std=.03)
        a.projection[-1].weight.normal_(std=.025)
        for layer in a.local:
            layer.weight.normal_(std=.035)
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


@pytest.mark.parametrize('arm',link.ARMS)
def test_live_export_always_assembles_the_final_sample(arm,tmp_path):
    family,api = link,export
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    with torch.random.fork_rng(devices=[]),torch.no_grad():
        torch.manual_seed(377)
        peers = {k:SpecialistSeparator(source=k).eval() for k in ("drums","bass")}
        peers["vocals"] = BandSeparator().eval()
        for m in peers.values():
            m.requires_grad_(False)
        a = family.BandStateRemix(arm)
        a.layers[-1].weight.normal_(std=.04)
        a.projection[-1].weight.normal_(std=.025)
        for layer in a.local:
            layer.weight.normal_(std=.035)
        model = family.StreamingRemix(peers,a)
        path = tmp_path/"embedded.onnx"
        with pytest.raises(ValueError):
            export.export_fp32(model.adapter,path)
        reference = tmp_path/"reference.onnx"
        previous = api._export_reference(model,reference)
        info = inline_output.export_inline(model,path)
        assert previous["model_sha256"]==info["model_sha256"]
        assert previous["interface"]==info["interface"]
        assert previous["architecture"]["reference_only"]
        assert info["architecture"]["inline_function"] is None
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
            expected,state = model(block,*state)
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
