"""Export initialized graphs and compare streaming output and every state."""
import json
import numpy as np
import pytest
import torch

from stemgenrt import lowband_remix as link, lowband_remix_export as export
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
        a = link.LowbandRemix(arm)
        a.layers[-1].weight.normal_(std=.03)
        model = link.StreamingRemix(peers,a)
        graph = tmp_path/"experimental.onnx"
        rng = torch.get_rng_state()
        stats = export.export_fp32(model,graph)
        assert torch.equal(rng,torch.get_rng_state())
        assert stats["architecture"]["lookahead_added_samples"]==0
        assert stats["architecture"]["algorithmic_latency_samples"]==256
        assert stats["architecture"]["inline_delay_samples"]==255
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
            y,state = model(x,*state)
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
        expected = np.pad(full,((0,0),(0,0),(128,0)))[...,:full.shape[-1]]
        np.testing.assert_allclose(((wave[:,0]+wave[:,1])+wave[:,2])+wave[:,3],
                                   expected,atol=1.e-6,rtol=2.e-6)
        assert full.shape[-1]==23*128
        for i in (1,4,9,16,22):
            altered = full.copy()
            altered[...,128*i:] = .15-altered[...,128*i:]
            causal = model(torch.from_numpy(altered))[0].numpy()
            np.testing.assert_allclose(causal[...,:128*i],wave[...,:128*i],atol=2.e-5,rtol=2.e-4)
