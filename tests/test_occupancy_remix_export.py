"""Export initialized graphs and compare streaming output and every state."""
import json
import numpy as np
import pytest
import torch

from stemgenrt import occupancy_remix as link, occupancy_remix_export as export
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
        a = link.OccupancyRemix(arm)
        for layer in (*a.filters,*a.heads):
            layer.weight.normal_(std=.1)
        for i,head in enumerate(a.heads):
            head.bias[i]=2.
        model = link.StreamingRemix(peers,a)
        graph = tmp_path/"experimental.onnx"
        rng = torch.get_rng_state()
        stats = export.export_fp32(model,graph)
        assert torch.equal(rng,torch.get_rng_state())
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
        for i in range(8):
            x = torch.randn(1,2,128)*.02 if i<7 else torch.zeros(1,2,128)
            y,state = model(x,*state)
            inputs = dict(zip(names,(x.numpy(),*current),strict=True))
            z,*current = session.run(None,inputs)
            if i in (0,3,7):
                again = session.run(None,{k:v.copy() for k,v in inputs.items()})
                for r,s in zip((z,*current),again,strict=True):
                    assert np.array_equal(r,s)
            np.testing.assert_allclose(y.numpy(),z,atol=2.e-5,rtol=2.e-4)
            for expected,actual in zip(state,current,strict=True):
                np.testing.assert_allclose(expected.numpy(),actual,atol=3.e-5,rtol=3.e-4)
