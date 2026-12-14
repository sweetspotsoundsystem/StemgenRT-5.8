"""Export initialized graphs and compare streaming output and every state."""
import json
import numpy as np
import pytest
import torch

from stemgenrt import rhythm_contrast as link, rhythm_contrast_export as export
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
        prior = link.parent.AdaptiveRemix("joint").eval().requires_grad_(False)
        head = link.Transfer(arm)
        for layer in (*prior.filters,*head.write):
            layer.weight.normal_(std=.08)
        model = link.StreamingContrast(peers,link.RhythmContrast(prior,head))
        graph = tmp_path/"experimental.onnx"
        rng = torch.get_rng_state()
        stats = export.export_fp32(model,graph)
        assert torch.equal(rng,torch.get_rng_state())
        assert stats["architecture"]["arm"]==arm and not stats["native_host_qualified"]
        assert len(stats["interface"]["state_names"])==16
        assert stats["interface"]["state_names"][-1]=="contrast_tail"
        assert stats["interface"]["input_shapes"][-1]==[1,2,128]
        assert stats["architecture"]["parent_arm"]=="joint"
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
        for i in range(15):
            x = torch.randn(1,2,128)*.02 if i not in (1,8,14) else torch.zeros(1,2,128)
            if i==4:
                x[0,0,::7] = .5
            if i==9:
                state = model.initial_state(1)
                current = [v.numpy() for v in state]
            y,state = model(x,*state)
            if i==7:
                assert state[-1].abs().max()>0.
            inputs = dict(zip(names,(x.numpy(),*current),strict=True))
            z,*current = session.run(None,inputs)
            if i in (0,3,7):
                again = session.run(None,{k:v.copy() for k,v in inputs.items()})
                for r,s in zip((z,*current),again,strict=True):
                    assert np.array_equal(r,s)
            np.testing.assert_allclose(y.numpy(),z,atol=2.e-5,rtol=2.e-4)
            for expected,actual in zip(state,current,strict=True):
                np.testing.assert_allclose(expected.numpy(),actual,atol=3.e-5,rtol=3.e-4)
