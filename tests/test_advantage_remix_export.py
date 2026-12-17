"""Run each file graph in memory. Verify dry alignment, supplied estimates and every state."""
import json

import numpy as np
import pytest
import torch

from stemgenrt import advantage_remix as model, advantage_remix_export as export


@pytest.mark.parametrize("count",[0,True,1.5,3,7,12,None,"2"])
def test_refuse_unsupported_group(count):
    with pytest.raises(ValueError):
        export.interface(count)


@pytest.mark.parametrize("arm",model.ARMS)
@pytest.mark.parametrize("count",export.SIZES)
def test_export_and_repeat(arm,count,tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    with torch.random.fork_rng(devices=[]),torch.no_grad():
        torch.manual_seed(7328)
        net = model.AdvantageRemix(arm).eval().requires_grad_(False)
        net.layers[-1].weight.normal_(std=.025)
        net.readout[2].weight.normal_(std=.1)
        dest = tmp_path/"file.onnx"
        rng = torch.get_rng_state()
        stats = export.export_fp32(net,count,dest)
        assert torch.equal(rng,torch.get_rng_state())
        assert stats["architecture"]["arm"]==arm and not stats["native_host_qualified"]
        assert stats["architecture"]["silence_bound"]==(arm=="local")
        assert stats["architecture"]["max_displacement"]=={"local":0.,"blend":.2,"joint":.4}[arm]
        assert stats["architecture"]["solo_bound"]==(arm=="local") and stats["architecture"]["bound_block"]==model.STEP
        assert stats["source_sha256"]==export.RELEASE
        assert stats["required_samples"]=={1:3712,2:4224,4:6272,8:8320}[count]
        assert stats["first_nonempty_samples"]==(3712 if count==1 else 4224)
        assert stats["first_valid_output_count"]==min(512*count,1024)
        assert stats["alignment_samples"]==stats["flush_samples"]==3072
        with pytest.raises(ValueError):
            export.export_fp32(net,count,dest)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(dest),options,providers=["CPUExecutionProvider"])
        saved = json.loads(session.get_modelmeta().custom_metadata_map["stemgenrt.experimental"])
        assert saved=={k:v for k,v in stats.items() if k not in ("onnx_sha256","bytes")}
        names = [v.name for v in session.get_inputs()]
        assert names==["aligned_dry","original_stems",*model.STATES]
        state = net.initial(1)
        current = [x.numpy() for x in state]
        for i in range(18):
            sources = torch.randn(1,4,2,count*512)*.03 if i<12 else torch.zeros(1,4,2,count*512)
            dry = sources.sum(1)
            y,state = net(dry,sources,*state)
            inputs = dict(zip(names,(dry.numpy(),sources.numpy(),*current),strict=True))
            z,*current = session.run(None,inputs)
            if i in (0,5,10,17):
                second = session.run(None,{k:v.copy() for k,v in inputs.items()})
                for r,s in zip((z,*current),second,strict=True):
                    assert np.array_equal(r,s)
            np.testing.assert_allclose(y.numpy(),z,atol=2.e-5,rtol=2.e-4)
            for expected,actual in zip(state,current,strict=True):
                np.testing.assert_allclose(expected.numpy(),actual,atol=3.e-5,rtol=3.e-4)


def test_loader_requires_matching_parent_hash():
    with pytest.raises(ValueError):
        export.load_fitted(dict(schema=model.SCHEMA,parent_hashes={}),None,"h","joint")


def test_early_rejection_of_a_different_model():
    pytest.importorskip("onnx")
    with pytest.raises(ValueError):
        export.export_bytes(torch.nn.Identity(),1)
