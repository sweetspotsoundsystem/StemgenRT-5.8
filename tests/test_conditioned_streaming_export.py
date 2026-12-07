import numpy as np
import pytest
import torch

from stemgenrt import drum_conditioned_bass as cascade,partial_drum_input as partial,polarity_reused_bass as reused,vocal_cleared_bass as cleared,rejected_bass_attribution as attribution
from stemgenrt.banded import BandSeparator
from stemgenrt.conditioned_streaming_export import ConditionedStreaming,export_fp32
from stemgenrt.specialist import SpecialistSeparator


@pytest.mark.parametrize("arm",["second_pass","input","flipped_donor","ordinary_reuse","flipped_reuse","upper_voice","attribution"])
def test_conditioned_streaming_alignment_and_partial_flush(arm,tmp_path):
    ort=pytest.importorskip("onnxruntime")
    torch.manual_seed(20261211)
    peers=torch.nn.ModuleDict({"drums":SpecialistSeparator(source="drums",waveform_basis=0).eval(),
        "bass":SpecialistSeparator(source="bass",waveform_basis=0).eval(),"vocals":BandSeparator(sources=("vocals",)).eval()})
    for child in peers.values():
        with torch.no_grad():
            for head in child.backbone.mask_heads:head.weight.normal_(std=.004)
    w=torch.randn(1,2,128*30-37)*.065;gain=.5
    if arm=="input":expected=partial.render(peers,w,"cpu",gain)
    elif arm in reused.ARMS:expected=reused.render(peers,w,"cpu",gain,arm)
    elif arm=="upper_voice":expected=cleared.render(peers,w,"cpu",{arm:(arm,.5)},{arm:gain},arm)
    elif arm=="attribution":
        coeff=torch.tensor([.2,.4,-.3],dtype=torch.float64)
        expected=attribution.render(peers,w,"cpu",gain,coeff)
    else:expected=cascade.render(peers,w,"cpu",{"second_pass":torch.tensor(gain)},arm)
    path=tmp_path/(arm+".onnx");info=export_fp32(peers,"second_pass" if arm=="attribution" else arm,gain,path,{"synthetic_fixture":True},
        vocal_fraction=.5 if arm=="upper_voice" else 0.,attribution=("projected",coeff) if arm=="attribution" else None);contract=info["interface"]
    assert ("pending_gate" in contract["state_names"]) == (arm not in ("input", *reused.ROUTED))
    assert ("vocal_fir_history" in contract["state_names"]) == (arm=="upper_voice")
    opts=ort.SessionOptions();opts.intra_op_num_threads=opts.inter_op_num_threads=1
    session=ort.InferenceSession(str(path),opts,providers=["CPUExecutionProvider"])
    state0=[np.zeros(shape,np.float32) for shape in contract["input_shapes"][2:]]
    result=[];state=state0;zero=torch.zeros(1,2,128);first=None
    for wave in [*w.split(128,-1),zero[...,:0],zero[...,:0]]:
        n=wave.shape[-1];chunk=torch.nn.functional.pad(wave,(0,128-n))
        got=session.run(None,dict(zip(contract["input_names"],[chunk.numpy(),np.array([n],np.float32),*state],strict=True)))
        if first is None:first=got
        result.append(got[0]);state=got[1:]
    np.testing.assert_array_equal(result[:2],np.zeros_like(result[:2]))
    estimates=np.concatenate(result[2:],-1)[...,:w.shape[-1]]
    np.testing.assert_allclose(estimates,expected.numpy(),rtol=3e-4,atol=3e-5)
    np.testing.assert_array_equal(estimates[:,3],w.numpy()-((estimates[:,0]+estimates[:,1])+estimates[:,2]))
    reset=session.run(None,dict(zip(contract["input_names"],[w[...,:128].numpy(),np.array([128],np.float32),*state0],strict=True)))
    for got,want in zip(reset,first,strict=True):np.testing.assert_array_equal(got,want)
    assert info["graph_alignment_samples"]==256 and info["native_host_qualified"] is False
    with pytest.raises(FileExistsError):export_fp32(peers,arm,gain,path,{})
