import pytest
import torch
from stemgenrt import hop_phase_teacher as hp
from stemgenrt.specialist import SpecialistSeparator


def test_phase_excerpts_keep_impulses_on_the_original_samples(monkeypatch):
    torch.manual_seed(891)
    x=torch.randn(3,2,128*12)
    x[0].zero_();x[0,:,3*128+97]=1;x[0,:,-1]=-1
    monkeypatch.setattr(hp,"render",lambda model,data,warm:data[...,warm:])
    for phase in hp.PHASES:
        torch.testing.assert_close(hp.render_phase(None,x,256,phase),x[...,256:],rtol=0,atol=0)
    with pytest.raises(ValueError):hp.render_phase(None,x,250,32)


def test_real_specialist_four_phases_match_samplewise_indexing():
    torch.set_num_threads(1);torch.manual_seed(184)
    net=SpecialistSeparator(source="bass",band_width=16,global_width=16,layers=1,feature_n_fft=1024).eval()
    x=torch.randn(1,2,128*16)*.10
    refs=[]
    with torch.inference_mode():
        for phase in hp.PHASES:
            padded=torch.nn.functional.pad(x,(phase,(-phase)%128+128))
            entire=net.render(padded).deployed[:,0]
            start=128+phase+512
            refs.append(entire[...,start:start+x.shape[-1]-512])
        base,half,averaged=hp.phase_views(net,x,512)
    torch.testing.assert_close(base,refs[0],atol=5e-7,rtol=2e-5)
    torch.testing.assert_close(half,refs[2],atol=5e-7,rtol=2e-5)
    torch.testing.assert_close(averaged,torch.stack(refs).mean(0),atol=5e-7,rtol=2e-5)
    assert not torch.equal(base,half)
