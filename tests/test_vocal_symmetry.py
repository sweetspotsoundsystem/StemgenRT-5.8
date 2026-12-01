import torch
import pytest

from stemgenrt import bass_mask_pilot as paired, checkpoint, vocal_symmetry as method, vocal_symmetry_training as training
from stemgenrt.banded import BandSeparator
from stemgenrt.bass_agreement import BassAgreementGate
from stemgenrt.filtered_bass import FilteredBassSeparator
from stemgenrt.specialist import SpecialistSeparator


def test_projection_is_equivariant_for_an_asymmetric_nonlinear_separator(monkeypatch):
    def asymmetric(model, audio, warm):
        l,r=audio[...,warm:].unbind(-2)
        return torch.stack((l+.2*r.square(),2*r-.3*l.square()),-2)
    monkeypatch.setattr(method,"render",asymmetric)
    torch.manual_seed(40)
    audio=torch.randn(3,2,512)
    values=method.projected_views(None,audio,128)
    assert not torch.equal(values["group"],values["filtered"])
    for invert,exchange in method.TRANSFORMS:
        mapped=method.transform(audio,invert,exchange)
        assert torch.equal(method.transform(mapped,invert,exchange),audio)
        result=method.projected_views(None,mapped,128)["group"]
        torch.testing.assert_close(method.transform(result,invert,exchange),values["group"],atol=1e-6,rtol=1e-6)
    # Polarity removes the even terms; channel exchange then averages the two native gains.
    torch.testing.assert_close(values["group"],1.5*audio[...,128:])


def test_real_paired_vocal_update_exports_only_trained_heads(tmp_path):
    torch.manual_seed(71)
    parent=BandSeparator(sources=("vocals",),band_width=16,global_width=16,layers=1).eval().requires_grad_(False)
    drums=SpecialistSeparator(source="drums",band_width=16,global_width=16,layers=1,waveform_basis=16).eval().requires_grad_(False)
    bass=SpecialistSeparator(source="bass",band_width=16,global_width=16,layers=1).eval().requires_grad_(False)
    filtered=FilteredBassSeparator(bass,BassAgreementGate([.02,.04,.06,.01,.03])).eval()
    peers={k:checkpoint.state_sha256(m.state_dict()) for k,m in (("vocals",parent),("drums",drums),("bass",filtered))}
    parent.provenance["training_updates"]=40000
    students,opts=paired.new_students(parent,**method.OPTIONS)
    wave={k:.03*torch.randn(2,4096) for k in ("vocals","drums","bass","other")}
    wave["mixture"]=sum(wave.values())
    item=training.update(students,opts,parent,drums,filtered,wave,512,"cpu")
    assert all(item[k]["gradient_norm"]>0 for k in method.RECIPE.arms)
    assert len(item["teacher_audio_sha256"])==64
    path=tmp_path/"pair.pt"
    paired.save_step(path,students,opts,peers,peers["vocals"],"1"*64,"four_views",1,[item],**method.OPTIONS)
    for arm,student in students.items():
        trained=method.deploy(parent,peers,path,checkpoint.file_sha256(path),arm)
        assert trained.provenance["training_updates"]==40001
        assert checkpoint.state_sha256(trained.state_dict())==checkpoint.state_sha256(student.state_dict())
        assert all(torch.equal(v,parent.state_dict()[k]) for k,v in trained.state_dict().items() if k not in method.head_parameters(parent))
    with pytest.raises(ValueError,match="original"):
        method.deploy(parent,peers|{"drums":"b"*64},path,checkpoint.file_sha256(path),"distilled")
    assert peers["vocals"]==checkpoint.state_sha256(parent.state_dict())
