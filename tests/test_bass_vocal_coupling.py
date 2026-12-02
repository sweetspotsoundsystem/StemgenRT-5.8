import pytest
import torch
from torch import nn

from stemgenrt import bass_mask_pilot as paired,bass_vocal_coupling as method,checkpoint
from stemgenrt.banded import BandSeparator
from stemgenrt.bass_agreement import BassAgreementGate
from stemgenrt.filtered_bass import FilteredBassSeparator
from stemgenrt.specialist import SpecialistSeparator


def parents():
    torch.manual_seed(33)
    bass=SpecialistSeparator(source="bass",band_width=16,global_width=16,layers=1,feature_n_fft=1024).eval()
    voice=BandSeparator(sources=("vocals",),band_width=16,global_width=16,layers=1).eval()
    return nn.ModuleDict({"bass":FilteredBassSeparator(bass,BassAgreementGate([0,.1,.05,0,0])),"vocals":voice}).eval().requires_grad_(False)


def test_separate_and_coupled_have_exact_marginal_gradients_at_the_parent():
    torch.manual_seed(9)
    parent=torch.randn(2,2,256,dtype=torch.float64)
    db=torch.zeros_like(parent,requires_grad=True);dv=torch.zeros_like(db,requires_grad=True)
    def evaluate(role):
        loss,cross=method.other_loss(parent,db,dv,role)
        return loss.detach(),torch.autograd.grad(loss.sum(),(db,dv)),cross.detach()
    la,ga,ca=evaluate("separate");lb,gb,cb=evaluate("coupled")
    assert torch.equal(la,lb) and torch.equal(ca,cb) and torch.equal(ga[0],gb[0]) and torch.equal(ga[1],gb[1])
    with torch.no_grad():db.normal_();dv.normal_()
    la,ga,ca=evaluate("separate");lb,gb,_=evaluate("coupled")
    mean=lambda x:x.square().mean((-2,-1))
    torch.testing.assert_close(la,mean(parent-db)+mean(parent-dv)-mean(parent))
    torch.testing.assert_close(lb-la,ca)
    torch.testing.assert_close(ga[0],2*(db-parent)/512)
    torch.testing.assert_close(gb[0]-ga[0],2*dv/512)
    with pytest.raises(ValueError,match="arm"):evaluate("unknown")


def test_labeled_vocal_remix_and_source_views_preserve_physical_references():
    torch.manual_seed(34)
    drums,bass,vocals,other,donor=torch.randn(5,2,1024)
    mix=((drums+bass)+vocals)+other
    mixed,b,v,o,gain=method.remix(mix,bass,vocals,other,donor)
    assert .5<=gain<=2 and torch.equal(b,bass) and torch.equal(o,other)
    torch.testing.assert_close(mixed,drums+bass+v+other)
    for kind in ("bass_solo","bass_absent","vocals_solo","vocals_absent"):
        x,bt,vt=method.source_views(mixed,b,v,kind)
        assert torch.equal(x[1],b+.25*(mixed-b))
        if kind.endswith("solo"):assert torch.equal(x[2],bt[2]+vt[2])
        elif kind=="bass_absent":assert not torch.count_nonzero(bt[2]) and torch.equal(vt[2],v)
        else:assert not torch.count_nonzero(vt[2]) and torch.equal(bt[2],b)


def test_both_real_decoders_receive_gradients_and_recover_their_learning_rate(tmp_path):
    base=parents();inputs=torch.randn(3,2,1024)*.1;warm=256
    students,opts=paired.new_students(base,recipe=method.RECIPE,parameters=method.head_parameters,learning_rate=method.LR)
    with torch.no_grad():pb,pv=method.emit(base,inputs,warm)
    for arm in method.RECIPE.arms:
        b,v=method.emit(students[arm],inputs,warm)
        loss,_=method.components(b,v,pb,pv,torch.zeros_like(b[:2]),inputs[...,warm:],
                             torch.zeros_like(b),torch.zeros_like(v),torch.zeros_like(b[:2]),arm)
        loss.backward();opts[arm].step()
        assert set(n for n,v in students[arm].named_parameters() if v.grad is not None)==set(method.head_parameters(students[arm]))
    states=[checkpoint.state_sha256(model.state_dict()) for model in students.values()]
    assert states[0]==states[1] and states[0]!=checkpoint.state_sha256(base.state_dict())
    plan="c"*64;step={"address":{"index":1}};path=tmp_path/"paired.pt"
    options={"recipe":method.RECIPE,"parameters":method.head_parameters}
    peers={s:checkpoint.state_sha256(m.state_dict()) for s,m in base.items()}|{"drums":"d"*64}
    paired.save_step(path,students,opts,peers,checkpoint.state_sha256(base.state_dict()),plan,"physical_other",2,[step],**options)
    payload=torch.load(path,weights_only=True,map_location="cpu")
    assert paired.validated_payload(payload,plan_sha256=plan,recipe=method.RECIPE,learning_rate=method.LR)["step"]==1
    with pytest.raises(ValueError,match="Adam"):paired.validated_payload(payload,recipe=method.RECIPE)
    with pytest.raises(ValueError,match="completed"):method.deploy(base,peers,path,checkpoint.file_sha256(path),"coupled")

def test_vocal_donor_schedule_is_artist_disjoint_and_uses_every_crop_twice():
    from stemgenrt.bass_vocal_training import make_schedule
    rows=[{"id":f"{corpus}-{j}","artist":f"{corpus}-{j}","root":corpus,"offsets":[0,128,256,384]}
          for corpus in ("a","b") for j in range(4)]
    schedule=make_schedule(rows,913)
    assert schedule==make_schedule(list(reversed(rows)),913)
    native=[(r["id"],r["offset"]) for r in schedule[::2]];swapped=schedule[1::2]
    assert len(native)==len(set(native))==32 and all(r["donor"] is None for r in schedule[::2])
    assert set(native)=={(r["id"],r["offset"]) for r in swapped}=={(r["donor"]["id"],r["donor"]["offset"]) for r in swapped}
    assert all(r["id"]!=r["donor"]["id"] and r["id"][0]==r["donor"]["id"][0] for r in swapped)
    assert set(sum(r["guard"]==g for r in schedule) for g in ("bass_solo","bass_absent","vocals_solo","vocals_absent"))=={16}


def test_training_requires_a_registered_available_gpu(monkeypatch):
    from stemgenrt.bass_vocal_training import training_device
    monkeypatch.setattr(torch.cuda,"is_available",lambda:True)
    monkeypatch.setattr(torch.cuda,"device_count",lambda:1)
    assert training_device({"fit_device":"cuda"})=="cuda"
    for plan in ({},{"fit_device":"cpu"}):
        with pytest.raises(ValueError,match="CUDA"):training_device(plan)
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    with pytest.raises(ValueError,match="CUDA"):training_device({"fit_device":"cuda"})
