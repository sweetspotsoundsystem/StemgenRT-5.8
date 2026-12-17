"""Optimizer configuration and targets checked without instantiating a CPU optimizer."""
import pytest
import torch

from stemgenrt import lowband_remix as model, lowband_remix_data as data
from stemgenrt import lowband_remix_training as train, lowband_remix_evaluation as evaluation
from stemgenrt import lowband_remix_metrics as m
from stemgenrt import mask_competition_training as earlier
from stemgenrt import specialist_exchange_training as original


def test_training_schedule_and_recipe():
    assert train.TOTAL==2240 and train.TEST_STEPS==(2,1121)
    assert train.CONFIG["optimizer_updates"]==6720 and train.CONFIG["repeated_updates"]==6
    assert m.RULE["secondary"]==m.RULE["history_control"]==model.ARMS[2]=="shallow"
    assert m.RULE["methods"]==["release",*model.ARMS] and m.RULE["primary"]==model.ARMS[1]
    assert train.TRAINING["geometry"]==[model.specification(k) for k in model.ARMS]
    assert train.TRAINING["controls"]==dict(fade=280,cut=280,solo=280,absent=280)
    assert train.TRAINING["cache_preceding_samples"]==2560
    assert train.RECIPE.targets is train.targets
    assert original.DEFAULT.targets is earlier.RECIPE.targets is original.loss.targets
    assert train.RECIPE.predict is data.predict
    assert data.prepare.keywords["capture_fn"] is data.capture
    assert train.fit.keywords==dict(recipe=train.RECIPE,prepare=data.prepare)
    assert len(train.TRAINING["geometry"])==3 and tuple(train.CONFIG["arms"])==model.ARMS
    values = [train.learning_rate(i+1) for i in range(train.TOTAL)]
    assert values[-1]==pytest.approx(train.END)
    assert max(values)==pytest.approx(train.PEAK)
    assert values[:80]==sorted(values[:80]) and values[79:]==sorted(values[79:],reverse=True)


@pytest.mark.parametrize("step",[-2,0,2241,True,1.5,"last"])
def test_invalid_rate(step):
    with pytest.raises(ValueError):
        train.learning_rate(step)


@pytest.mark.parametrize("scale",[0.,1.e-6,.01,.1,1.])
@pytest.mark.parametrize("n",[2048,4096])
@torch.no_grad()
def test_precise_control_only_affects_the_second_input(scale,n):
    x = torch.randn(4,2,n)*scale
    y = torch.randn(4,4,2,n)*scale
    ref = y.clone()
    ref[0]+=.01
    prepared = train.targets(ref,y,x)
    a = prepared[0][0]
    b = original.loss.targets(ref,y,x)
    for i in (0,1,3):
        assert torch.equal(a[i],b[i])
    assert torch.equal(a[2][[0,2,3]],b[2][[0,2,3]])
    assert torch.all(a[2][1]<=b[2][1])
    if scale>.001:
        assert torch.all(a[2][1]<b[2][1]*.001)
    total,first,guard = original.loss.objective(ref,a)
    assert torch.isfinite(total)
    torch.testing.assert_close(total,.8*first+.2*guard)
    assert not guard
    totals = [train.objective(ref,prepared,k) for k in model.ARMS]
    for item in totals:
        torch.testing.assert_close(item,totals[0])
        assert torch.isfinite(item[0])
    with pytest.raises(ValueError):
        train.objective(ref,prepared,"later")
    with pytest.raises(ValueError):
        train.targets(ref[:2],y[:2],x[:2])


@pytest.mark.parametrize("field",list(train.CONFIG))
def test_refuse_protocol_drift(field):
    with pytest.raises(ValueError):
        train.validate(train.CONFIG|{field:None})


@pytest.mark.parametrize("fn",["new","fit","update","render","prepare","capture"])
def test_no_host_fallback(fn,tmp_path,monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","")
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    arg = dict(gpu_uuid="none",schema=model.SCHEMA,stop_files=[])
    calls = dict(new=lambda:train.new(arg),fit=lambda:train.fit(arg,"h",tmp_path,{}),
                 update=lambda:train.update(arg,{},[],{},1),
                 render=lambda:evaluation.render(arg,{}, {},None,False),
                 prepare=lambda:data.prepare(arg,{},0),capture=lambda:data.capture(arg,{},None,None))
    with pytest.raises(RuntimeError):
        calls[fn]()
    assert not list(tmp_path.iterdir())


def test_shard_digest_requires_complete_order(tmp_path):
    for i in range(4):
        clips = [dict(index=k,sha256="0"*64) for k in range(280*i,280*(i+1))]
        value = dict(clips=clips,shard=i,sha256=original.seal(clips),plan_sha256="test",device="cuda:0")
        earlier.save(tmp_path/f"features-{i}.json",value)
    before = train.signature(tmp_path,"test",1120)
    assert before!=train.signature(tmp_path,"test",1121)
    assert before==train.signature(tmp_path,"test",1090)
    with pytest.raises(ValueError):
        train.signature(tmp_path,"other",2)


def test_history_is_verified_before_comparison(tmp_path):
    parent = dict(files={"sample.json.gz":"unknown"},endpoints={})
    cfg = dict(frozen_result=dict(path=str(tmp_path/"result.json")),input_bindings={})
    record = dict(plan_sha256="x",endpoints={})
    path = tmp_path/"sample.json.gz"
    evaluation.study.persist(path,record)
    with pytest.raises(ValueError):
        evaluation.check_previous(cfg,parent,{},"sample.json")
    parent["files"][path.name]=cfg["input_bindings"][str(path)]=evaluation.sha(path)
    cfg["transfer_source"]=dict(sha256="old")
    with pytest.raises(ValueError):
        evaluation.check_previous(cfg,parent,{},"sample.json")


def measurement(name,success,vocal=True):
    truth = [1.,1.,float(vocal),1.]
    if "_" in name:
        k,action = name.split("_")
        truth = [float((source==k)==(action=="solo")) for source in m.common.ROLES]
    err = {k:[.05 if k=="joint" and success else .10]*4 for k in m.METHODS}
    result = dict(mix=4.,target=truth,error=err)
    return dict(first=result,whole=result,vocal_energy={k:q[2] for k,q in err.items()})


def synthetic(success):
    held = {k:[dict(artist=f"{k} {root} {i}",root=root)
               for root,n in m.data.ROOTS[k].items() for i in range(n)] for k in m.data.PANELS}
    pairs = m.data.assign(held)
    for case,views in ((held,m.common.base.VIEWS),(pairs,data.prior.MODES)):
        for rows in case.values():
            for row in rows:
                cut = {key:measurement(key,success,row["root"]!="instrumental") for key in views}
                row["cuts"]=[cut,cut]
    return held,pairs


@pytest.mark.parametrize("success",[True,False])
def test_filter_statistics_use_matching_local_reference(success,monkeypatch):
    monkeypatch.setattr(m.common.base,"REPEATS",20)
    groups,pairs = synthetic(success)
    result = m.report(groups,pairs)
    assert result["screen"] is result["commercial"] is success
    assert not result["secondary"] and not result["deployment_qualified"]
    assert list(result["panels"])==list(m.data.PANELS)
    for panel,summary in result["panels"].items():
        for key in ("release","shallow","local"):
            assert summary["scores"][key]["four"]["mean"]==0.
        assert summary["history"]["four"]==summary["scores"]["joint"]["four"]
        assert tuple(summary["history"]["stems"])==tuple(m.common.ROLES)
        assert summary["passes"]==dict(local=False,joint=success,shallow=False)
        assert summary["scores"]["joint"]["four"]==summary["scores"]["joint"]["relative_to_local"]
    assert result["panels"]["transfer_commercial"]["scores"]["joint"]["four"]["n"]==48
    assert result["instrumental"]["recordings"]==8


@pytest.mark.parametrize("fault",["missing","repeated","cut","muted","control","switch","counts"])
def test_reject_bad_panel(fault,monkeypatch):
    monkeypatch.setattr(m.common.base,"REPEATS",10)
    a,b = synthetic(True)
    if fault=="missing":
        a.pop("studio")
    elif fault=="repeated":
        a["commercial"][0]["artist"]=a["studio"][0]["artist"]
    elif fault=="cut":
        b["studio"][0]["cuts"].pop()
    elif fault=="muted":
        a["studio"][1]["cuts"][0]["drums_absent"]["whole"]["target"][0]=1.
    elif fault=="control":
        a["studio"][2]["cuts"][0]["bass_solo"]["whole"]["target"][3]=1.
    elif fault=="switch":
        b["studio"][1]["artists"]=b["studio"][0]["artists"]
    else:
        a["transfer_commercial"][-1]["root"]="vocal_rich"
    with pytest.raises(ValueError):
        m.report(a,b)


@pytest.mark.parametrize("gain",[0.,.5,1.,2.])
@pytest.mark.parametrize("phase",[-1.,0.,1.])
@pytest.mark.parametrize("prefix",[0,188])
def test_signed_balance_measurement(gain,phase,prefix):
    z = torch.zeros(1,4,2,512)
    estimate = z.clone()
    estimate[...,:prefix] = 1000.
    estimate[:,0,:,prefix:] = gain
    estimate[:,1,:,prefix:] = gain*phase
    row = evaluation.rhythm_energy({k:estimate for k in m.METHODS},z,prefix)
    wanted = [(512-prefix)*gain**2*(1+s*phase)**2 for s in (-1,1)]
    assert list(row)==list(m.METHODS)
    assert all(x==wanted for x in row.values())


@pytest.mark.parametrize("error",["shape","grad","dtype","start","arm","inf","short"])
def test_require_aligned_rhythm_references(error):
    z = torch.zeros(1,4,2,256)
    sample = {k:z.clone() for k in m.METHODS}
    offset = 64
    if error=="shape":sample["joint"]=z[:,1:]
    if error=="grad":sample["joint"].requires_grad_(True)
    if error=="dtype":z=z.double()
    if error=="start":offset=-1
    if error=="arm":sample.pop("shallow")
    if error=="inf":sample["local"][:,0,1,128]=float("inf")
    if error=="short":offset=256
    with pytest.raises((ValueError,ArithmeticError)):
        evaluation.rhythm_energy(sample,z,offset)


@pytest.mark.parametrize("arm",model.ARMS)
@pytest.mark.parametrize("role",range(3))
@pytest.mark.parametrize("move",[0.,1.])
def test_control_requires_every_hop(arm,role,move):
    dry = torch.ones(2,2,384)
    x = torch.full((2,4,2,384),.25)
    raw = {k:x.clone() for k in m.METHODS}
    report = evaluation.check_bounds(raw,dry)
    assert report==dict(hops=3,worst=[[1.]*6]*3)
    raw[arm][1,role,:,:128]=move
    with pytest.raises(ArithmeticError):
        evaluation.check_bounds(raw,dry)


@pytest.mark.parametrize("arm",model.ARMS)
@pytest.mark.parametrize("ratio",[1.,1.01,1.3,1.42,2.])
@pytest.mark.parametrize("position",[0,1,2])
def test_power_cap_cannot_be_borrowed_from_another_hop(arm,ratio,position):
    dry = torch.ones(1,2,384)
    y = torch.full((1,4,2,384),.5)
    raw = {k:y.clone() for k in m.METHODS}
    raw[arm][:,1,:,128*position:128*(position+1)] *= ratio
    if ratio**2>model.specification(arm)["max_power_ratio"]:
        with pytest.raises(ArithmeticError):
            evaluation.check_bounds(raw,dry)
    else:
        report = evaluation.check_bounds(raw,dry)
        assert report["worst"][model.ARMS.index(arm)][2]==pytest.approx(ratio**2)


def test_energy_audit_rejects_invalid_shapes():
    sample = torch.zeros(1,4,2,10)
    with pytest.raises(ValueError):
        evaluation.check_bounds({k:sample for k in m.METHODS},sample[:,0])

@pytest.mark.parametrize("arm",model.ARMS)
@pytest.mark.parametrize("value",[.125,.25,.35,.5,.7,-.55])
def test_audit_measures_explained_energy_directly(arm,value):
    dry = torch.ones(1,2,384)
    old = torch.full((1,4,2,384),value)
    samples = {k:old.clone() for k in m.METHODS}
    x = 0. if arm=="local" else min(1.,max(0.,(min(value*value,2.*value-value*value)-1./16.)/(3./16.)))
    maximum = 1.+x*x*(3.-2.*x)
    samples[arm][:,0,:,:128] *= maximum**.5
    result = evaluation.check_bounds(samples,dry)
    assert result["worst"][model.ARMS.index(arm)][0]==pytest.approx(maximum,abs=5.e-7)
    samples[arm][:,0,:,:128] *= 1.01
    with pytest.raises(ArithmeticError):
        evaluation.check_bounds(samples,dry)
