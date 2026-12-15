"""Optimizer configuration and targets checked without instantiating a CPU optimizer."""
import pytest
import torch

from stemgenrt import occupancy_remix as model, occupancy_remix_data as data
from stemgenrt import occupancy_remix_training as train, occupancy_remix_evaluation as evaluation
from stemgenrt import occupancy_remix_metrics as m
from stemgenrt import mask_competition_training as earlier
from stemgenrt import specialist_exchange_training as original


def test_training_schedule_and_recipe():
    assert train.model is data.model is evaluation.model is m.model is model
    assert train.RECIPE.make is model.OccupancyRemix and train.RECIPE.predict is data.predict
    assert train.TOTAL==2240 and train.TEST_STEPS==(2,1121)
    assert train.CONFIG["optimizer_updates"]==6720 and train.CONFIG["repeated_updates"]==6
    assert m.RULE["secondary"]==m.RULE["occupancy_control"]==model.ARMS[2]=="latent"
    assert m.RULE["methods"]==["release",*model.ARMS] and m.RULE["primary"]==model.ARMS[1]
    assert train.TRAINING["geometry"]==[model.specification(k) for k in model.ARMS]
    assert train.TRAINING["controls"]==dict(fade=280,cut=280,solo=280,absent=280)
    assert train.TRAINING["cache_preceding_samples"]==128
    assert train.RECIPE.targets is train.targets
    assert train.RECIPE.objective is train.objective
    assert train.TRAINING['supervised_hops']==data.SAMPLES//128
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
    a,labels = train.targets(ref,y,x)
    assert labels.shape==(4,n//128,3,3)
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
        for key in ("release","latent","local"):
            assert summary["scores"][key]["four"]["mean"]==0.
        assert summary["occupancy"]["four"]==summary["scores"]["joint"]["four"]
        assert tuple(summary["occupancy"]["stems"])==tuple(m.common.ROLES)
        assert summary["passes"]==dict(local=False,joint=success,latent=False)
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
    if error=="arm":sample.pop("latent")
    if error=="inf":sample["local"][:,0,1,128]=float("inf")
    if error=="short":offset=256
    with pytest.raises((ValueError,ArithmeticError)):
        evaluation.rhythm_energy(sample,z,offset)


@pytest.mark.parametrize("scale",[1.e-4,.1,1.,10.])
@pytest.mark.parametrize("hops",[1,2,7])
@pytest.mark.parametrize("share",[0.,.01,.04,.08,.3,.5,.7,.92,.96,.99,1.])
def test_occupancy_labels_by_power(scale,hops,share):
    from stemgenrt import occupancy_targets as t
    assert (t.WEIGHT,t.ZONE,t.FLOOR)==(.10,.08,1.e-12)
    truth = torch.zeros(1,4,2,128*hops)
    truth[:,:3]=scale*share**.5
    dry = truth[:,0]+scale*(1.-share)**.5
    target = t.labels(truth,dry)
    assert target.shape==(1,hops,3,3) and not target.requires_grad
    close = lambda x:max(0.,1.-x/.08)**2
    expected = torch.tensor([close(share),1.-close(share)-close(1.-share),close(1.-share)])
    torch.testing.assert_close(target,expected.expand_as(target),rtol=1.e-5,atol=3.e-6)
    assert torch.equal(target,t.labels(-truth,-dry))
    assert (target>=0.).all()
    assert torch.equal(t.labels(truth*0.,dry*0.)[...,1],torch.ones_like(target[...,1]))


@pytest.mark.parametrize("fault",["length","channels","batch","grad","empty","short","dry","dtype"])
def test_reject_malformed_occupancy_references(fault):
    from stemgenrt import occupancy_targets as t
    y = torch.zeros(4,4,2,128)
    x = y[:,0].clone()
    if fault=="length":x=x[...,:48]
    if fault=="channels":y=y[:,:,:1]
    if fault=="batch":y=y[:2]
    if fault=="grad":x.requires_grad_(True)
    if fault=="empty":x,y=x[:0],y[:0]
    if fault=="short":x,y=x[...,:32],y[...,:32]
    if fault=="dry":x=x.double()
    if fault=="dtype":y=y.double()
    with pytest.raises(ValueError):
        t.labels(y,x)


@pytest.mark.parametrize("arm",model.ARMS)
@pytest.mark.parametrize("bias",[-6.,0.,3.,80.])
def test_training_only_supervision(arm,bias):
    from stemgenrt import occupancy_targets as t
    x = torch.randn(4,2,2048)*.1
    y = torch.zeros(4,4,2,2048)
    y[:,0] = x
    z = y.clone()
    z[:,1]+=.0001
    prepared = t.targets(z,y,x)
    logits = torch.zeros(4,16,3,3)
    logits[::2,...,2]=bias
    logits[1::2,...,1]=-bias
    base = original.loss.objective(z,prepared[0])
    scores = t.objective(original.SupervisedPrediction(z,logits),prepared,arm)
    err = torch.logsumexp(logits,dim=-1)-(logits*prepared[1]).sum(-1)
    if arm=="latent":
        assert all(torch.equal(a,b) for a,b in zip(scores,base,strict=True))
    else:
        torch.testing.assert_close(scores[1],base[1]+.1*err[::2].mean())
        torch.testing.assert_close(scores[2],base[2]+.1*err[1::2].mean())
    torch.testing.assert_close(scores[0],.8*scores[1]+.2*scores[2])
    assert torch.isfinite(scores[0])
    bad = original.SupervisedPrediction(z,logits[:,:-1])
    for pred,meta,name in ((bad,prepared,arm),(z,prepared,arm),(bad,prepared,"other")):
        with pytest.raises(ValueError):
            t.objective(pred,meta,name)
