"""Optimizer configuration and targets checked without instantiating a CPU optimizer."""
import pytest
import torch

from stemgenrt import rhythm_contrast as model, rhythm_contrast_data as data
from stemgenrt import rhythm_contrast_training as train, rhythm_contrast_evaluation as evaluation
from stemgenrt import rhythm_contrast_metrics as m
from stemgenrt import mask_competition_training as earlier
from stemgenrt import specialist_exchange_training as original


def test_training_schedule_and_recipe():
    assert train.TOTAL==2240 and train.TEST_STEPS==(2,1121)
    assert train.CONFIG["optimizer_updates"]==6720 and train.CONFIG["repeated_updates"]==6
    assert train.TRAINING["geometry"]==[model.specification(k) for k in model.ARMS]
    assert train.TRAINING["controls"]==dict(fade=280,cut=280,solo=280,absent=280)
    assert train.RECIPE.targets is train.loss.targets
    assert original.DEFAULT.targets is earlier.RECIPE.targets is original.loss.targets
    assert train.RECIPE.predict is data.predict
    assert train.RECIPE.objective is train.loss.objective and train.RECIPE.inspect is model.inspect_head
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
                 prepare=lambda:data.prepare(arg,{},0),capture=lambda:data.capture(arg,{},None,None,net=None))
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
    for case,views in ((held,m.common.base.VIEWS),(pairs,data.shards.MODES)):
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
        for key in ("release","shuffle","local"):
            assert summary["scores"][key]["four"]["mean"]==0.
        assert summary["passes"]==dict(local=False,joint=success,shuffle=False)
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


@pytest.mark.parametrize("scale",[0.,1.e-6,.01,.1,1.])
@pytest.mark.parametrize("n",[2048,4096])
def test_pair_objective(scale,n):
    x=torch.randn(4,2,n)*scale
    truth=torch.randn(4,4,2,n)*scale
    shift=x*.01
    initial=truth.clone()
    initial[:,0]+=shift
    initial[:,1]-=shift
    prepared=train.loss.targets(initial,truth,x)
    ordinary=original.loss.targets(initial,truth,x)
    assert torch.equal(prepared[2][[0,2,3]],ordinary[2][[0,2,3],:2])
    assert torch.all(prepared[2][1]<=ordinary[2][1,:2])
    extra=initial.clone()
    extra[:,2:]+=1.
    for arm in model.ARMS:
        total,natural,guard=train.loss.objective(initial,prepared,arm)
        assert torch.isfinite(total) and torch.isfinite(natural)
        torch.testing.assert_close(total,.8*natural+.2*guard)
        assert torch.equal(total,train.loss.objective(extra,prepared,arm)[0])
        assert train.loss.objective(truth,prepared,arm)[0]==0
        if scale>.0001:assert total>0
    with pytest.raises(ValueError):train.loss.targets(truth[:2],initial[:2],x[:2])
    with pytest.raises(ValueError):train.loss.objective(truth,prepared,"changed")


def test_moving_only_the_sum_is_orthogonal_to_the_transfer():
    y=torch.zeros(4,4,2,8)
    target=torch.randn_like(y)
    delta=torch.randn_like(y[:,0])
    a=train.loss.residual(y,target)
    y[:,:2]+=delta[:,None]
    torch.testing.assert_close(train.loss.residual(y,target),a)
    y[:,1]-=2.*delta
    torch.testing.assert_close(train.loss.residual(y,target),a+delta)


@pytest.mark.parametrize("view",["natural","fade","cut"])
@pytest.mark.parametrize("panel",m.data.PANELS)
def test_balance_summary(monkeypatch,view,panel):
    monkeypatch.setattr(m.common.base,"REPEATS",40)
    roots=list(m.data.ROOTS[panel])
    records=[]
    for i in range(6):
        cuts=[]
        for j in range(2):
            a=1.+i+j
            values={k:[v,v,v,2*v] for k,v in zip(("filters",*model.ARMS),(a,.95*a,.8*a,1.03*a),strict=True)}
            cuts.append({view:dict(whole=dict(mix=a),rhythm=values)})
        records.append(dict(cuts=cuts,root=roots[i%2]))
    result=m.contrast_rows(panel,records,view)
    for axis in ("contrast","drums","bass","rhythm"):
        for name,v in zip(model.ARMS,(5.,20.,-3.),strict=True):
            change=result[name][axis]
            assert change["n"]==6 and change["wins"]==(6 if v>0 else 0)
            for key in ("mean","low","high"):assert change[key]==pytest.approx(v)
    records[-1]["cuts"][-1][view]["rhythm"]["joint"][0]+=.1
    with pytest.raises(ValueError):m.contrast_rows(panel,records,view)


@pytest.mark.parametrize("fault",["empty","bindings","ema","recovery","result","model","endpoint","changed_link","schema","count"])
def test_filter_provenance(tmp_path,fault):
    fp=tmp_path/"experiment-plan.json"
    folder=tmp_path/"records"
    folder.mkdir()
    info,bindings={},{}
    recovery=folder/"recovery.pt"
    recovery.write_bytes(b"checksum fixture")
    rec=evaluation.sha(recovery)
    bindings[str(recovery)]=rec
    def add(k,path,value):
        earlier.save(path,value)
        bindings[str(path)]=evaluation.sha(path)
        info[k]=dict(path=str(path),sha256=bindings[str(path)])
    add("plan",fp,dict(parent_hashes=data.RELEASE,models={},schema="wrong" if fault=="schema" else model.parent.SCHEMA,
                        training=data.filters.TRAINING))
    digest=info["plan"]["sha256"]
    add("endpoint",folder/"endpoint.json",dict(parents=data.RELEASE,ema=dict(joint="m"),
            plan_sha256=digest,recovery_sha256=rec))
    add("result",folder/"result.json",dict(plan_sha256=digest,endpoint_sha256=info["endpoint"]["sha256"],
            physical_inputs=111 if fault=="count" else 5110,files={str(i):str(i) for i in range(319)},exact_residual=True))
    p=dict(filters=info,input_bindings=bindings,parent_hashes=data.RELEASE,models={})
    info["ema"]="m"
    if fault not in ("schema","count"):
        assert data.parent_info(p)[0]==folder
    if fault=="empty":info.pop("result")
    elif fault=="bindings":bindings.clear()
    elif fault=="ema":info["ema"]="n"
    elif fault=="recovery":recovery.write_bytes(b"altered")
    elif fault=="result":(folder/"result.json").write_bytes(b"altered")
    elif fault=="model":p["models"]={"wrong":True}
    elif fault=="endpoint":info["endpoint"]["sha256"]="0"*64
    elif fault=="changed_link":info["plan"]["path"]=str(folder/"other")
    with pytest.raises(ValueError):data.parent_info(p)
