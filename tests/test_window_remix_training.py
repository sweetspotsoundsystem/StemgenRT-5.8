"""Optimizer configuration and targets checked without instantiating a CPU optimizer."""
import pytest
import torch

from stemgenrt import window_remix as model, window_remix_data as data
from stemgenrt import window_remix_training as train, window_remix_evaluation as evaluation
from stemgenrt import window_remix_metrics as m
from stemgenrt import mask_competition_training as earlier
from stemgenrt import specialist_exchange_training as original


def test_training_schedule_and_recipe():
    assert train.TOTAL==4480 and train.TEST_STEPS==(2,1121)
    assert train.CONFIG["optimizer_updates"]==13440 and train.CONFIG["repeated_updates"]==6
    assert m.RULE["secondary"]==m.RULE["phase_control"]==model.ARMS[2]=="levels"
    assert m.RULE["methods"]==["release",*model.ARMS] and m.RULE["primary"]==model.ARMS[1]
    assert train.TRAINING["geometry"]==[model.specification(k) for k in model.ARMS]
    assert train.TRAINING["controls"]==dict(fade=560,cut=560,solo=560,absent=560)
    assert train.TRAINING["cache_preceding_samples"]==4608
    assert train.TRAINING["cache_following_samples"]==3072
    assert train.RECIPE.targets is train.targets
    assert original.DEFAULT.targets is earlier.RECIPE.targets is original.loss.targets
    assert train.RECIPE.predict is data.predict
    assert train.RECIPE.objective is train.objective
    assert train.RECIPE.replays==train.TEST_STEPS
    assert len(train.TRAINING["geometry"])==3 and tuple(train.CONFIG["arms"])==model.ARMS
    values = [train.learning_rate(i+1) for i in range(train.TOTAL)]
    assert values[-1]==pytest.approx(train.END)
    assert max(values)==pytest.approx(train.PEAK)
    assert values[:160]==sorted(values[:160]) and values[159:]==sorted(values[159:],reverse=True)


@pytest.mark.parametrize("step",[-2,0,4481,True,1.5,"last"])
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
    a,_ = train.targets(ref,y,x)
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
    for i in range(8):
        clips = [dict(index=k,sha256="0"*64) for k in range(280*i,280*(i+1))]
        value = dict(clips=clips,shard=i,sha256=original.seal(clips),plan_sha256="test",device="cuda:0")
        earlier.save(tmp_path/f"features-{i}.json",value)
    assert train.signature(tmp_path,"test",4480)!=train.signature(tmp_path,"test",3920)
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
        for key in ("release","levels","local"):
            assert summary["scores"][key]["four"]["mean"]==0.
        assert summary["phase"]["four"]==summary["scores"]["joint"]["four"]
        assert tuple(summary["phase"]["stems"])==tuple(m.common.ROLES)
        assert summary["passes"]==dict(local=False,joint=success,levels=False)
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
    if error=="arm":sample.pop("levels")
    if error=="inf":sample["local"][:,0,1,128]=float("inf")
    if error=="short":offset=256
    with pytest.raises((ValueError,ArithmeticError)):
        evaluation.rhythm_energy(sample,z,offset)


@pytest.mark.parametrize("gain",[0.,.25,1.,2.])
def test_balance_term_penalizes_opposing_errors_on_ordinary_music(gain):
    zeros = torch.zeros(4,4,2,2048)
    parent = zeros+1.
    inputs = torch.ones(4,2,2048)
    prepared = train.targets(parent,zeros,inputs)
    common = zeros.clone()
    common[:,:2] = gain
    opposing = common.clone()
    opposing[:,1].neg_()
    a,main,left = train.objective(common,prepared,"joint")
    b,other,right = train.objective(opposing,prepared,"joint")
    torch.testing.assert_close(left,right)
    torch.testing.assert_close(b-a,(other-main)*.8,atol=1.e-5,rtol=1.e-5)
    assert bool(b>a)==(gain>0.)


@pytest.mark.parametrize("count",[1,3,7,12,17,32])
@pytest.mark.parametrize("arm",model.ARMS)
@torch.no_grad()
def test_training_crop_agrees_with_whole_file(count,arm):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(718)
        start,size = 12*512,count*512
        n = start+size+data.TAIL
        x,d,b,v = torch.randn(4,2,2,n)*.05
        estimates = torch.stack((d,b,v,x-((d+b)+v)),dim=1)
        truth = torch.rand_like(estimates)
        rows = data.crop(estimates,x,truth,start,size)
        assert torch.equal(rows[-1],truth[...,start:start+size])
        assert torch.equal(rows[-2],x[...,start:start+size])
        assert torch.equal(data.predict(None,rows),estimates[...,start:start+size])
        net = model.WindowRemix(arm).eval().requires_grad_(False)
        net.layers[-1].weight.normal_(std=.04)
        actual = data.predict(None,rows,net)
        full,state = evaluation.aligned(net,x,estimates)
        evaluation.audit_playback(net,x,estimates,full,state)
        torch.testing.assert_close(actual,full[...,start:start+size],rtol=1.e-4,atol=1.e-5)
        assert float((actual-data.predict(None,rows)).abs().max())>1.e-5
        swapped = (rows[0],rows[1],-rows[2],rows[3]*.4)
        assert torch.equal(data.predict(None,swapped,net),actual)


@pytest.mark.parametrize("fault",["dry","truth","reference","step","length","pre","post","grad"])
def test_crop_rejects_unaligned_material(fault):
    x = torch.zeros(1,2,16384)
    z = torch.zeros(1,4,2,16384)
    y = torch.zeros_like(z)
    start,size = 6144,2048
    if fault=="dry":x = x.double()
    if fault=="truth":y = y[:,:3]
    if fault=="reference":z = z[...,:-1]
    if fault=="step":start+=1
    if fault=="length":size-=1
    if fault=="pre":start = data.PRE-512
    if fault=="post":size = 7680
    if fault=="grad":x.requires_grad_(True)
    with pytest.raises(ValueError):
        data.crop(z,x,y,start,size)


def inventories():
    first = dict(fit_songs=[],excluded={},forbidden_artists=["test"],schedule=[])
    later = first|dict(schedule=[])
    for root,count in zip(data.QUOTA,(32,24,14),strict=True):
        for i in range(count):
            k = f"{root} {i}"
            first["fit_songs"].append(dict(artist=k,id=k,frames=8500000,root=root))
            first["excluded"][k] = [[458752,500000]]
            first["schedule"].append(dict(id=k,offset=65536))
            later["schedule"].append(dict(id=k,offset=1000000))
    return first,later


def test_four_passes_use_new_physical_material():
    from collections import Counter
    first,later = inventories()
    rows,order = data.schedule(first,later,data.KINDS[1:])
    assert len(order)==4480 and len(rows)==2240
    assert data.schedule(first,later,data.KINDS[1:])==(rows,order)
    excluded = data.reserve(first,later)
    counts = Counter()
    roots = {r["id"]:r["root"] for r in first["fit_songs"]}
    for row in rows:
        used = excluded[row["id"]]
        a,b = row["offset"],row["offset"]+data.SPAN
        assert a%4096==0 and a>=65536 and b<=8500000-32768
        assert all(b<=j or i<=a for j,i in used)
        used.append((a,b))
        counts[row["artist"]] += 1
    assert len(counts)==70 and max(counts.values())<=42
    assert Counter(t["view"] for t in rows)==dict(cut=560,fade=560,**dict.fromkeys(data.KINDS[1:],140))
    for s in range(data.SHARDS):
        k = s*data.WIDTH
        block = rows[k:k+data.WIDTH]
        assert Counter(roots[r["id"]] for r in block)==data.QUOTA
        assert sorted(t["donor"] for t in block if t["donor"] is not None)==list(range(k,k+280,2))
        for epoch in range(data.PASSES):
            start = s*data.BATCHES+epoch*140
            batch = order[start:start+140]
            assert sorted(i for pair in batch for i in pair)==list(range(k,k+280))
            for i,j in batch:
                assert len({rows[p]["artist"] for p in (i,j,rows[j]["donor"])})==3


@pytest.mark.parametrize("problem",["forbidden","short","absent","view","roots","catalogue"])
def test_reject_impossible_schedule(problem):
    first,later = inventories()
    if problem=="forbidden":later["forbidden_artists"].append(first["fit_songs"][0]["artist"])
    if problem=="short":
        for row in first["fit_songs"]:row["frames"] = 1000
    if problem=="absent":first["excluded"].pop(first["fit_songs"][0]["id"])
    if problem=="roots":first["fit_songs"][0]["root"] = "external"
    if problem=="catalogue":later["fit_songs"] = []
    kinds = data.KINDS[1:] if problem!="view" else data.KINDS[:-1]
    with pytest.raises(ValueError):
        data.schedule(first,later,kinds)


@pytest.mark.parametrize("view",data.KINDS[1:])
def test_full_length_interventions(view):
    media = {k:torch.ones(2,data.SPAN)*(i+1) for i,k in enumerate(data.ROLES)}
    media["mixture"] = sum(media.values())
    x,z = data.example(media,view)
    assert x.shape==(2,2,157696) and torch.equal(x,z.sum(1))
    assert torch.equal(x[0],media["mixture"])
    index = data.ROLES.index(view.split("_")[0])
    assert bool(z[1,index].count_nonzero())==view.endswith("solo")


@pytest.mark.parametrize("mode",data.MODES)
def test_future_after_transition_is_only_second_deck(mode):
    a = torch.zeros(2,data.SPAN),torch.zeros(4,2,data.SPAN)
    b = tuple(torch.ones_like(t) for t in a)
    for t in data.transition(a,b,mode):
        assert not t[...,:data.WARM].count_nonzero()
        assert torch.all(t[...,data.LENGTH:]==1.)
        if mode=="cut":
            assert not t[...,data.WARM:data.WARM+data.CUT_PHASE].count_nonzero()
            assert torch.all(t[...,data.WARM+data.CUT_PHASE:]==1.)


@pytest.mark.parametrize("seed",[0,1,7,32,1101])
@pytest.mark.parametrize("n",[128,129,383,512])
def test_constant_fader_products(seed,n):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        y = torch.randn(1,4,2,n+29)
        raw = {k:torch.randn_like(y) for k in m.METHODS}
        rhythms,moves = evaluation.fader_evidence(raw,y,29)
        assert tuple(rhythms)==tuple(moves)==m.METHODS
        assert m.MOVE_ORDER==("D+V","B+V","D+B+V","D-B+V")
        for key,x in raw.items():
            errors = (x[0,:3,:,29:].double()-y[0,:3,:,29:].double()).flatten(1)
            d,b,v = errors.square().sum(1)
            diff,linked = rhythms[key]
            db = .5*(linked-diff)
            dv,bv,all_on,opposed = moves[key]
            half = .5*(dv-d-v)
            side = .5*(bv-b-v)
            matrix = torch.tensor([[d,db,half],[db,b,side],[half,side,v]],dtype=torch.float64)
            torch.testing.assert_close(matrix,errors@errors.T,rtol=1.e-9,atol=1.e-10)
            assert all_on==pytest.approx(float(matrix.sum()))
            assert opposed==pytest.approx(float((errors[0]-errors[1]+errors[2]).square().sum()))
            gains = torch.rand(20,4,dtype=torch.float64)
            contrast = gains[:,:3]-gains[:,3:]
            measured = (contrast@errors).square().sum(1)
            implied = ((contrast@matrix)*contrast).sum(1)
            torch.testing.assert_close(measured,implied,atol=1.e-10,rtol=1.e-9)
