"""Optimizer configuration and targets checked without instantiating a CPU optimizer."""
import pytest
import torch

from stemgenrt import advantage_remix as model, advantage_remix_data as data
from stemgenrt import advantage_remix_training as train, advantage_remix_evaluation as evaluation
from stemgenrt import advantage_remix_metrics as m
from stemgenrt import mask_competition_training as earlier
from stemgenrt import specialist_exchange_training as original


def test_training_schedule_and_recipe():
    assert data.PRE==model.STEP*9
    data.geometry()
    assert train.TOTAL==4480 and train.TEST_STEPS==(2,1121)
    assert train.CONFIG["optimizer_updates"]==13440 and train.CONFIG["repeated_updates"]==6
    assert m.RULE["secondary"]==m.RULE["decision_control"]==model.ARMS[2]=="blend"
    assert m.RULE["methods"]==["release",*model.ARMS] and m.RULE["primary"]==model.ARMS[1]
    assert train.TRAINING["geometry"]==[model.specification(k) for k in model.ARMS]
    assert train.TRAINING["controls"]==dict(fade=560,cut=560,solo=560,absent=560)
    assert train.TRAINING["cache_preceding_samples"]==4608
    assert train.TRAINING["cache_following_samples"]==3072
    assert train.RECIPE.targets is train.targets
    assert original.DEFAULT.targets is earlier.RECIPE.targets is original.loss.targets
    assert train.RECIPE.predict is data.predict_decisions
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
        evaluation.previous.check_previous(cfg,parent,{},"sample.json")
    parent["files"][path.name]=cfg["input_bindings"][str(path)]=evaluation.sha(path)
    cfg["transfer_source"]=dict(sha256="old")
    with pytest.raises(ValueError):
        evaluation.previous.check_previous(cfg,parent,{},"sample.json")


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
        for key in ("release","blend","local"):
            assert summary["scores"][key]["four"]["mean"]==0.
        assert summary["decision"]["four"]==summary["scores"]["joint"]["four"]
        assert tuple(summary["decision"]["stems"])==tuple(m.common.ROLES)
        assert summary["passes"]==dict(local=False,joint=success,blend=False)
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
    if error=="arm":sample.pop("blend")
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
    msg = torch.zeros(4,3,4,2050)
    a,main,left = train.objective(original.SupervisedPrediction(common,msg),prepared,"joint")
    b,other,right = train.objective(original.SupervisedPrediction(opposing,msg),prepared,"joint")
    torch.testing.assert_close(left,right)
    torch.testing.assert_close(b-a,(other-main)*.8,atol=1.e-5,rtol=1.e-5)
    assert bool(b>a)==(gain>0.)


@pytest.mark.parametrize("count",[1,3,7,12,17,32])
@pytest.mark.parametrize("arm",model.ARMS)
@torch.no_grad()
def test_training_crop_agrees_with_whole_file(count,arm):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(718)
        start,size = 23*512,count*512
        n = start+size+data.TAIL
        x,d,b,v = torch.randn(4,2,2,n)*.05
        estimates = torch.stack((d,b,v,x-((d+b)+v)),dim=1)
        truth = torch.rand_like(estimates)
        rows = data.crop(estimates,x,truth,start,size)
        assert torch.equal(rows[-1],truth[...,start:start+size])
        assert torch.equal(rows[-2],x[...,start:start+size])
        assert torch.equal(data.predict(None,rows),estimates[...,start:start+size])
        net = model.AdvantageRemix(arm).eval().requires_grad_(False)
        net.layers[-1].weight.normal_(std=.04)
        actual = data.predict(None,rows,net)
        supervised = data.predict_decisions(None,rows,net)
        assert torch.equal(supervised.waveform,actual) and supervised.messages.shape==(2,3,count,2050)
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


@pytest.mark.parametrize("prefix",[0,512,88064])
def test_distance_check_ignores_unscored_history(prefix):
    x = torch.ones(1,2,prefix+65536)
    raw = {k:torch.zeros(1,4,2,x.size(-1)) for k in m.METHODS}
    raw["joint"][...,:prefix] = 7.
    raw["joint"][:,3] = 19.
    raw["blend"][:,0] = 0.
    stats = evaluation.distance_check(raw,x,prefix)
    assert stats=={"joint":[1.,1.],"local":[1.,1.],"blend":[1.,1.]}


@pytest.mark.parametrize("arm",model.ARMS)
@pytest.mark.parametrize("source",range(3))
@pytest.mark.parametrize("index",[0,50,127])
def test_distance_check_finds_single_damaged_sample(arm,source,index):
    dry = torch.ones(1,2,65536)
    values = {k:torch.ones(1,4,2,65536) for k in m.METHODS}
    values[arm][:,source,1,index*512+17] = .99999
    with pytest.raises(ArithmeticError):
        evaluation.distance_check(values,dry,0)
    for y in values.values():
        y.zero_()
    values[arm][:,source,0,index*512+1] = .99
    with pytest.raises(ArithmeticError):
        evaluation.distance_check(values,dry,0)


@pytest.mark.parametrize("side",["negative","partial","input","outputs","dtype","length","nan"])
def test_bad_distance_check(side):
    x = torch.ones(1,2,65536)
    raw = {k:torch.zeros(1,4,2,x.size(-1)) for k in m.METHODS}
    start = 0
    if side=="negative":start = -512
    if side=="partial":start = 1
    if side=="input":x = x[:,:,1:]
    if side=="outputs":raw.pop("blend")
    if side=="dtype":raw["joint"] = raw["joint"].double()
    if side=="length":raw["release"] = raw["release"][:,:,:,:512]
    if side=="nan":raw["blend"][0,0,1,0] = float("nan")
    with pytest.raises((ArithmeticError,ValueError)):
        evaluation.distance_check(raw,x,start)



@pytest.mark.parametrize("source",range(3))
@pytest.mark.parametrize("ratio",[.0625,.125,.25,.375,.5,.75])
@pytest.mark.parametrize("anchor",[0,1])
def test_verify_variable_distances(source,ratio,anchor):
    dry = torch.ones(1,2,65536)
    raw = {k:torch.zeros(1,4,2,65536) for k in m.METHODS}
    for v in raw.values():
        v[:,source,:,:32768] = ratio if anchor==1 else 1.-ratio
    t = min(1.,max(0.,(64.*min(ratio**2,(1.-ratio)**2)-1.)/7.))
    level = 3.*t**2-2.*t**3
    for arm,limit in (("joint",.4),("blend",.2)):
        value = ratio*(1.+limit*level)
        raw[arm][:,source,:,:32768] = value if anchor==1 else 1.-value
    result,counts = evaluation.distance_check(raw,dry,0,activity=True)
    assert result==evaluation.distance_check(raw,dry,0)
    expected = [0,0]
    expected[anchor] = 64*(t>0.)
    assert counts[source]==[64*(t>0.),64*(t==1.),*expected,*expected]
    assert all(counts[k]==[0]*6 for k in range(3) if k!=source)
    raw["joint"][:,source,:,512:1024] += .02 if anchor==1 else -.02
    with pytest.raises(ArithmeticError):
        evaluation.distance_check(raw,dry,0)


@pytest.mark.parametrize("start",[0,512,88064])
@torch.no_grad()
def test_decision_diagnostics_reproduce_output(start):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3335)
        net = model.AdvantageRemix("joint").eval()
        net.layers[-1].weight.normal_(std=.05)
        net.readout[-1].weight.normal_(std=.1)
        original = torch.randn(1,4,2,start+65536)*.12
        truth = torch.rand_like(original)*.15
        dry = original.sum(1)
        y,_ = evaluation.aligned(net,dry,original)
        raw = {k:(y if k=="joint" else original) for k in m.METHODS}
        rows = evaluation.proposal_errors(net,dry,raw,truth,start)
        assert len(rows)==3
        for j,row in enumerate(rows):
            a,b,c,d,oracle,n,pred,best = row
            assert min(a,b,c)+1.e-9>=oracle>=0.
            assert 0<=pred<=n<=128 and 0<=best<=n
            err = y[:,j,:,start:].double()-truth[:,j,:,start:].double()
            assert d==pytest.approx(float(err.square().sum()),rel=1.e-12)
        y[0,0,0,start] += .25
        with pytest.raises(ArithmeticError):
            evaluation.proposal_errors(net,dry,raw,truth,start)


@pytest.mark.parametrize("start",[0,512,88064])
def test_moving_sums_follow_actual_stereo_windows(start):
    rng = torch.Generator().manual_seed(7507)
    length = start+65536
    truth = torch.randn(1,4,2,length,generator=rng)
    raw = {k:torch.randn(1,4,2,length,generator=rng) for k in m.METHODS}
    values = evaluation.moving_evidence(raw,truth,start)
    assert list(values)==list(m.METHODS)
    gains = torch.rand(8,9,4,dtype=torch.float64,generator=rng)
    relative = gains[:,:,:3]-gains[:,:,3:]
    for key,y in raw.items():
        stats = torch.tensor(values[key],dtype=torch.float64)
        assert stats.shape==(8,8)
        for i in range(8):
            sl = slice(start+8192*i,start+8192*(i+1))
            errors = (y[0,:3,:,sl].double()-truth[0,:3,:,sl].double()).flatten(1)
            products = stats[i,[[0,3,4],[3,1,5],[4,5,2]]]
            torch.testing.assert_close(products,errors@errors.T)
            exact = (relative[i]@errors).square().sum(1)
            torch.testing.assert_close(exact,((relative[i]@products)*relative[i]).sum(1))
            for s,col in ((1.,6),(-1.,7)):
                direct = (errors[0]+s*errors[1]+errors[2]).square().sum()
                torch.testing.assert_close(direct,stats[i,col])
        y[...,:start] = float("nan")
    assert evaluation.moving_evidence(raw,truth,start)==values


@pytest.mark.parametrize("fault",["empty","type","count","start","nan","size","order"])
def test_bad_fader_windows(fault):
    ref = torch.zeros(1,4,2,65536)
    raw = {k:ref.clone() for k in m.METHODS}
    start = 0
    if fault=="empty":raw = {}
    if fault=="type":ref = ref.double()
    if fault=="count":raw.pop("blend")
    if fault=="start":start = False
    if fault=="nan":raw["joint"][0,1,0,8193] = float("nan")
    if fault=="size":ref = ref[...,:-1]
    if fault=="order":raw = dict(reversed(list(raw.items())))
    with pytest.raises((ValueError,ArithmeticError)):
        evaluation.moving_evidence(raw,ref,start)
