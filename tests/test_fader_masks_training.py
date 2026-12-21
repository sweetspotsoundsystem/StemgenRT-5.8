"""Optimizer configuration and targets checked without instantiating a CPU optimizer."""
import pytest
import torch

from stemgenrt import fader_masks as model, fader_masks_data as data
from stemgenrt import fader_masks_training as train, fader_masks_evaluation as evaluation
from stemgenrt import fader_masks_metrics as m
from stemgenrt import mask_competition_training as earlier
from stemgenrt import specialist_exchange_training as original


def test_training_schedule_and_recipe():
    assert train.TOTAL==2240 and train.TEST_STEPS==(2,1121)
    assert train.CONFIG["optimizer_updates"]==6720 and train.CONFIG["repeated_updates"]==6
    assert train.TRAINING["geometry"]==[model.specification(k) for k in model.ARMS]
    assert train.TRAINING["controls"]==dict(fade=280,cut=280,solo=280,absent=280)
    assert train.RECIPE.targets is train.targets
    assert train.RECIPE.objective is train.objective
    assert original.DEFAULT.objective is earlier.RECIPE.objective is None
    assert train.TRAINING["physical_examples"]==2240
    assert train.TRAINING["cached_alignment_frames"]==513
    assert train.TRAINING["measured_group_sums"]==4 and train.TRAINING["control_order"]==1
    assert train.TRAINING["power_mean_order"]==4 and train.TRAINING["swap_fraction"]==.4
    assert train.TRAINING["mixer_fraction"]==.55 and train.TRAINING["relative_ridge"]==.0003
    assert data.prepare is data.prior.prepare and data.capture is data.prior.capture
    assert original.DEFAULT.targets is earlier.RECIPE.targets is original.loss.targets
    assert train.RECIPE.predict is data.predict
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
                 prepare=lambda:data.prepare(arg,{},0),capture=lambda:data.capture(arg,{},None,None))
    with pytest.raises(RuntimeError):
        calls[fn]()
    assert not list(tmp_path.iterdir())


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
def test_fader_objective_uses_matching_local_reference(success,monkeypatch):
    monkeypatch.setattr(m.common.base,"REPEATS",20)
    groups,pairs = synthetic(success)
    result = m.report(groups,pairs)
    assert result["screen"] is result["commercial"] is success
    assert not result["secondary"] and not result["deployment_qualified"]
    assert list(result["panels"])==list(m.data.PANELS)
    for panel,summary in result["panels"].items():
        for key in ("release","trace","local"):
            assert summary["scores"][key]["four"]["mean"]==0.
        assert summary["passes"]==dict(local=False,joint=success,trace=False)
        assert summary["robustness"]["four"]==summary["scores"]["joint"]["four"]
        assert summary["robustness"]["stems"]==summary["scores"]["joint"]["stems"]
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


def test_robustness_effect_measured_on_paired_units(monkeypatch):
    monkeypatch.setattr(m.common.base,"REPEATS",20)
    groups,pairs = synthetic(False)
    panel = "studio"
    for i,r in enumerate(groups[panel]):
        for cut in r["cuts"]:
            cut["natural"]["whole"]["error"]["trace"][2] = .2 if i%2 else .4
    evidence = m.panel_score(panel,groups[panel],pairs[panel])["robustness"]
    assert evidence["four"]["n"]==40 and evidence["four"]["wins"]==40
    assert evidence["four"]["mean"]==pytest.approx(evidence["stems"]["vocals"]["mean"]/4.)
    assert evidence["four"]["low"]>0
    assert all(evidence["stems"][s]["mean"]==0. for s in ("drums","bass","other"))


@pytest.mark.parametrize("key",["local","joint","trace"])
def test_no_permutation_of_registered_comparisons(key,monkeypatch):
    monkeypatch.setattr(earlier,"require_cuda",lambda p:None)
    changed = ["other" if arm==key else arm for arm in train.ARMS]
    with pytest.raises(ValueError,match="schedule"):
        train.fit(dict(schema=model.SCHEMA,arms=changed),"h",None,{})


def sums(g):
    a = [float(g[j,j]) for j in range(3)]
    b = [float(g[j,j]+g[k,k]+2*g[j,k]) for j,k in ((0,1),(0,2),(1,2))]
    return a,b+[float(g.sum())]


@pytest.mark.parametrize("seed",range(4))
def test_generalized_mixer_bounds(seed):
    import numpy as np
    rng = np.random.default_rng(seed)
    for _ in range(12):
        a,b = rng.normal(size=(2,3,32))
        r,t = a@a.T,b@b.T
        for g in r,t:
            np.testing.assert_allclose(m.fader_matrix(*sums(g)),g,atol=1.e-12)
        f = rng.uniform(0.,1.,size=(1024,4))
        v = f[:,:3]-f[:,3:]
        q = 100.*(1.-((v@b)**2).sum(1)/((v@a)**2).sum(1))
        lo,hi = m.fader_range(r,t)
        values,vecs = np.linalg.eig(np.linalg.solve(r,t))
        assert lo<=q.min()<q.max()<=hi
        for i,expected in ((values.argmin(),hi),(values.argmax(),lo)):
            x = np.append(vecs[:,i],0.)
            y = (x-x.min())/(x.max()-x.min())
            d = y[:3]-y[3]
            assert 100.*(1.-(d@t@d)/(d@r@d))==pytest.approx(expected,abs=1.e-10)


@pytest.mark.parametrize("wrong",["total","negative","nan","indefinite","shape","singular","skew","infinite"])
def test_mixer_rejects_corruption(wrong):
    import numpy as np
    u,v = sums(np.eye(3))
    if wrong=="negative":v[0]=-1.
    if wrong=="total":v[-1]+=.0001
    if wrong=="nan":v[-1]=np.nan
    if wrong=="indefinite":v[0]+=5.;v[-1]+=5.
    if wrong=="shape":v.pop()
    g = np.eye(3)
    if wrong=="singular":g[0]=0
    if wrong=="skew":g[0,1]=.5
    if wrong=="infinite":g[1,1]=np.inf
    with pytest.raises(ValueError):
        m.fader_matrix(u,v)
        m.fader_range(g,np.eye(3))


def test_mixer_aggregate_weights_and_normalization():
    import numpy as np
    def rows(name):
        out = []
        for i in range(3):
            r = {"root":"a" if i==0 else "b","cuts":[]}
            for dry in (1.,3.):
                groups = {}
                for span in ("whole","first"):
                    groups[span] = {k:sums(np.eye(3)*dry*(1.+(i==0)*(k=="joint"))*(1.+(dry==1.)))
                                    for k in m.METHODS}
                doc = {s:dict(mix=dry,error={k:g[0]+[0.] for k,g in values.items()})
                       for s,values in groups.items()}
                doc["fader"] = {s:{k:g[1] for k,g in values.items()} for s,values in groups.items()}
                r["cuts"].append({view:doc for view in ("natural","fade","cut")})
            out.append(r)
        return out
    items = {k:rows(k) for k in m.data.PANELS}
    for panel,table in m.mixer_report(items,items).items():
        for v in table.values():
            assert v["units"]==3
            expected = -100./3. if panel=="transfer_commercial" else -50.
            assert v["joint_vs_trace"]==pytest.approx([expected]*2)
            assert v["versus_release"]["joint"]==pytest.approx([expected]*2)
            assert v["versus_release"]["local"]==pytest.approx([0.]*2)
    items["commercial"][0]["cuts"][0]["natural"]["whole"]["mix"] = -10
    with pytest.raises(ValueError):
        m.mixer_report(items,items)
