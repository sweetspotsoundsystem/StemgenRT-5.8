"""Check excerpt addresses and recovery receipts without fitting a model."""
from copy import deepcopy
import json

import pytest
import torch

from stemgenrt import live_visits as visits
from stemgenrt import mask_competition_training as shards
from stemgenrt import visit_remix_training as train


def table():
    rows = [dict(id=i%175,artist=str(i%70),offset=65536+i*4096,donor=None if i%2==0 else i-1)
            for i in range(1120)]
    offsets = [[row["offset"]+t*163840 for row in rows]for t in range(4)]
    order = [[j,j+1] for page in range(16)for j in range(page//4*280,(page//4+1)*280,2)]
    return dict(schedule=rows,order=order,visits=dict(offsets=offsets))


def test_recipe_matches_reference():
    assert train.RECIPE is train.reference.RECIPE
    assert train.data.predict is train.RECIPE.predict
    assert train.objective is train.RECIPE.objective
    assert train.CONFIG==train.reference.CONFIG
    assert train.TRAINING["unique_cuts"]==3960
    assert train.TRAINING["slots"]==4480
    assert train.TRAINING["pages"]==16
    assert all(train.TRAINING[k]==v for k,v in train.reference.TRAINING.items())
    assert train.fit.keywords==dict(prepare=train.data.prepare,recipe=train.RECIPE,visits=4)
    assert train.signature.keywords==dict(visits=4)
    assert train.TEST_STEPS==(2,1121)
    assert shards.cache_layout(1)==(4,560)
    assert shards.cache_layout(4)==(16,140)


@pytest.mark.parametrize("n",[False,True,None,0,2,3,5,-1,4.,"4"])
def test_cache_layout_rejects_inexact_values(n):
    with pytest.raises(ValueError):
        shards.cache_layout(n)


@pytest.mark.parametrize("page",range(16))
def test_same_artists_donors_and_order(page):
    p = table()
    keep = deepcopy(p)
    changed,shard = visits.plan_for_page(p,page)
    assert p==keep and shard==page//4 and changed["order"]==p["order"]
    for i,(a,b) in enumerate(zip(p["schedule"],changed["schedule"],strict=True)):
        at = p["visits"]["offsets"][page%4][i] if i//280==shard else a["offset"]
        assert b==a|dict(offset=at)


@pytest.mark.parametrize("page",[-1,16,17,None,False,True,0.,1.5,"0"])
def test_bad_page(page):
    with pytest.raises(ValueError):
        visits.plan_for_page(table(),page)


@pytest.mark.parametrize("bad",["negative","off_grid","first","short","missing","repeat",
    "order","out_of_range","id_type","donor_type","wrong_shard"])
def test_bad_addresses(bad):
    p = table()
    if bad=="negative":p["visits"]["offsets"][0][1] = -4096
    if bad=="off_grid":p["visits"]["offsets"][0][1] += 1
    if bad=="first":p["visits"]["offsets"][0][1] += 4096
    if bad=="short":p["visits"]["offsets"][0].pop()
    if bad=="missing":p["schedule"].pop()
    if bad=="repeat":p["order"][0][0] = 1
    if bad=="order":p["order"][0].append(7)
    if bad=="out_of_range":p["order"][0][0] = 280
    if bad=="id_type":p["order"][0][0] = False
    if bad=="donor_type":p["schedule"][1]["donor"] = False
    if bad=="wrong_shard":p["schedule"][1]["donor"] = 280
    with pytest.raises(ValueError):
        visits.plan_for_page(p,0)


def test_no_hidden_training(monkeypatch,tmp_path):
    p = dict(gpu_uuid="none",stop_files=[])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","")
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    for fn in (lambda:train.data.prepare(p,{},0),lambda:train.fit(p,"hash",tmp_path,{}),
               lambda:train.new(p),lambda:train.update(p,{},[],{},1)):
        with pytest.raises(RuntimeError):
            fn()
        assert not list(tmp_path.iterdir())


def test_intervals_include_warmup_and_both_margins():
    start,n = 65536,visits.LENGTH
    assert n==153600
    assert list(visits.legal(start+n+32768,[]))==[start]
    assert not list(visits.legal(start+n+32767,[]))
    assert not list(visits.legal(start+n+32768,[(start,start+1)]))
    assert not list(visits.legal(start+n+32768,[(start+n-1,start+n)]))
    assert list(visits.legal(start+n+32768,[(0,start),(start+n,start+n+1)]))==[start]
    slots = list(visits.legal(2400000,[(900000,1000000)]))
    assert slots and all(at%4096==0 for at in slots)
    assert all(b-a>=n for a,b in zip(slots,slots[1:]))
    assert all(at>=1000000 or at+n<=900000 for at in slots)


@pytest.mark.parametrize("capacity",[0,1,2,10,18,25,30])
def test_redistribution_is_stable(capacity):
    indices = [3,9,21,35,48,52]
    slots = [65536+159744*i for i in range(capacity)]
    first = list(visits.choose("song",indices,slots))
    assert first==list(visits.choose("song",indices[::-1],slots[::-1]))
    assert len(first)==min(18,capacity)
    assert len({k for k,_ in first})==len({at for _,at in first})==len(first)
    assert all(1<=t<=3 and i in indices and at in slots for (t,i),at in first)


def test_boundaries(tmp_path):
    p = table()
    for count in (1,4):
        pages,batches = shards.cache_layout(count)
        receipts = []
        for page in range(pages):
            subset,k = visits.plan_for_page(p,page*4//count)
            rows = subset["schedule"]
            clips = [dict(index=j,offset=rows[j]["offset"],sha256="f"*64,
                        donor_offset=rows[j-1]["offset"] if j%2 else None)
                     for j in range(280*k,280*(k+1))]
            row = dict(clips=clips,shard=page,device="cuda:0",plan_sha256="p",
                       sha256=shards.engine.seal(clips))
            if count==4:
                row.update(visit=page%4,source_shard=k)
            path = tmp_path/f"features-{page}.json"
            path.write_text(json.dumps(row))
            receipts.append(shards.sha(path))
        for cursor in (0,1,2,19,20,139,140,141,559,560,561,1119,1120,1121,1122,2239,2240):
            expected = shards.engine.seal(receipts[:(cursor+batches-1)//batches])
            assert shards.signature(tmp_path,"p",cursor,visits=count)==expected
            if count==4:
                assert train.signature(tmp_path,"p",cursor)==expected


@pytest.mark.parametrize("field",["index","offset","donor_offset","visit","source_shard",
                                 "shard","device","plan_sha256","sha256"])
def test_reject_damaged_feature_receipt(tmp_path,field):
    clips = [dict(index=i,offset=65536,donor_offset=None) for i in range(280)]
    if field in ("index","offset","donor_offset"):
        clips[1][field] = -23
    row = dict(visit=0,source_shard=0,shard=0,clips=clips,device="cuda:0",plan_sha256="p",
               sha256=shards.engine.seal(clips))
    if field in row:
        row[field] = -23
    (tmp_path/"features-0.json").write_text(json.dumps(row))
    with pytest.raises(ValueError):
        train.signature(tmp_path,"p",1)

def catalogue():
    from collections import Counter
    anchors = table()
    tally = Counter()
    lengths = Counter()
    artists = {}
    for i,item in enumerate(anchors["schedule"]):
        artist = i%70
        recording = (i//70)%(3 if artist<35 else 2)
        key = f"{artist}/{recording}"
        item.update(id=key,offset=65536+155648*tally[key])
        tally[key] += 1
        lengths[key] += 4 if i<600 else 3
        artists[key] = item["artist"]
    songs = [dict(id=k,artist=artists[k],frames=65536+(n-1)*155648+153600+32768)
             for k,n in lengths.items()]
    assert len(songs)==175 and sum(lengths.values())==3960
    p = dict(training=train.TRAINING,warmup_samples=88064,scored_samples=65536,
        schedule=anchors["schedule"],order=anchors["order"],fit_songs=songs,excluded={},
        forbidden_artists=[],held={"studio":[dict(artist="held")]})
    old = dict(fit_songs=songs,excluded={},schedule=[])
    p["visits"] = visits.visits(p,old)
    return p,old


def test_authenticated_recipe(tmp_path):
    p,old = catalogue()
    path = tmp_path/"control.json"
    path.write_text(json.dumps(old))
    p["schedule_source"] = dict(path=str(path),sha256=train.sha(path))
    train.verify_recipe(p)
    train.data.validate_visits(p)
    assert train.engine is train.reference.engine
    assert p["visits"]["fallback_count"]==520
    assert p["visits"]["offsets"]==visits.visits(p,old)["offsets"]
    path.write_text("{}")
    with pytest.raises(ValueError):
        train.data.validate_visits(p)


@pytest.mark.parametrize("field",["method","grid","pages","updates_per_page","warmup","samples",
                                 "fallback","fallback_count","distinct","offsets"])
def test_unrecognized_recipe(field):
    p,_ = catalogue()
    p["visits"][field] = None
    with pytest.raises(ValueError):
        train.verify_recipe(p)


@pytest.mark.parametrize("reason",["held","forbidden","bad_artist","earlier","excluded","off_grid","overlap"])
def test_reserved_intervals_and_people(reason):
    p,old = catalogue()
    row = p["schedule"][0]
    if reason=="held":
        p["held"]["studio"].append(dict(artist=row["artist"]))
    elif reason=="forbidden":
        p["forbidden_artists"].append(row["artist"])
    elif reason=="bad_artist":
        row["artist"] = "different"
    elif reason=="earlier":
        old["schedule"].append(dict(id=row["id"],offset=row["offset"]+153599))
    elif reason=="excluded":
        p["excluded"][row["id"]] = [(row["offset"]-10,row["offset"]+1)]
    elif reason=="off_grid":
        row["offset"] += 1
    else:
        p["schedule"][210]["offset"] = row["offset"]+4096
    with pytest.raises(ValueError):
        visits.visits(p,old)


@pytest.mark.parametrize("variant",["fixed","visits","swapped","incomplete","duplicate"])
def test_fitted_loader_validates_training_method(variant,tmp_path,monkeypatch):
    from stemgenrt import checkpoint, stem_attention_remix_export as export
    p,_ = catalogue()
    p.update(schema=train.model.SCHEMA,parent_hashes=train.data.RELEASE,objective={"primary":"joint"},
             models={s:dict(path=str(tmp_path/"frozen"),sha256="a"*64) for s in train.model.SOURCES})
    if variant=="fixed":
        p.pop("visits")
        p["training"] = train.reference.TRAINING
    if variant=="swapped":
        p["training"] = train.reference.TRAINING
    if variant=="incomplete":
        p.pop("visits")
    if variant=="duplicate":
        row = p["visits"]["offsets"]
        j = next(i for i in range(1120) if row[1][i]!=row[0][i])
        row[1][j] = row[0][j]
    class ReachedReader(Exception):
        pass
    def halt(*args,**kwargs):
        raise ReachedReader
    monkeypatch.setattr(checkpoint,"load_model",halt)
    with pytest.raises(ReachedReader if variant in ("fixed","visits") else ValueError):
        export.load_fitted(p,tmp_path,"b"*64,"joint")


@pytest.mark.parametrize("field",["grid","warmup","samples","pages","updates_per_page","distinct","fallback_count"])
def test_visit_counts_are_integers(field):
    p,_ = catalogue()
    p["visits"][field] = float(p["visits"][field])
    with pytest.raises(ValueError):
        train.verify_recipe(p)


@pytest.mark.parametrize("key",["cache_visits","pages","updates_per_page","unique_cuts","slots"])
def test_training_counts_are_integers(key):
    p,_ = catalogue()
    p["training"] = p["training"]|{key:float(p["training"][key])}
    with pytest.raises(ValueError):
        train.verify_recipe(p)


@pytest.mark.parametrize("damage",["artist","overlap","exclusion","range","extra","duplicate",
                                  "slot","noninteger","forbidden","copy_song","catalogue","missing"])
def test_cannot_export_damaged_schedule(damage):
    p,_ = catalogue()
    table = p["visits"]["offsets"]
    i = next(j for j in range(1120) if table[1][j]!=table[0][j])
    row = p["schedule"][i]
    song = row["id"]
    if damage=="artist":
        p["held"]["studio"].append(dict(artist=row["artist"]))
    elif damage=="forbidden":
        p["forbidden_artists"].append(row["artist"])
    elif damage=="overlap":
        table[1][i] = row["offset"]+4096
    elif damage=="exclusion":
        t = table[1][i]
        p["excluded"][song] = [(t+153599,t+153601)]
    elif damage=="range":
        table[1][i] = 4096*999999
    elif damage=="extra":
        p["visits"]["other"] = 0
    elif damage=="duplicate":
        table[2][i] = table[1][i]
    elif damage=="slot":
        table[1].pop()
    elif damage=="noninteger":
        table[2][i] = float(table[2][i])
    elif damage=="copy_song":
        p["fit_songs"].append(p["fit_songs"][0])
    elif damage=="catalogue":
        p["fit_songs"][0]["frames"] = 0
    else:
        p["fit_songs"].pop()
    with pytest.raises(ValueError):
        train.verify_recipe(p)
