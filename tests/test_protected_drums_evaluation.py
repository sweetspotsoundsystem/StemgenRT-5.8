"""Data identity, exclusions and evidence tests with synthetic records."""
import copy
import json
import math
from pathlib import Path

import pytest

from stemgenrt import protected_drums_data as d, protected_drums_evaluation as trial


def stub(i,root="musdb18hq"):
    return dict(artist=f"artist{i}",name=f"artist{i} - work{i}",mixture_fingerprint=str(1100+i),
                source_sha256=f"{i:064x}",frames=10_000_000,root=root,offsets=[0,1_000_064])


def previous(index):
    return stub(index)|dict(artist=f"earlier{index}",name=f"record {index+500}")


@pytest.mark.parametrize("i",range(6))
def test_address_selection_is_metadata_only(i):
    item = stub(i)
    first = d.positions(item,[])
    second = d.positions(item,[(a,a+d.LENGTH) for a in first])
    assert second==d.positions(item,[(a,a+d.LENGTH) for a in first])
    assert all(t%4096==0 for t in first+second)
    assert all(abs(a-b)>=d.LENGTH for a in first for b in second)
    assert first[0]+d.LENGTH<=item["frames"]//2<=first[1]
    with pytest.raises(ValueError):
        d.positions(item,[(0,item["frames"])])


@pytest.mark.parametrize("fault",["artist","title","fingerprint","missing","duplicate"])
def test_disjoint_by_normalized_artist_title_and_hash(fault):
    old = [previous(143)]
    new = [stub(i) for i in range(109)]
    d.verify_people(old,new)
    if fault=="artist":
        new[23]["artist"]="EARLIER---143"
    elif fault=="title":
        new[0]["title"]="record 643"
    elif fault=="fingerprint":
        new[15]["mixture_fingerprint"]=old[0]["mixture_fingerprint"]
    elif fault=="missing":
        new.pop()
    else:
        new[2]["artist"]=new[1]["artist"]
    with pytest.raises(ValueError):
        d.verify_people(old,new)


def metadata(tmp_path):
    manifest = tmp_path/"songs.json"
    manifest.write_text(json.dumps(dict(tracks=[])))
    n = iter(range(213))
    held = {k:[stub(next(n),root) for root,count in d.ROOTS[k].items() for _ in range(count)] for k in d.PANELS}
    orig = {k:held[k] for k in d.PANELS[:2]}
    band = dict(held=orig,fit_songs=[stub(400)],models={},parent_hashes=d.base.RELEASE,
                manifest=dict(path=str(manifest),sha256=d.sha(manifest)),allocation={},training_runtime={},
                gpu_uuid="example",scored_samples=d.base.SAMPLES,warmup_samples=d.base.WARM)
    mask = copy.deepcopy(band)|dict(pairs=d.masks.pairs(orig))
    studio,commercial = (held[k] for k in d.PANELS[2:])
    earlier = [[j*1_000_064 for j in range(2,6)] for _ in studio]
    return band,mask,studio,commercial,earlier,[stub(i) for i in range(601,620)]


def test_panel_geometry(tmp_path):
    args = metadata(tmp_path)
    p = d.protocol(*args)
    assert p==d.protocol(*args)
    assert list(map(len,p["pairs"].values()))==[20,32,26,28]
    for name,pairs in p["pairs"].items():
        ids = [i for pair in pairs for i in pair["artists"]]
        assert len(set(ids))==len(ids)==d.SIZES[name]//2*2
        for pair in pairs:
            for index in pair["artists"]:
                assert p["held"][name][index]["root"]==pair["root"]
    assert p["held"]["transfer_studio"][0]["offsets"]!=args[2][0]["offsets"]


@pytest.mark.parametrize("fault",["manifest","overlap","reserve","parents","pairs","studio","commercial",
                                  "earlier","duplicate","wrong-root","wrong-order"])
def test_reject_incomplete_or_modified_inventory(tmp_path,fault):
    args = metadata(tmp_path)
    band,mask,studio,commercial,earlier,reserve = args
    if fault=="manifest":
        Path(band["manifest"]["path"]).write_text("[]")
    elif fault=="overlap":
        for p in (band,mask):
            p["held"]["studio"][0]["offsets"]=[0,128]
    elif fault=="reserve":
        reserve.pop()
    elif fault=="parents":
        mask["parent_hashes"]={}
    elif fault=="pairs":
        mask["pairs"]["studio"][0]["artists"].reverse()
    elif fault=="studio":
        studio[0]["offsets"].pop()
    elif fault=="commercial":
        commercial[0]["offsets"].pop()
    elif fault=="earlier":
        earlier.pop()
    elif fault=="duplicate":
        commercial[0]["artist"]=studio[0]["artist"]
    elif fault=="wrong-root":
        studio[0]["root"]="missing"
    else:
        for p in (band,mask):
            p["held"]=dict(reversed(p["held"].items()))
    with pytest.raises(ValueError):
        d.protocol(*args)


def test_transfer_metadata_must_be_bound(tmp_path):
    item = tmp_path/"entry.json"
    item.write_text("[3]")
    ref = dict(path=str(item),sha256=d.sha(item))
    p = dict(input_bindings={str(item):ref["sha256"]})
    assert d.bound(p,ref)==[3]
    item.write_text("[5]")
    with pytest.raises(ValueError):
        d.bound(p,ref)


def test_atomic_recording_and_compression(tmp_path):
    record = dict(plan="mock",cuts=[{"x":[1.,2.,3.]*100},{}])
    a,b = (tmp_path/f"example-{i}.json.gz" for i in range(2))
    for f in (a,b):
        trial.persist(f,record)
        assert f.stat().st_size<len(json.dumps(record))
        assert trial.compressed(f)==record
    assert a.read_bytes()==b.read_bytes()
    with pytest.raises(ValueError):
        trial.persist(a,{})
    with pytest.raises(ValueError):
        trial.persist(tmp_path/"invalid",dict(x=math.nan))
    with pytest.raises(ValueError):
        trial.compressed(tmp_path/"absent")
    assert sorted(tmp_path.iterdir())==[a,b]


def sample():
    side = dict(mix=2.,target=[.5]*4,error=dict(release=[.25]*4))
    row = dict(input="input",aligned="aligned",outputs=dict(release="mix"),whole=side,first=side)
    return dict(root="set",panel="studio",index=3,artists=[6,7],cuts=[dict(fade=row)])


@pytest.mark.parametrize("fault",["input","aligned","outputs","error","target","mix","labels","panel","order","pair"])
def test_equivalence_requires_exact_hashes_and_consistent_numbers(fault):
    a,b = sample(),sample()
    trial.compare(a,b,["release"])
    view = b["cuts"][0]["fade"]
    if fault in ("input","aligned"):
        view[fault]="new"
    elif fault=="outputs":
        view[fault]["release"]="new"
    elif fault=="error":
        view["first"]["error"]["release"][0]=math.inf
    elif fault=="target":
        view["whole"]["target"][1]=.25
    elif fault=="mix":
        view["first"]["mix"]=.5
    elif fault=="labels":
        b["cuts"][0]=dict(cut=view)
    elif fault=="panel":
        b["panel"]="commercial"
    elif fault=="order":
        b["artists"].reverse()
    elif fault=="pair":
        b["index"]+=1
    with pytest.raises((ValueError,ArithmeticError)):
        trial.compare(a,b,["release"])


@pytest.mark.parametrize("fault",["missing","content","plan","endpoint"])
def test_source_records_match_the_endpoint(tmp_path,fault):
    rec = tmp_path/"rec.json"
    raw = dict(plan_sha256="plan",endpoint_sha256="end")
    rec.write_text(json.dumps(raw))
    study = dict(result=dict(path=str(tmp_path/"result.json")),plan=dict(sha256="plan"),
                 endpoint=dict(sha256="end"))
    p = dict(trained=dict(bands=study),input_bindings={str(rec):trial.sha(rec)})
    assert trial.previous(p,"bands","rec.json")==raw
    if fault=="missing":
        rec.unlink()
    elif fault=="content":
        rec.write_text("{}")
    else:
        study[fault]["sha256"]="wrong"
    with pytest.raises((ValueError,FileNotFoundError)):
        trial.previous(p,"bands","rec.json")


@pytest.mark.parametrize("key",list(trial.CONFIG))
def test_forbid_unregistered_schedule(key):
    changed = trial.CONFIG|{key:None}
    with pytest.raises(ValueError):
        trial.validate(changed)
