"""Use all sixteen preregistered training visits in their original order."""
from collections import Counter
from pathlib import Path

from . import live_visits as visits, visit_remix_training as visit_training
from . import stem_blends as mix, recurrent_screen_training as prior
from .peer_readout_training import read,save,sha


def material(p):
    pin=p["visit_source"]
    path=Path(pin["path"])
    if set(pin)!={"path","sha256"} or p["input_bindings"].get(str(path))!=pin["sha256"] or sha(path)!=pin["sha256"]:
        raise ValueError("Unverified passage catalogue")
    previous=read(path)
    visit_training.verify_recipe(previous)
    keys=("fit_songs","excluded","forbidden_artists","manifest","held","pairs","scored_samples","warmup_samples")
    if any(p[k]!=previous[k] for k in keys):
        raise ValueError("Changed song, partition or evaluation panel")
    return {k:previous[k] for k in ("schedule","order","visits")}


def assignments(p):
    data=material(p)
    if any(p[k]!=v for k,v in data.items()) or len(p["order"])!=mix.STEPS:
        raise ValueError("Unexpected schedule for the complementary blends")
    catalogue=set()
    artists=Counter()
    duos=set()
    for page in range(visits.PAGES):
        q,shard=visits.plan_for_page(p,page)
        block=q["order"][page*visits.BATCHES:(page+1)*visits.BATCHES]
        for i,j in block:
            u,v=(q["schedule"][k] for k in (i,j))
            if (u["donor"] is not None or v["donor"] is None or u["artist"]==v["artist"]
                    or i//visits.PER_SHARD!=shard or j//visits.PER_SHARD!=shard):
                raise ValueError("Each update needs a distinct recording for the donor")
            duos.add(tuple(sorted((u["artist"],v["artist"]))))
            for r in (u,v):
                artists[r["artist"]]+=1
                catalogue.add((r["id"],r["offset"]))
    if (len(artists)!=70 or set(artists.values())!={64} or len(catalogue)!=3960
            or len({k for k,_ in catalogue})!=175 or len(duos)!=1467):
        raise ValueError("Incomplete or altered coverage")
    return dict(artists=len(artists),pairs=len(duos),distinct=len(catalogue))


def receipt(p,h,page,rows):
    plan,shard=visits.plan_for_page(p,page)
    start=shard*visits.PER_SHARD
    if [x["index"] for x in rows]!=list(range(start,start+visits.PER_SHARD)):
        raise ValueError("Incorrect page entries")
    evidence=[]
    for x in rows:
        row=plan["schedule"][x["index"]]
        donor=row["donor"]
        if (set(x)!={"index","sha256"} or not isinstance(x["sha256"],str)
                or len(x["sha256"])!=64 or set(x["sha256"])-set("0123456789abcdef")):
            raise ValueError("Bad input fingerprint")
        second=None if donor is None else plan["schedule"][donor]["offset"]
        evidence.append(x|dict(offset=row["offset"],donor_offset=second))
    return dict(page=page,plan_sha256=h,device="cuda:0",clips=evidence,sha256=prior.seal(evidence))


def inventory(p,h,out,completed):
    """A checkpoint binds exactly the pages used to obtain its optimizer state."""
    if type(completed) is not int or not 0<=completed<=mix.STEPS:
        raise ValueError("Invalid page cursor")
    pins=[]
    for page in range((completed+visits.BATCHES-1)//visits.BATCHES):
        path=out/f"features-{page}.json"
        if not path.is_file() or path.is_symlink():
            raise ValueError("Missing input records")
        q=read(path)
        bare=[dict(index=x["index"],sha256=x["sha256"]) for x in q["clips"]]
        if q!=receipt(p,h,page,bare):
            raise ValueError("Page receipt differs from its registered inputs")
        pins.append(sha(path))
    return pins


def prepare(p,h,out,peers,page,*,reader=None):
    prior.require_cuda(p)
    q,shard=visits.plan_for_page(p,page)
    options = {} if reader is None else {"reader":reader}
    cache,rows=prior.media.prepare(q,peers,shard,capture_fn=prior.raw_pair,**options)
    prior.require_cuda(p)
    expected=receipt(p,h,page,rows)
    path=out/f"features-{page}.json"
    if not path.exists():
        save(path,expected)
    if path.is_symlink() or read(path)!=expected:
        raise ArithmeticError("Changed CUDA page on replay")
    return cache,sha(path)
