"""Evaluate new passages of the original training tracks with an unchanged live model."""
from functools import partial

from . import stem_attention_remix_training as reference, visit_remix_data as data
from . import live_visits as fresh, mask_competition_training as shards
from .peer_readout_training import read, sha

engine = reference.engine
model,ARMS,DEV = reference.model,reference.ARMS,reference.DEV
TOTAL,INTERVAL,TEST_STEPS = reference.TOTAL,reference.INTERVAL,reference.TEST_STEPS
require_cuda,CONFIG = data.require_cuda,reference.CONFIG
TRAINING = reference.TRAINING|dict(cache_visits=fresh.VISITS,pages=fresh.PAGES,
            updates_per_page=fresh.BATCHES,unique_cuts=fresh.EXPECTED,
            slots=fresh.VISITS*fresh.ANCHORS,refresh="same-song-fresh-visits-v1")
RECIPE,objective,targets = reference.RECIPE,reference.objective,reference.targets
learning_rate = reference.learning_rate
new,checked,restore,bundle = reference.new,reference.checked,reference.restore,reference.bundle
update,load_adapters = reference.update,reference.load_adapters


def verify_recipe(p):
    """Check the authenticated deployment plan without reopening the training catalogue."""
    d = p.get("visits")
    numbers = {"grid","warmup","samples","pages","updates_per_page","distinct","fallback_count"}
    if (p.get("training")!=TRAINING or not isinstance(d,dict)
            or set(d)!=numbers|{"method","fallback","offsets"} or any(type(d[k]) is not int for k in numbers)
            or any(type(p["training"][k]) is not int for k in ("cache_visits","pages","updates_per_page","unique_cuts","slots"))
            or d.get("method")!=TRAINING["refresh"] or d.get("grid")!=4096
            or d.get("warmup")!=data.WARM or d.get("samples")!=data.SAMPLES
            or d.get("pages")!=fresh.PAGES or d.get("updates_per_page")!=fresh.BATCHES
            or d.get("fallback")!="original_offset" or d.get("distinct")!=fresh.EXPECTED
            or d.get("fallback_count")!=TRAINING["slots"]-fresh.EXPECTED
            or type(d.get("offsets")) is not list or len(d["offsets"])!=fresh.VISITS):
        raise ValueError("Unrecognized training visits")
    songs = {s["id"]:s for s in p["fit_songs"]}
    if len(songs)<fresh.SONGS or len(songs)!=len(p["fit_songs"]):
        raise ValueError("Missing training songs")
    held = {r["artist"] for panel in p["held"].values() for r in panel}
    held.update(p["forbidden_artists"])
    for item in p["schedule"]:
        song = songs.get(item["id"])
        if (not song or item["artist"]!=song["artist"] or item["artist"] in held
                or type(song.get("frames")) is not int):
            raise ValueError("Unexpected training recording")
    seen,anchors = set(),set()
    addresses = {}
    # Before fitting, validate_visits also reconstructs all choices against
    # the earlier specialist plan. Export needs only this signed plan.
    for page in range(fresh.PAGES):
        changed,group = fresh.plan_for_page(p,page)
        start = group*fresh.PER_SHARD
        for i in range(start,start+fresh.PER_SHARD):
            row = changed["schedule"][i]
            key = (row["id"],row["offset"])
            song,at = key
            if (at+fresh.LENGTH>songs[song]["frames"]-32768 or
                    any(at<hi and at+fresh.LENGTH>lo for lo,hi in p["excluded"].get(song,()))):
                raise ValueError("Training passage outside the available intervals")
            if page%fresh.VISITS==0:
                if key in seen:
                    raise ValueError("Overlapping original passage")
                anchors.add(key)
            if key in seen and (key not in anchors or at!=p["schedule"][i]["offset"]):
                raise ValueError("Repeated a fresh training interval")
            if key not in seen:
                addresses.setdefault(song,[]).append(at)
            seen.add(key)
    for starts in addresses.values():
        starts.sort()
        if any(b-a<fresh.LENGTH for a,b in zip(starts,starts[1:])):
            raise ValueError("Training passages overlap")
    if len(seen)!=fresh.EXPECTED or len(anchors)!=fresh.ANCHORS or len(addresses)!=fresh.SONGS:
        raise ValueError("Wrong number of distinct training intervals")


def validate(p):
    verify_recipe(p)
    reference.validate(p|dict(training=reference.TRAINING))
    data.validate_visits(p)


def binding(p,path,digest):
    if p!=read(path) or sha(path)!=digest:
        raise ValueError("The registered plan changed")
    validate(p)
    for k,v in (p["source_bindings"]|p["input_bindings"]).items():
        if sha(k)!=v:
            raise ValueError("Source or input changed: "+str(k))


signature = partial(shards.signature,visits=fresh.VISITS)
fit = partial(shards.fit,recipe=RECIPE,prepare=data.prepare,visits=fresh.VISITS)


def main():
    import argparse
    from pathlib import Path
    from . import rhythm_frozen
    from .peer_readout_training import record_lock
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fit","score"))
    parser.add_argument("--plan",required=True,type=Path)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--output",required=True,type=Path)
    args = parser.parse_args()
    p = read(args.plan)
    h = args.sha256
    require_cuda(p)
    rhythm_frozen.configure_gpu(p)
    binding(p,args.plan,h)
    if args.output.resolve()!=args.plan.resolve().parent/"records":
        raise ValueError("Use the allocated records directory")
    with record_lock(args.output/"run.lock"):
        peers = data.load_peers(p)
        if args.stage=="fit":
            if (args.output/"endpoint.json").exists():
                raise ValueError("The final adapter is already sealed")
            fit(p,h,args.output,peers)
        else:
            from . import stem_attention_remix_evaluation as evaluation
            evaluation.score(p,h,args.output,peers,load_adapters(args.output,h,DEV))
        data.verify_parents(peers)
        require_cuda(p)


if __name__=="__main__":
    main()
