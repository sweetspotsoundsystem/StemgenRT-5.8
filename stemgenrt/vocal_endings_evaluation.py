"""Test a fixed release control on real endings, quieter singing and matched edits."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path

import torch

from . import vocal_endings_data as audio, vocal_release_evaluation as replay
from . import vocal_gate_data as corpus, vocal_gate_evaluation as previous, vocal_gate_training as training
from . import rhythm_frozen, rhythm_measurements as metrics, vocal_release as release
from .peer_readout_training import allowed, read, save, record_lock, sha

SCHEMA = audio.SCHEMA
SEED = audio.SEED
PRIMARY = "level_drop"
CONTROL = replay.CONTROL


def validate_addresses(p, old):
    """Keep the fitting and validation artists separate. Reuse only unseen passages."""
    if old["models"] != p["models"] or old["manifest"] != p["manifest"]:
        raise ValueError("Changed training inventory")
    fitting = {v["artist"] for v in old["schedule"]}
    seen = set()
    counts = {}
    for domain,rows in p["held"].items():
        earlier = {x["item"]["id"]:x for x in old["held"][domain]}
        counts[domain] = {k:sum(bool(x[k]) for x in rows) for k in ("event",*audio.NATURAL)}
        counts[domain]["inputs"] = sum(len(audio.jobs(x)) for x in rows)
        for row in rows:
            item = row["item"]
            artist = item["artist"]
            origin = earlier[item["id"]]
            if item != origin["item"] or artist in seen or artist in fitting:
                raise ValueError("Repeated or unrecognized artist or changed recording")
            seen.add(artist)
            old_starts = [origin["ordinary"]]
            if origin["event"]:
                old_starts.append(origin["event"]["offset"])
            for _,at,_ in audio.jobs(row):
                if (type(at) is not int or at%4096 or at < 0 or at+corpus.LENGTH > item["frames"]
                        or any(abs(at-pre) < corpus.LENGTH for pre in old_starts)):
                    raise ValueError("Reused or incomplete passage")
            for kind in audio.NATURAL:
                if row[kind] and audio.category(row[kind]["levels"]) != kind:
                    raise ValueError("Mislabeled reference event")
    if {k:len(v) for k,v in p["held"].items()} != p["objective"]["panels"] or counts != p["objective"]["coverage"]:
        raise ValueError("Changed event coverage")


def load_parent(p):
    path = Path(p["prior_plan"])
    old, digest = read(path), sha(path)
    training.check_plan(old,path,digest)
    if digest != p["objective"]["training_sha256"]:
        raise ValueError("Unexpected model plan")
    validate_addresses(p,old)
    return old,digest,path.parent/"records"


def validate(row,key,*,final):
    expected = {kind for kind,_,_ in audio.jobs(key["entry"])}
    actual = set(row["views"])
    if not actual <= expected or (final and expected != actual):
        raise ValueError("Changed physical inputs")
    ordinary = {k:v for k,v in row["views"].items() if k not in audio.NATURAL}
    replay.validate(row | dict(views=ordinary),key,final=final)
    for kind in audio.NATURAL:
        if kind in actual:
            replay.validate(row | dict(views={"natural":row["views"][kind]}),key,final=False)


def check_audio(row,decoded):
    if row["event"]:
        clip = decoded[row["event"]["offset"]]
        if corpus.history.active(clip,"vocals") != row["event"]["levels"]:
            raise ArithmeticError("Changed edit references")
    for name in audio.NATURAL:
        point = row[name]
        if point:
            levels = audio.levels(decoded[point["offset"]])
            if levels != point["levels"] or audio.category(levels) != name:
                raise ArithmeticError("Changed natural references")


def score(p,digest,out):
    rhythm_frozen.configure_gpu(p)
    db = training.tracks(p)
    nets = previous.load_models(*load_parent(p))
    pending = []
    for path,key in replay.roster(p,digest,out):
        if path.exists():
            validate(read(path),key,final=True)
        else:
            pending.append((path,key))
    if not pending:
        return

    def decode(index):
        allowed(p)
        row = pending[index][1]["entry"]
        offsets = sorted({at for _,at,_ in audio.jobs(row)})
        item = row["item"] | dict(offsets=offsets)
        data = rhythm_frozen.read_song(p,db,item,corpus.LENGTH)
        clips = dict(zip(offsets,data,strict=True))
        check_audio(row,clips)
        return clips

    with ThreadPoolExecutor(max_workers=1) as io:
        future = io.submit(decode,0)
        for i,(path,key) in enumerate(pending):
            allowed(p)
            path.parent.mkdir(exist_ok=True)
            clips = future.result()
            if i+1 < len(pending):
                future = io.submit(decode,i+1)
            partial = path.with_suffix(".partial")
            row = read(partial) if partial.exists() else key | dict(views={})
            validate(row,key,final=False)
            for name,at,kind in audio.jobs(key["entry"]):
                allowed(p)
                media = {k:t.cuda() for k,t in clips[at].items()}
                if name in row["views"]:
                    wave = corpus.example(media,kind)[0]
                    if replay.history.hash_audio(wave) != row["views"][name]["input_sha256"]:
                        raise ArithmeticError("Changed recovered input")
                    continue
                row["views"][name] = replay.observation(nets,media,kind)
                validate(row,key,final=False)
                save(partial,row)
            validate(row,key,final=True)
            partial.replace(path)
            print(key["panel"],int(path.stem)+1,len(row["views"]),flush=True)


def measures():
    yield from previous.measures()
    for kind in audio.NATURAL:
        for role in previous.ROLES:
            for section in previous.INTERVALS:
                yield kind,role,section


def effect(row,kind,role,section,arm,control):
    """Always count genuine endings, including a silent target, on a non-silent mixture."""
    if kind != "ending" or role != "vocals":
        return previous.effect(row,kind,role,section,arm,control)
    sample = row["views"].get(kind)
    if not sample:
        return None
    def energy(v):
        return math.fsum(v[i] for i in previous.INTERVALS[section])
    mix = energy(sample["dry"])
    if mix <= 1.e-8:
        return None
    before,after = (energy(sample["errors"][k][role])+1.e-8*mix for k in (control,arm))
    return 10.*math.log10(before/after)


def decision(tables):
    t = tables[PRIMARY+"_vs_base"]
    criteria = replay.decisions(t,tables[PRIMARY+"_vs_"+CONTROL[PRIMARY]])
    def passed(key, confident=False):
        metric = t[key]
        return (metric["n"]>=16 and metric["mean"] is not None and metric["mean"]>=0.
                and (not confident or metric["lower"]>0.))
    criteria["real_ending"] = passed("ending_vocals_primary",True) and passed("ending_other_primary")
    criteria["real_fade"] = all(passed("fade_"+role+"_primary") for role in previous.ROLES)
    return criteria


def report(p,digest,out):
    _,_,records = load_parent(p)
    files,panels,verdict = {},{},{}
    groups = {d:[] for d in p["held"]}
    n = 0
    for path,key in replay.roster(p,digest,out):
        row = read(path)
        validate(row,key,final=True)
        files[str(path.relative_to(out))] = sha(path)
        groups[key["panel"]].append(row)
        n += len(row["views"])
    if n != sum(v["inputs"] for v in p["objective"]["coverage"].values()):
        raise ValueError("Missing scored events")
    for domain,rows in groups.items():
        roots = [r["entry"]["item"]["root"] for r in rows]
        tables = {}
        for arm,control in replay.PAIRS:
            tab = {}
            for kind,role,window in measures():
                values = [effect(r,kind,role,window,arm,control) for r in rows]
                tab[previous.tag(kind,role,window)] = metrics.stats(values,roots)
            tables[arm+"_vs_"+control] = tab
        panels[domain] = tables
        verdict[domain] = decision(tables)
    lead = all(all(row.values()) for row in verdict.values())
    save(out/"result.json",dict(plan_sha256=digest,endpoint_sha256=sha(records/"endpoint.json"),
        files=files,panels=panels,verdict=verdict,leads={PRIMARY:lead},inputs=n,optimizer_updates=0,
        certificates=n*replay.COUNT*len(release.OPTIONS),deployment_qualified=False))
    print("Natural Vocal endings",lead,verdict,flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("score","report"))
    cli.add_argument("--plan",type=Path,required=True)
    cli.add_argument("--sha256",required=True)
    cli.add_argument("--output",type=Path,required=True)
    args = cli.parse_args()
    p = read(args.plan)
    cfg = p["objective"]
    if (sha(args.plan) != args.sha256 or p["schema"] != SCHEMA or p["seed"] != SEED
            or p["fit_device"] is not None or p["score_device"] != "cuda" or p["optimizer_updates"]
            or p["batch_size"] != 1 or cfg["primary"] != PRIMARY or cfg["limits"] != audio.LIMITS
            or tuple(cfg["arms"]) != release.OPTIONS or cfg["control"] != CONTROL
            or cfg["detector"] != release.DETECTOR or cfg["bootstrap_seed"] != metrics.SEED
            or [corpus.LENGTH,corpus.START,corpus.END] != cfg["geometry"]
            or any(sha(f)!=h for f,h in (p["source_bindings"] | p["input_bindings"]).items())):
        raise ValueError("Changed ending study")
    allowed(p)
    args.output.mkdir(parents=True,exist_ok=True)
    with record_lock(args.output/"vocal-endings.lock"):
        {"score":score,"report":report}[args.stage](p,args.sha256,args.output)


if __name__=="__main__":
    main()
