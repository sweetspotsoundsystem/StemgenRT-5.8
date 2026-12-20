"""Does a causal release rule help after a Vocal stops without suppressing quiet singing?"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path

import torch

from . import drum_conditioned_bass as streaming, recurrent_history as history
from . import rhythm_frozen, rhythm_measurements as metrics, vocal_gate_data as corpus
from . import vocal_gate_training as training, vocal_gate_evaluation as previous, vocal_release as release
from .peer_readout_training import allowed, read, save, record_lock, sha

SCHEMA = "protected-vocal-release-v1"
SEED = 2026121210
BRANCHES = (*previous.BRANCHES,*release.OPTIONS)
TARGETS = ("paired_full","paired_drop","level_drop","half_drop")
CONTROL = dict(ordinary_full="base",paired_full="ordinary_full",ordinary_drop="base",
               paired_drop="ordinary_drop",level_drop="ordinary_drop",half_drop="ordinary_drop")
PAIRS = (*previous.PAIRS,*((k,"base") for k in release.OPTIONS),*((k,CONTROL[k]) for k in TARGETS),
         ("paired_drop","paired_full"),("paired_drop","half_drop"),("paired_drop","level_drop"))
ROLES = previous.ROLES
COUNT = 4*math.ceil(corpus.END/release.HOP)


def prior_study(p):
    path = Path(p["prior_plan"])
    old,dp = read(path),sha(path)
    training.check_plan(old,path,dp)
    if (dp!=p["objective"]["training_sha256"] or old["held"]!=p["held"]
            or old["models"]!=p["models"] or old["manifest"]!=p["manifest"]):
        raise ValueError("Changed original training data or endpoint")
    return old,dp,path.parent/"records"


def certify(mix, fixed, base, pair):
    """Independent per-hop check of the two distances on both returned signals."""
    if (mix.size(-1)!=corpus.END or not torch.equal(mix-(fixed+pair[:,0]),pair[:,1])
            or not torch.isfinite(pair).all()):
        raise ArithmeticError("Invalid physical output")
    def blocks(t):
        x = torch.nn.functional.pad(t,(0,-corpus.END%128))
        return x.double().unflatten(-1,(-1,128))
    x = blocks(mix[:,None])
    a,b = blocks(base),blocks(pair)
    if (not torch.equal(a[...,0],b[...,0]) or not torch.equal(a[...,127],b[...,127])
            or not torch.equal(pair[...,-1],base[...,-1])):
        raise ArithmeticError("Changed a physical end sample")
    changed = (a!=b).any(-1).any(-2)
    for v in (0.,x):
        old,new = ((signal-v).square().sum(-1).sum(-2) for signal in (a,b))
        if not ((new<=old) & (~changed | (new <= old*(1.-2.**-38)))).all():
            raise ArithmeticError("A rounded Voice or Other output escaped a bound")
    return COUNT


@torch.inference_mode()
def observation(system, media, kind):
    wave, v, o = corpus.example(media,kind)
    crop = slice(corpus.START,corpus.END)
    x = wave[None]
    if x.shape!=(1,2,corpus.LENGTH) or not x.is_cuda:
        raise ValueError("Incorrect physical input")
    def render(name):
        return streaming.stream(system[name],x,"cuda",block=rhythm_frozen.BLOCK)[...,:corpus.END].cuda()

    fixed = render("drums")+render("bass")
    y = x[...,:corpus.END]
    voices = {k:render(k) for k in previous.BRANCHES}
    pairs = {k:torch.stack((s,y-(fixed+s)),1) for k,s in voices.items()}
    weight,_ = release.detect(y,voices["base"])
    raw = []
    for k in release.OPTIONS:
        second = None if k=="half_drop" else voices["ordinary" if k.startswith("ordinary") else "paired"]
        raw.append(release.proposal(voices["base"],second,weight,k))
    n = len(raw)
    final = release.protect(*(s.repeat(n,1,1) for s in (y,fixed,voices["base"])),torch.cat(raw))
    pairs.update(zip(release.OPTIONS,final.split(1),strict=True))
    err,proof = {},{}
    for name,pair in pairs.items():
        if name in release.OPTIONS:
            proof[name] = certify(y,fixed,pairs["base"],pair)
        vocal,other = pair[0,...,crop].unbind(0)
        err[name] = dict(vocals=history.levels(vocal.double()-v[:,crop].double()),
                         other=history.levels(other.double()-o[:,crop].double()))
    return dict(input_sha256=history.hash_audio(wave),dry=history.levels(wave[:,crop]),
                truth=dict(vocals=history.levels(v[:,crop]),other=history.levels(o[:,crop])),errors=err,
                certificates=proof,exact_residual=True,unchanged_rhythm=True,
                mean_gate=float(weight[:,corpus.START//128:].mean()))


def replay(row,source):
    if row["entry"]!=source["entry"] or set(row["views"])!=set(source["views"]):
        raise ValueError("The fixed intervention panel changed")
    for kind,record in row["views"].items():
        prior = source["views"][kind]
        if (any(record[k]!=prior[k] for k in ("input_sha256","dry","truth")) or
                any(record["errors"][k]!=prior["errors"][k] for k in previous.BRANCHES)):
            raise ArithmeticError("The original Vocal comparison changed")


def validate(row, key, *, final):
    if any(row[k] != v for k,v in key.items()):
        raise ValueError("Assessment identity mismatch")
    expected = set(corpus.TESTS)
    if row["entry"]["event"]:
        expected.update(corpus.EVENTS)
    found = set(row["views"])
    if not found <= expected or (final and found != expected):
        raise ValueError("Changed assessment conditions")
    for kind, record in row["views"].items():
        if (not record["exact_residual"] or not record["unchanged_rhythm"] or not 0<=record["mean_gate"]<=1
                or record["certificates"]!={k:COUNT for k in release.OPTIONS}):
            raise ValueError("Missing physical proof or detector value")
        if (len(record["input_sha256"]) != 64 or set(record["errors"]) != set(BRANCHES)
                or set(record["truth"]) != set(ROLES)
                or any(set(t) != set(ROLES) for t in record["errors"].values())):
            raise ValueError("Missing arm or signal")
        for values in (record["dry"], *record["truth"].values(),
                       *(arr for s in record["errors"].values() for arr in s.values())):
            if len(values) != 3 or not all(math.isfinite(z) and z >= 0 for z in values):
                raise ArithmeticError("Invalid interval energy")
        if kind in ("stop", "vocals_absent", "other_solo") and any(record["truth"]["vocals"]):
            raise ArithmeticError("Unexpected Vocal reference")
        if kind in ("vocals_solo", "other_absent") and any(record["truth"]["other"]):
            raise ArithmeticError("Unexpected Other reference")


def roster(p, digest, out):
    endpoint = sha(Path(p["prior_plan"]).parent/"records/endpoint.json")
    for domain, rows in p["held"].items():
        for i, entry in enumerate(rows):
            key = dict(plan_sha256=digest, entry=entry, panel=domain,
                       endpoint_sha256=endpoint, device="cuda:0")
            yield out/domain/f"{i:03}.json", key


def score(p, digest, out):
    rhythm_frozen.configure_gpu(p)
    database = training.tracks(p)
    old,dp,records = prior_study(p)
    nets = previous.load_models(old,dp,records)
    todo = []
    for path, key in roster(p, digest, out):
        if path.exists():
            validate(read(path), key, final=True)
            replay(read(path),read(records/path.relative_to(out)))
        else:
            todo.append((path,key))
    if not todo:
        return

    def decode(i):
        allowed(p)
        entry = todo[i][1]["entry"]
        offsets = [entry["ordinary"]]
        if entry["event"] and entry["event"]["offset"] not in offsets:
            offsets.append(entry["event"]["offset"])
        item = entry["item"] | dict(offsets=offsets)
        return dict(zip(offsets,rhythm_frozen.read_song(p, database, item, corpus.LENGTH), strict=True))

    with ThreadPoolExecutor(max_workers=1) as pool:
        waiting = pool.submit(decode, 0)
        for i,(path,key) in enumerate(todo):
            allowed(p)
            path.parent.mkdir(exist_ok=True)
            waves = waiting.result()
            if i+1 < len(todo):
                waiting = pool.submit(decode,i+1)
            temp = path.with_suffix(".partial")
            row = read(temp) if temp.exists() else key | dict(views={})
            validate(row, key, final=False)
            entry = key["entry"]
            cuts = [(entry["ordinary"], corpus.TESTS)]
            event = entry["event"]
            if event:
                if corpus.history.active(waves[event["offset"]], "vocals") != event["levels"]:
                    raise ArithmeticError("Changed event reference")
                cuts.append((event["offset"], corpus.EVENTS))
            for at, kinds in cuts:
                media = {k:v.cuda() for k,v in waves[at].items()}
                for kind in kinds:
                    allowed(p)
                    if kind in row["views"]:
                        if history.hash_audio(corpus.example(media,kind)[0]) != row["views"][kind]["input_sha256"]:
                            raise ArithmeticError("Changed recovered audio")
                        continue
                    row["views"][kind] = observation(nets, media, kind)
                    validate(row, key, final=False)
                    save(temp, row)
            validate(row, key, final=True)
            replay(row,read(records/path.relative_to(out)))
            temp.replace(path)
            print(key["panel"], int(path.stem)+1, len(row["views"]), flush=True)


def decisions(table, control):
    result = previous.decisions(table,control)
    result["physical"] = all(table[k]["n"]>=16 and table[k]["mean"] is not None and
                             table[k]["worst"]>=-1.e-9 for k in previous.GUARDS)
    return result


def report(p, digest, out):
    records = {d:[] for d in p["held"]}
    _,_,prior_records = prior_study(p)
    inputs = 0
    files = {}
    for path,key in roster(p, digest, out):
        row = read(path)
        validate(row, key, final=True)
        replay(row,read(prior_records/path.relative_to(out)))
        inputs += len(row["views"])
        files[str(path.relative_to(out))] = sha(path)
        records[key["panel"]].append(row)
    panels, verdict = {}, {}
    for panel, rows in records.items():
        groups = [r["entry"]["item"]["root"] for r in rows]
        tables = {}
        for now, prior in PAIRS:
            tab = {}
            for kind, role, section in previous.measures():
                values = [previous.effect(r,kind,role,section,now,prior) for r in rows]
                tab[previous.tag(kind,role,section)] = metrics.stats(values, groups)
            tables[now+"_vs_"+prior] = tab
        panels[panel] = tables
        verdict[panel] = {k:decisions(tables[k+"_vs_base"],tables[k+"_vs_"+CONTROL[k]]) for k in TARGETS}
    if inputs!=728 or len(files)!=104 or set(verdict)!={"studio","commercial"}:
        raise ValueError("Missing physical replays")
    leads = {k:all(all(v[k].values()) for v in verdict.values()) for k in TARGETS}
    save(out/"result.json",dict(plan_sha256=digest,endpoint_sha256=sha(prior_records/"endpoint.json"),files=files,
        optimizer_updates=0,panels=panels,verdict=verdict,leads=leads,reproduced=inputs,
        certificates=inputs*COUNT*len(release.OPTIONS),deployment_qualified=False))
    print("Protected Vocal comparisons",leads,flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("score","report"))
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    p = read(args.plan)
    cfg = p["objective"]
    if (sha(args.plan)!=args.sha256 or p["schema"]!=SCHEMA or p["seed"]!=SEED or p["fit_device"] is not None
            or p["score_device"]!="cuda" or p["optimizer_updates"] or p["batch_size"]!=1
            or tuple(cfg["arms"])!=release.OPTIONS or cfg["control"]!=CONTROL or cfg["detector"]!=release.DETECTOR
            or [corpus.LENGTH,corpus.START,corpus.END]!=cfg["geometry"]
            or any(sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Unregistered Vocal release comparison")
    allowed(p)
    args.output.mkdir(parents=True, exist_ok=True)
    with record_lock(args.output/"vocal-release.lock"):
        {"score":score, "report":report}[args.stage](p, args.sha256, args.output)


if __name__ == "__main__":
    main()
