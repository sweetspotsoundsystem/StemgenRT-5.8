"""Compare the two Vocal gate interventions on physical transitions and unedited recordings."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path

import torch

from . import checkpoint, drum_conditioned_bass as streaming, recurrent_history as history
from . import rhythm_frozen, rhythm_measurements as metrics, vocal_gate_data as corpus
from . import vocal_gates as gates, vocal_gate_training as training
from .peer_readout_training import allowed, read, save, record_lock, sha

BRANCHES = ("base", *gates.ARMS)
PAIRS = (("ordinary", "base"), ("paired", "base"), ("paired", "ordinary"))
INTERVALS = dict(first=(0,), primary=(0,1), later=(2,), total=(0,1,2))
ROLES = ("vocals", "other")
GUARDS = corpus.TESTS[1:]


def load_models(p, digest, out):
    parent = training.parent_model(p, "cuda:0")
    system = {"base": parent}
    for name in ("drums", "bass"):
        ref = p["models"][name]
        system[name] = checkpoint.load_model(ref["path"], expected_sha256=ref["sha256"], role="ema", device="cuda")
    for arm in gates.ARMS:
        system[arm] = training.deploy(p, digest, out, arm, parent)
    for net in system.values():
        if net.training or any(x.requires_grad or not x.is_cuda for x in net.parameters()):
            raise RuntimeError("Evaluation requires frozen CUDA parameters")
    return system


@torch.inference_mode()
def observation(system, media, kind):
    wave, v, o = corpus.example(media, kind)
    crop = slice(corpus.START, corpus.END)
    x = wave[None]
    if x.shape != (1, 2, corpus.LENGTH) or not x.is_cuda:
        raise ValueError("Incorrect physical input")
    def render(key):
        value = streaming.stream(system[key], x, "cuda", block=rhythm_frozen.BLOCK)
        return value[0,:,crop].cuda()

    fixed = render("drums")+render("bass")
    y = wave[:,crop]
    err = {}
    for name in BRANCHES:
        vocal = render(name)
        other = y-(fixed+vocal)
        err[name] = dict(vocals=history.levels(vocal.double()-v[:,crop].double()),
                         other=history.levels(other.double()-o[:,crop].double()))
    return dict(input_sha256=history.hash_audio(wave), dry=history.levels(y),
                truth=dict(vocals=history.levels(v[:,crop]), other=history.levels(o[:,crop])), errors=err)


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
    endpoint = sha(out/"endpoint.json")
    for domain, rows in p["held"].items():
        for i, entry in enumerate(rows):
            key = dict(plan_sha256=digest, entry=entry, panel=domain,
                       endpoint_sha256=endpoint, device="cuda:0")
            yield out/domain/f"{i:03}.json", key


def score(p, digest, out):
    rhythm_frozen.configure_gpu(p)
    database = training.tracks(p)
    nets = load_models(p, digest, out)
    todo = []
    for path, key in roster(p, digest, out):
        if path.exists():
            validate(read(path), key, final=True)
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
            temp.replace(path)
            print(key["panel"], int(path.stem)+1, len(row["views"]), flush=True)


def effect(row, kind, role, section, now, prior):
    if kind not in row["views"]:
        return None
    result = row["views"][kind]
    def energy(values):
        return math.fsum(values[j] for j in INTERVALS[section])
    mix = energy(result["dry"])
    silent = kind == role+"_absent" or (kind == "stop" and role == "vocals")
    if mix <= 1.e-8 or (not silent and energy(result["truth"][role]) < mix*1.e-5):
        return None
    before, after = (energy(result["errors"][k][role])+1.e-8*mix for k in (prior, now))
    return 10.*math.log10(before/after)


def measures():
    for role in ROLES:
        yield "natural",role,"total"
        for kind in GUARDS:
            if kind.startswith(role+"_"):
                yield kind,role,"total"
        for event in corpus.EVENTS:
            for section in INTERVALS:
                yield event,role,section


def tag(kind, role, section):
    if kind in GUARDS:
        return kind
    return f"{kind}_{role}_{section}"


def decisions(table, control):
    def positive(t, minimum):
        return t["n"] >= 16 and t["mean"] is not None and t["mean"] >= minimum and t["lower"] > 0
    def floor(t, threshold):
        return t["n"] >= 16 and t["mean"] is not None and t["mean"] >= threshold
    stop = "stop_vocals_primary"
    return dict(less_spill=positive(table[stop], .5), exceeds_control=positive(control[stop], .25),
                stable_continuation=all(floor(table["quiet_"+s+"_primary"], 0.) for s in ROLES),
                stable_mix=all(floor(table["natural_"+s+"_total"], 0.) for s in ROLES),
                stable_residual=floor(table["stop_other_primary"], 0.),
                physical=all(floor(table[k], -.10) and table[k]["worst"] >= -1. for k in GUARDS))


def report(p, digest, out):
    records = {d:[] for d in p["held"]}
    files = {}
    for path,key in roster(p, digest, out):
        row = read(path)
        validate(row, key, final=True)
        files[str(path.relative_to(out))] = sha(path)
        records[key["panel"]].append(row)
    panels, verdict = {}, {}
    for panel, rows in records.items():
        groups = [r["entry"]["item"]["root"] for r in rows]
        tables = {}
        for now, prior in PAIRS:
            tab = {}
            for kind, role, section in measures():
                values = [effect(r,kind,role,section,now,prior) for r in rows]
                tab[tag(kind,role,section)] = metrics.stats(values, groups)
            tables[now+"_vs_"+prior] = tab
        panels[panel] = tables
        verdict[panel] = decisions(tables["paired_vs_base"], tables["paired_vs_ordinary"])
    passed = all(all(x.values()) for x in verdict.values())
    save(out/"result.json", dict(plan_sha256=digest, endpoint_sha256=sha(out/"endpoint.json"), files=files,
          optimizer_updates=p["optimizer_updates"], panels=panels, verdict=verdict, lead=passed,
          deployment_qualified=False))
    print("Vocal gate comparison", passed, verdict, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("train","score","report"))
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    p = read(args.plan)
    training.check_plan(p, args.plan, args.sha256)
    args.output.mkdir(parents=True, exist_ok=True)
    with record_lock(args.output/"vocal-gates.lock"):
        {"train":training.train, "score":score, "report":report}[args.stage](p, args.sha256, args.output)


if __name__ == "__main__":
    main()
