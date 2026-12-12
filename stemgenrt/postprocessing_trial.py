"""Compare postprocessing replay against the verified four-stream CUDA implementation."""
import math
from pathlib import Path
import statistics


from . import complete_block_replay as fast
from . import offline_replay_evaluation as trial
from .peer_readout_training import allowed, read, save, sha
from .rhythm_frozen import configure_gpu

METHODS = ("four", fast.KEY)
MINIMUM = 1.10
REQUIRED_WINS = 4


def protocol():
    return dict(methods=list(METHODS), speedup=MINIMUM, minimum_wins=REQUIRED_WINS,
                probes=[list(row) for row in trial.PROBES], repeats=[list(row) for row in trial.REPLAYS],
                complete_channels=40*len(trial.REPLAYS), optimizer_updates=0)


def decision(seconds):
    if (set(seconds) != set(METHODS) or any(len(v) != len(trial.PROBES) for v in seconds.values())
            or not all(math.isfinite(s) and s > 0 for row in seconds.values() for s in row)):
        raise ValueError("Incomplete postprocessing timings")
    ratios = [a/b for a, b in zip(seconds["four"], seconds[fast.KEY], strict=True)]
    med = statistics.median(ratios)
    wins = sum(x > 1. for x in ratios)
    method = fast.KEY if med >= MINIMUM and wins >= REQUIRED_WINS else "four"
    return dict(method=method, median=med, wins=wins, ratios=ratios)


def check_counts(post):
    if (post["voice"] < 2 or post["measurements"] < 2 or post["voice_checked"] != 2
            or post["measurements_checked"] != 2 or post["voice_tail"] < 1
            or post["measurement_tail"] < 1):
        raise ValueError("Incomplete graph and partial block comparisons")


def proof_summary(p, prior, digest, folder):
    previous = read(Path(p["replay"]["evidence"]) / "timing.json")
    if p["objective"]["postprocessing"] != protocol():
        raise ValueError("Changed timing threshold or input selection")
    item = folder / "timing.json"
    recorded = read(item)
    files = {item.name: sha(item)}
    if (recorded["plan_sha256"] != digest or recorded["device"] != "cuda:0"
            or recorded["optimizer_updates"] or len(recorded["cases"]) != len(trial.PROBES)):
        raise ValueError("Changed timing identity")
    for mode in METHODS:
        fast.baseline.matching(recorded["warmup"][mode], previous["warmup"]["eager"])
    times = {k: [] for k in METHODS}
    for i, case in enumerate(recorded["cases"]):
        control = previous["examples"][str(i)]["result"]["eager"]
        if (case["case"] != list(trial.PROBES[i]) or case["order"] != list(METHODS[::1 if i%2 == 0 else -1])
                or set(case["results"]) != set(METHODS) or set(case["seconds"]) != set(METHODS)):
            raise ValueError("Changed probe order or coverage")
        for mode in METHODS:
            fast.baseline.matching(case["results"][mode], control)
            times[mode].append(case["seconds"][mode])
    selection = decision(times)
    if selection != recorded["selection"]:
        raise ValueError("Changed postprocessing timing decision")
    check_counts(recorded["counters"])
    rows = trial.REPLAYS if selection["method"] == fast.KEY else ()
    seconds = 0.
    frames = 0
    for j, (index, kind) in enumerate(rows):
        f = folder / f"whole-{j:02}.json"
        row = read(f)
        expected = trial.historical(prior, index)["views"][kind]
        control = trial.anchor(prior, "studio", index)["waveform_sha256"] if kind == "natural" else None
        if (row["plan_sha256"] != digest or row["recording"] != index or row["kind"] != kind
                or row["verified_stereo"] != control or row["method"] != fast.KEY
                or row["device"] != "cuda:0" or row["timing_sha256"] != files[item.name]
                or not math.isfinite(row["seconds"]) or row["seconds"] <= 0):
            raise ValueError("Incorrect confirmation input")
        fast.baseline.matching(row["stats"], expected)
        check_counts(row["counters"])
        seconds += row["seconds"]
        frames += expected["frames"]
        files[f.name] = sha(f)
    return dict(plan_sha256=digest, prior_sha256=p["replay"]["sha256"], files=files,
                selection=selection, complete_views=len(rows), complete_channels=40*len(rows),
                comparison_seconds=seconds, frames=frames, optimizer_updates=0)


def measure(p, prior, digest, folder):
    """Warm both methods, alternate order, then check all earlier full waveform hashes."""
    if p["objective"]["postprocessing"] != protocol():
        raise ValueError("Unregistered timing comparison")
    configure_gpu(p)
    folder.mkdir(exist_ok=True, parents=True)
    renderer = trial.full.direction.Renderer(prior)
    weights = trial.full.load_weights(prior)
    engine = fast.Engine(renderer)
    timing = folder / "timing.json"
    if not timing.exists():
        previous = read(Path(p["replay"]["evidence"]) / "timing.json")
        wave, refs = trial.sample(prior, 0, renderer)
        n = 4 * fast.BLOCK + 43
        warm = {}
        for key in METHODS:
            allowed(p)
            engine.choose(key)
            result, _ = engine.timed(wave[:, :n].contiguous(), [a[:, :n].contiguous() for a in refs], weights)
            fast.baseline.matching(result, previous["warmup"]["eager"])
            warm[key] = result
            print("Matched warmup", key, flush=True)
        check_counts(engine.post_counts())
        times = {k: [] for k in METHODS}
        examples = []
        for i, case in enumerate(trial.PROBES):
            wave, refs = trial.sample(prior, i, renderer)
            order = list(METHODS[::1 if i%2 == 0 else -1])
            rows, seconds = {}, {}
            for key in order:
                allowed(p)
                engine.choose(key)
                out, elapsed = engine.timed(wave, refs, weights)
                fast.baseline.matching(out, previous["examples"][str(i)]["result"]["eager"])
                rows[key], seconds[key] = out, elapsed
                times[key].append(elapsed)
            examples.append(dict(case=list(case), order=order, results=rows, seconds=seconds))
            print("Exact", i, seconds, flush=True)
        save(timing, dict(plan_sha256=digest, device="cuda:0", warmup=warm, cases=examples,
             counters=engine.post_counts(), selection=decision(times), optimizer_updates=0))
    result = read(timing)
    selection = decision({k: [c["seconds"][k] for c in result["cases"]] for k in METHODS})
    if result["plan_sha256"] != digest or result["selection"] != selection:
        raise ValueError("Invalid recovered timings")
    print("Decision", selection, flush=True)
    if selection["method"] == fast.KEY:
        engine.choose(fast.KEY)
        tracks = {}
        for j, (index, kind) in enumerate(trial.REPLAYS):
            allowed(p)
            path = folder / f"whole-{j:02}.json"
            if path.exists():
                continue
            control = trial.historical(prior, index)
            if index not in tracks:
                tracks[index] = trial.full.material(prior, "studio", control["item"], renderer)
            wave, truth = trial.full.physical(tracks[index], kind)
            expected = trial.anchor(prior, "studio", index)["waveform_sha256"] if kind == "natural" else None
            stats, seconds = engine.timed(wave, truth, weights, expected=expected)
            fast.baseline.matching(stats, control["views"][kind])
            save(path, dict(plan_sha256=digest, timing_sha256=sha(timing), recording=index,
                 kind=kind, method=fast.KEY, device="cuda:0", verified_stereo=expected,
                 stats=stats, seconds=seconds, counters=engine.post_counts()))
            print("Exact recording", index, kind, round(seconds, 3), flush=True)
    data = proof_summary(p, prior, digest, folder)
    save(folder / "result.json", data)
    print("Complete", data["complete_channels"], "channel comparisons", flush=True)


def approval(p, prior, digest, folder, verified, expected):
    """A second verifier must tie this exact comparison to the selected implementation."""
    result = folder / "result.json"
    proof = read(verified)
    if (not expected or sha(verified) != expected or proof["plan_sha256"] != digest
            or proof["result_sha256"] != sha(result) or proof["optimizer_updates"]
            or proof["verifier_sha256"] != p["input_bindings"][p["objective"]["time_verifier"]]):
        raise ValueError("Missing or changed postprocessing proof")
    decision_record = read(result)
    if (decision_record != proof_summary(p, prior, digest, folder)
            or decision_record["selection"]["method"] != proof["selected"]
            or decision_record["complete_channels"] != proof["channels"]):
        raise ValueError("Unapproved postprocessing method")
    return proof["selected"]
