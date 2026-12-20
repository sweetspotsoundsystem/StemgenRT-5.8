"""Compare fixed destination guards after replaying all earlier numerical controls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from . import bass_destination as rule, bass_destination_metrics as scores
from . import perpendicular_bass_evaluation as original, perpendicular_bass_training as fit
from . import pair_protection_evaluation as prior, rhythm_frozen as frozen, rhythm_measurements as audio
from .peer_readout_training import allowed, read, record_lock, save, sha


def historical(plan):
    record = plan["spectrum_results"]
    path = Path(record["path"])
    if (record["sha256"] != scores.RESULT or sha(path) != scores.RESULT
            or plan["input_bindings"].get(str(path)) != scores.RESULT):
        raise ValueError("Unverified spectrum comparison")
    data = read(path)
    if (data["plan_sha256"] != scores.ORIGINAL or data["physical_inputs"] != 1872
            or data["prior_controls"] != 1872 or data["outcomes"]["passing"]
            or set(data["files"]) != {f"{g}/{i:03}.json" for g,n in scores.PANELS.items() for i in range(n)}):
        raise ValueError("Unexpected control population")
    records = {}
    for rel, saved in data["files"].items():
        f = path.parent / rel
        if sha(f) != saved or plan["input_bindings"].get(str(f)) != saved:
            raise ValueError("Incorrect spectrum record")
        row = read(f)
        if (row["plan_sha256"] != scores.ORIGINAL or row["device"] != "cuda:0"
                or rel != f'{row["group"]}/{row["index"]:03}.json' or len(row["cuts"]) != 2
                or row.pop("content_sha256", None) != original.record_digest(row)):
            raise ValueError("Unmatched group, identity or device")
        records[rel] = row["cuts"]
    return records


def validate(p, path, digest):
    if (sha(path) != digest or p != read(path) or p["schema"] != scores.SCHEMA
            or p["objective"] != scores.RULE or p["seed"] != scores.SEED
            or p["score_device"] != "cuda" or p["fit_device"] is not None
            or type(p["optimizer_updates"]) is not int or p["optimizer_updates"] != 0
            or type(p["analytic_fits"]) is not int or p["analytic_fits"] != 0):
        raise ValueError("Changed destination experiment")
    allowed(p)
    previous = fit.bound(p["spectrum_plan"])
    protocol = fit.bound(p["destination_rule"])
    keys = ("held", "models", "teacher_gain", "target_source", "peers", "joint", "filter", "manifest",
            "initial_state_sha256", "training_runtime", "gpu_uuid", "vocal_stream_block_samples",
            "refine_vocal_roundoff", "warmup_samples", "train_scored_samples", "shrinkage", "seed")
    if (p["spectrum_plan"]["sha256"] != scores.ORIGINAL or previous["schema"] != scores.prior.SCHEMA
            or p["destination_rule"]["sha256"] != scores.PROTOCOL or protocol["rule"] != scores.RULE
            or protocol["new_trials_measured"] != 0 or any(p[k] != previous[k] for k in keys)
            or any(p["input_bindings"].get(k) != h for k,h in protocol["inputs"].items())
            or not set(previous["stop_files"]) <= set(p["stop_files"])
            or [prior.START, prior.END, prior.LENGTH] != scores.RULE["grid"]
            or prior.END-prior.START != rule.spectrum.LENGTH or p["refine_vocal_roundoff"] is not True):
        raise ValueError("Different inputs, joint separator or registered protocol")
    for f, signature in (p["input_bindings"] | p["source_bindings"]).items():
        if sha(f) != signature:
            raise ValueError("Changed frozen input or source")
    return historical(p)


@torch.inference_mode()
def measure(engine, media, kind, old):
    wave, truth = audio.intervention(media, kind)
    if prior.pilot.signature(wave) != old["input_sha256"]:
        raise ValueError("The physical input differs from the matched waveform")
    signal, stems = fit.render(engine, wave)
    interval = slice(prior.START, prior.END)
    x, base = signal[..., interval], stems[..., interval]

    def reference():
        allowed(engine.plan)
        fit.require_cuda(engine.plan)
        return frozen.stream_joint(engine.joint, signal)[..., interval]

    trial, evidence, choices = rule.assess(x, base, reference)
    target = truth[None, ..., interval].to(fit.DEV, torch.float64)
    row = dict(kind=kind, input_sha256=prior.pilot.signature(wave), exact_residual=True, bypass=True,
               input=audio.power(x).item(), target=audio.power(target)[0].tolist(), measurements=evidence,
               dry_low=evidence["dry_low"], bass_low=evidence["bass_low"], flags=choices, error={}, high={})
    if kind == "natural":
        power = audio.power(audio.one_second(target[..., :prior.DIAGNOSTIC_END-prior.START]))
    for name in scores.SYSTEMS:
        y = trial if choices.get(name) else base
        if (y.device != fit.DEV or not torch.equal(y[:, (0, 2)], base[:, (0, 2)])
                or not torch.equal(y[:, 3], x - ((y[:, 0] + y[:, 1]) + y[:, 2]))):
            raise ArithmeticError("Invalid source accounting")
        err = y.double() - target
        row["error"][name] = audio.power(err)[0].tolist()
        if kind == "natural":
            row["high"][name] = prior.details(err, power)[0, -1].item()
    scores.validate(kind, row, old)
    return row


def evaluate(p, digest, engine, out, expected):
    files, groups = {}, {}
    reference = p["spectrum_results"]["sha256"]
    for g, items in p["held"].items():
        folder = out/g
        folder.mkdir(exist_ok=True)
        groups[g] = []
        def load(item):
            allowed(p)
            return frozen.read_song(p, engine.tracks, item, prior.LENGTH)
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(load, items[0])
            for i, item in enumerate(items):
                fit.require_cuda(p)
                clips = pending.result()
                if i+1 < len(items):
                    pending = pool.submit(load, items[i+1])
                relative = f"{g}/{i:03}.json"
                path = out/relative
                identity = dict(plan_sha256=digest, comparison_sha256=reference, group=g, index=i, device="cuda:0")
                with record_lock(path.with_suffix(".lock")):
                    if path.exists():
                        rec = read(path)
                        if rec.pop("content_sha256", None) != original.record_digest(rec):
                            raise ValueError("Changed evaluation checkpoint")
                        if any(rec[k] != v for k, v in identity.items()) or len(rec["cuts"]) != 2:
                            raise ValueError("Wrong evaluation checkpoint")
                        for clip, cut, old in zip(clips, rec["cuts"], expected[relative], strict=True):
                            for kind in audio.KINDS:
                                wave = audio.intervention(clip, kind)[0]
                                if prior.pilot.signature(wave) != cut[kind]["input_sha256"]:
                                    raise ValueError("Restart input mismatch")
                                scores.validate(kind, cut[kind], old[kind])
                    else:
                        cuts = []
                        for clip, earlier in zip(clips, expected[relative], strict=True):
                            cuts.append({k:measure(engine, clip, k, earlier[k]) for k in audio.KINDS})
                        rec = identity | dict(cuts=cuts)
                        allowed(p)
                        save(path, rec | dict(content_sha256=original.record_digest(rec)))
                    groups[g].append(rec["cuts"])
                    files[relative] = sha(path)
                    print("Evaluated", g, i+1, len(items), flush=True)
    summary = scores.summarize(groups)
    allowed(p)
    if sha(p["spectrum_results"]["path"]) != reference:
        raise ValueError("Earlier results changed during playback")
    result = dict(plan_sha256=digest, files=files, device="cuda:0", optimizer_updates=0, analytic_fits=0,
                  comparison_sha256=reference, prior_controls=2*len(files)*len(audio.KINDS),
                  physical_inputs=2*len(files)*len(audio.KINDS), outcomes=summary, deployment_qualified=False)
    save(out/"result.json", result)
    print("Transfer destination", summary["qualifies"], "Triggers", summary["triggers"]["joint"], flush=True)


def run(path, digest, out):
    p = read(path)
    expected = validate(p, path, digest)
    fit.require_cuda(p)
    if (out/"result.json").exists():
        raise FileExistsError("Completed assessment already exists")
    frozen.configure_gpu(p)
    engine = frozen.Frozen(p)
    evaluate(p, digest, engine, out, expected)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with record_lock(args.output/"run.lock"):
        run(args.plan, args.sha256, args.output)


if __name__ == "__main__":
    main()
