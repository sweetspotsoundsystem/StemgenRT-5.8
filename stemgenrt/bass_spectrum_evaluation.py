"""Compare individual and combined low-frequency tests on frozen five-call development signals."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from . import bass_spectrum_agreement as rule, bass_spectrum_metrics as scores
from . import perpendicular_bass_evaluation as original, perpendicular_bass_training as fit
from . import pair_protection_evaluation as prior, rhythm_frozen as frozen, rhythm_measurements as audio
from .peer_readout_training import allowed, read, record_lock, save, sha


def validate(p, path, digest):
    if (sha(path) != digest or p != read(path) or p["schema"] != scores.SCHEMA
            or p["objective"] != scores.RULE or p["seed"] != scores.SEED or p["expected"] != scores.EXPECTED
            or p["score_device"] != "cuda" or p["fit_device"] is not None
            or type(p["optimizer_updates"]) is not int or p["optimizer_updates"] != 0
            or type(p["analytic_fits"]) is not int or p["analytic_fits"] != 0):
        raise ValueError("Changed spectral agreement study")
    allowed(p)
    previous = fit.bound(p["comparison_plan"])
    keys = ("held", "models", "teacher_gain", "target_source", "peers", "joint", "filter", "manifest",
            "initial_state_sha256", "training_runtime", "gpu_uuid", "vocal_stream_block_samples",
            "refine_vocal_roundoff", "warmup_samples", "train_scored_samples", "shrinkage")
    if (previous["schema"] != prior.SCHEMA or any(p[k] != previous[k] for k in keys)
            or not set(previous["stop_files"]) <= set(p["stop_files"])
            or p["refine_vocal_roundoff"] is not True or p["vocal_stream_block_samples"] != frozen.BLOCK
            or {k:len(v) for k,v in p["held"].items()} != scores.PANELS
            or len({r["artist"] for rows in p["held"].values() for r in rows}) != 104
            or any(len(r["offsets"]) != 2 for rows in p["held"].values() for r in rows)
            or prior.END - prior.START != rule.LENGTH or prior.START != scores.previous.START
            or prior.END != scores.previous.END or prior.LENGTH != scores.previous.LENGTH):
        raise ValueError("Wrong input or five-call system")
    for file, checksum in (p["input_bindings"] | p["source_bindings"]).items():
        if sha(file) != checksum:
            raise ValueError("Input or source changed")


@torch.inference_mode()
def measure(engine, media, kind, old):
    wave, truth = audio.intervention(media, kind)
    signal, stems = fit.render(engine, wave)
    interval = slice(prior.START, prior.END)
    x, base = signal[..., interval], stems[..., interval]
    target = truth[None, ..., interval].to(fit.DEV, torch.float64)
    dry, bass, flags = rule.describe(x, base)
    row = dict(kind=kind, input_sha256=prior.pilot.signature(wave), exact_residual=True, bypass=True,
               input=audio.power(x).item(), target=audio.power(target)[0].tolist(),
               dry_low=dry.item(), bass_low=bass.item(), flags={k:v.item() for k,v in flags.items()},
               error={}, high={})
    if kind == "natural":
        power = audio.power(audio.one_second(target[..., :prior.DIAGNOSTIC_END-prior.START]))

    def capture(name, y):
        if (y.device != fit.DEV or not torch.equal(y[:, (0, 2)], base[:, (0, 2)])
                or not torch.equal(y[:, 3], x - ((y[:, 0] + y[:, 1]) + y[:, 2]))):
            raise ArithmeticError("Invalid source accounting")
        err = y.double() - target
        row["error"][name] = audio.power(err)[0].tolist()
        if kind == "natural":
            row["high"][name] = prior.details(err, power)[0, -1].item()

    capture("unchanged", base)
    original.check_baseline(kind, row, old)
    for arm in rule.ARMS:
        capture(arm, rule.transfer(x, base, flags[arm], arm))
    scores.validate(kind, row)
    return row


def evaluate(p, digest, engine, out):
    expected = original.historical(p)
    files, groups = {}, {}
    reference = p["comparison_results"]["sha256"]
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
                                original.check_baseline(kind, cut[kind], old[kind])
                                scores.validate(kind, cut[kind])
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
    if sha(p["comparison_results"]["path"]) != reference:
        raise ValueError("Earlier results changed during playback")
    result = dict(plan_sha256=digest, files=files, device="cuda:0", optimizer_updates=0, analytic_fits=0,
                  comparison_sha256=reference, prior_controls=2*len(files)*len(audio.KINDS),
                  physical_inputs=2*len(files)*len(audio.KINDS), outcomes=summary, deployment_qualified=False)
    save(out/"result.json", result)
    print("Spectral agreement", summary["qualifies"], "Triggers", summary["triggers"]["both"], flush=True)


def run(path, digest, out):
    p = read(path)
    validate(p, path, digest)
    fit.require_cuda(p)
    if (out/"result.json").exists():
        raise FileExistsError("Completed assessment already exists")
    frozen.configure_gpu(p)
    engine = frozen.Frozen(p)
    evaluate(p, digest, engine, out)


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
