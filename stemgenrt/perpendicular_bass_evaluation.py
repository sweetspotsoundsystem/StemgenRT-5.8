"""Fit and audit the two paired correction models on a single authorized CUDA device."""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from . import pair_protection_evaluation as prior, perpendicular_bass as model
from . import perpendicular_bass_metrics as scores, perpendicular_bass_training as fit
from . import rhythm_frozen as frozen, rhythm_measurements as audio
from .peer_readout_training import allowed, read, record_lock, save, sha


def validate(p, path, digest):
    fit.validate(p, path, digest)
    if (p["objective"] != scores.RULE or (prior.START, prior.END, prior.LENGTH) !=
            (scores.START, scores.END, scores.LENGTH) or prior.START % model.BLOCK
            or prior.END < scores.BLOCKS * model.BLOCK or audio.BANDS[-1][0] != scores.RULE["high_band_from_hz"]):
        raise ValueError("Changed evaluation interval or criteria")
    for file, checksum in (p["input_bindings"] | p["source_bindings"]).items():
        if sha(file) != checksum:
            raise ValueError("Source or input changed")


def historical(p):
    report = fit.bound(p["comparison_results"])
    root = Path(p["comparison_results"]["path"]).parent
    names = {f"{group}/{i:03}.json" for group, n in scores.PANELS.items() for i in range(n)}
    if report["plan_sha256"] != p["comparison_plan"]["sha256"] or set(report["files"]) != names:
        raise ValueError("Wrong reference experiment")
    records = {}
    for name in sorted(names):
        path = root/name
        if sha(path) != report["files"][name]:
            raise ValueError("Changed reference scores")
        rec = read(path)
        label, index = name.split("/")
        if (rec["item"] != p["held"][label][int(index[:-5])] or rec["device"] != "cuda:0"
                or rec["panel"] != label or rec["plan_sha256"] != report["plan_sha256"]
                or len(rec["cuts"]) != 2 or any(set(c) != set(audio.KINDS) for c in rec["cuts"])):
            raise ValueError("Unmatched historical passage")
        records[name] = rec["cuts"]
    return records


def check_baseline(kind, row, old):
    if (old["input_sha256"] != row["input_sha256"] or row["input"] != old["mix_energy"]
            or row["target"] != old["target_energy"] or row["error"]["unchanged"] != old["errors"]["five"]
            or old["exact_residual"] is not True or old["vocal_bypass"] is not True
            or (kind == "natural" and row["high"]["unchanged"] != old["details"]["five"][-1])):
        raise ArithmeticError("Frozen five-call control differs from the registered recording")


def mean_strength(name, strength):
    """Summarize one excerpt without multiplying by a rounded reciprocal of 107."""
    if (name not in scores.SYSTEMS[1:] or strength.shape != (1, scores.BLOCKS)
            or strength.dtype != torch.float32):
        raise ValueError("Unexpected transfer coefficients")
    fixed = {"quarter": .25, "full": 1.}.get(name)
    if fixed is not None:
        if not (strength == fixed).all():
            raise ArithmeticError("A fixed block coefficient changed")
    elif not ((strength >= 0.) & (strength <= 1.)).all():
        raise ArithmeticError("Invalid learned block coefficient")
    # CUDA mean may multiply by 1/n, leaving even a constant one ULP low.
    # Integer multiples of one quarter sum exactly here. Divide the scalar once.
    return strength.sum(dtype=torch.float64).item() / strength.numel()


@torch.inference_mode()
def measure(engine, heads, media, kind, old):
    wave, truth = audio.intervention(media, kind)
    x, baseline = fit.render(engine, wave)
    target = truth[None, ..., scores.START:scores.END].to(fit.DEV, torch.float64)
    row = dict(kind=kind, input_sha256=prior.pilot.signature(wave), exact_residual=True, bypass=True,
               protected=True, input=audio.power(x[..., scores.START:scores.END]).item(),
               target=audio.power(target)[0].tolist(), error={}, blocks={}, high={})
    if kind == "natural":
        power = audio.power(audio.one_second(target[..., :prior.DIAGNOSTIC_END-prior.START]))

    def capture(name, y):
        d, b, v, o = y.unbind(1)
        if (not torch.isfinite(y).all() or not torch.equal(v, baseline[:, 2]) or not torch.equal(d, baseline[:, 0])
                or not torch.equal(o, x - ((d + b) + v)) or y.device != fit.DEV):
            raise ArithmeticError("Invalid corrected waveform")
        err = y[..., scores.START:scores.END].double() - target
        row["error"][name] = audio.power(err)[0].tolist()
        if kind == "natural":
            row["high"][name] = prior.details(err, power)[0, -1].item()

    capture("unchanged", baseline)
    check_baseline(kind, row, old)
    for name, strength, y, valid in model.alternatives(x, baseline, heads):
        capture(name, y)
        # Check again using a different channel reduction and the returned float32 waveforms.
        def distances(s):
            z = s[:, (1,3), :, :scores.BLOCKS*model.BLOCK].double()
            mixture = x[:, None, :, :scores.BLOCKS*model.BLOCK].double()
            def power_by_block(w):
                return w.unflatten(-1, (scores.BLOCKS, model.BLOCK)).square().sum(-1).sum(-2)
            return torch.stack((power_by_block(z), power_by_block(z - mixture)), -1)
        before, after = distances(baseline), distances(y)
        if (after > before + 2.e-13*before).any():
            raise ArithmeticError("Independent distance check failed")
        changed = model._blocks(y[:, 1] != baseline[:, 1]).any(dim=(-1,-2))
        if (changed & ~valid).any():
            raise ArithmeticError("Refused block was modified")
        row["blocks"][name] = dict(changed=int(changed.sum()), failed=int((~valid).sum()),
                                   mean=mean_strength(name, strength))
    scores.validate(kind, row)
    return row


def record_digest(record):
    data = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def evaluate(p, digest, engine, heads, out):
    expected = historical(p)
    files, groups = {}, {}
    endpoint = sha(out/"endpoint.json")
    for g, items in p["held"].items():
        folder = out/g
        folder.mkdir(exist_ok=True)
        groups[g] = []
        def load(item):
            allowed(p)
            return frozen.read_song(p, engine.tracks, item, scores.LENGTH)
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(load, items[0])
            for i, item in enumerate(items):
                fit.require_cuda(p)
                clips = pending.result()
                if i+1 < len(items):
                    pending = pool.submit(load, items[i+1])
                relative = f"{g}/{i:03}.json"
                path = out/relative
                identity = dict(plan_sha256=digest, endpoint_sha256=endpoint, group=g, index=i, device="cuda:0")
                with record_lock(path.with_suffix(".lock")):
                    if path.exists():
                        rec = read(path)
                        if rec.pop("content_sha256", None) != record_digest(rec):
                            raise ValueError("Changed evaluation checkpoint")
                        if any(rec[k] != v for k, v in identity.items()) or len(rec["cuts"]) != 2:
                            raise ValueError("Wrong evaluation checkpoint")
                        for clip, cut, old in zip(clips, rec["cuts"], expected[relative], strict=True):
                            for kind in audio.KINDS:
                                wave = audio.intervention(clip, kind)[0]
                                if prior.pilot.signature(wave) != cut[kind]["input_sha256"]:
                                    raise ValueError("Restart input mismatch")
                                check_baseline(kind, cut[kind], old[kind])
                                scores.validate(kind, cut[kind])
                    else:
                        cuts = []
                        for clip, earlier in zip(clips, expected[relative], strict=True):
                            cuts.append({k:measure(engine, heads, clip, k, earlier[k]) for k in audio.KINDS})
                        rec = identity | dict(cuts=cuts)
                        allowed(p)
                        save(path, rec | dict(content_sha256=record_digest(rec)))
                    groups[g].append(rec["cuts"])
                    files[relative] = sha(path)
                    print("Evaluated", g, i+1, len(items), flush=True)
    summary = scores.summarize(groups)
    allowed(p)
    if sha(out/"endpoint.json") != endpoint:
        raise ValueError("Endpoint changed during evaluation")
    report = dict(plan_sha256=digest, files=files, device="cuda:0", optimizer_updates=len(p["order"]),
                  checkpoint_sha256=sha(out/"current.pt"), endpoint_sha256=endpoint, replay_sha256=sha(out/"replay.json"),
                  prior_controls=2*len(files)*len(audio.KINDS), physical_inputs=2*len(files)*len(audio.KINDS),
                  training_inputs=len(p["schedule"])*len(fit.KINDS), outcomes=summary)
    save(out/"result.json", report)
    print("Primary", summary["qualifies"], "Added value", summary["added_value"], flush=True)


def run(path, digest, out):
    p = read(path)
    validate(p, path, digest)
    fit.require_cuda(p)
    frozen.configure_gpu(p)
    engine = frozen.Frozen(p)
    if (out/"result.json").exists():
        raise FileExistsError("Refusing to overwrite completed results")
    if not (out/"endpoint.json").exists():
        fit.train(p, digest, out, engine)
    heads = fit.deploy(p, digest, out, fit.DEV)
    evaluate(p, digest, engine, heads, out)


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
