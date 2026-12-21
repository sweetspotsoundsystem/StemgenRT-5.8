"""Evaluate fixed Drums + Bass disagreement and Vocal input controls on matching streams."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path

import torch

from . import rhythm_frozen as frozen, rhythm_measurements as score, rhythm_sum as rhythm
from .peer_readout_training import allowed, read, record_lock, save, sha


def verify_plan(path, digest):
    plan = read(path)
    if (sha(path) != digest or plan["schema"] != score.SCHEMA or plan["seed"] != score.SEED
            or plan["optimizer_updates"] or plan["score_device"] != "cuda"
            or plan["fit_device"] is not None or plan["batch_size"] != 1):
        raise ValueError("Invalid fixed inference plan")
    rule = plan["objective"]
    if (rule["start"] != score.START or rule["input_frames"] != score.LENGTH
            or rule["seconds"] * rhythm.SR != score.END-score.START
            or tuple(rule["parents"]) != score.PARENTS or tuple(rule["guard_views"]) != score.KINDS[1:]
            or rule["filters"]["bass_correction_pole_hz"] != 250):
        raise ValueError("Changed rhythm comparison rule")
    for f, h in (plan["source_bindings"] | plan["input_bindings"]).items():
        if sha(f) != h:
            raise ValueError("Changed experiment file " + f)
    allowed(plan)
    return plan


def signature(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


@torch.inference_mode()
def measure(engine, media, kind):
    """Exactly one physical input, including the warm-up. Do not batch the full calls."""
    x, truth = score.intervention(media, kind)
    mix, ref = x[None].cuda(), truth[None].cuda()
    if mix.shape != (1, 2, score.LENGTH) or ref.shape != (1, 4, 2, score.LENGTH):
        raise ValueError("Unexpected physical input geometry")
    three, five, joint = engine.render(mix)
    natural = kind == "natural"
    record = dict(mix_energy=score.sum_energy(mix).item(), target_energy=score.sum_energy(ref)[0].tolist(),
                  errors={}, input_sha256=signature(mix), exact_residual=True, vocal_bypass=True)
    if natural:
        power = score.power(score.one_second(ref[..., score.START:score.END]))
        counts = (power > 2*rhythm.SR*1e-5).sum(-1)
        record.update(details={}, active=counts[0].tolist(), total_windows=power.size(-1),
                      controls_sha256=dict(three=signature(three), five=signature(five), joint=signature(joint)))
    metrics = {}
    def add(name, y):
        d, b, v, other = y.unbind(1)
        if not torch.equal(other, mix - ((d + b) + v)) or not torch.isfinite(y).all():
            raise ArithmeticError("Lost physical residual or finite output")
        e = y.double() - ref.double()
        row = score.sum_energy(e)
        if natural:
            row = torch.cat((row, score.details(e, power)), 1)
        metrics[name] = row[0]

    for parent, base in zip(score.PARENTS, (three, five), strict=True):
        add(parent, base)
        for arm, y in rhythm.predictions(mix, base, joint):
            if arm != "full" and not torch.equal(y[:, 2], base[:, 2]):
                raise ArithmeticError("Changed bypassed Vocals")
            add(parent+"_"+arm, y)
    for arm, y in engine.vocal_controls(mix, three, joint, ref):
        if not torch.equal(y[:, :2], three[:, :2]):
            raise ArithmeticError("Changed frozen rhythm on the Vocal diagnostic")
        add(arm, y)
    scores = torch.stack(list(metrics.values()))
    if not torch.isfinite(scores).all():
        raise ArithmeticError("Nonfinite error energy")
    for name, row in zip(metrics, scores.cpu().tolist(), strict=True):
        record["errors"][name] = row[:4]
        if natural:
            record["details"][name] = row[4:]
    return record


def pool(cuts):
    """Merge additive statistics before conversion to dB."""
    out = {}
    def combine(rows):
        return [sum(v) for v in zip(*rows, strict=True)]
    for kind in score.KINDS:
        items = [cut[kind] for cut in cuts]
        if not all(v["exact_residual"] and v["vocal_bypass"] for v in items):
            raise ValueError("Missing source guarantees")
        row = dict(mix_energy=sum(v["mix_energy"] for v in items),
                   target_energy=combine([v["target_energy"] for v in items]))
        for label in (("errors", "details") if kind == "natural" else ("errors",)):
            row[label] = {k:combine([v[label][k] for v in items]) for k in items[0][label]}
        if kind == "natural":
            row.update(active=combine([v["active"] for v in items]),
                       total_windows=sum(v["total_windows"] for v in items))
        out[kind] = row
    return out


def recover(path, identity):
    row = read(path)
    if any(row[k] != v for k, v in identity.items()):
        raise ValueError("Mismatched recovered physical artist")
    for cut in row["cuts"]:
        if not set(cut).issubset(score.KINDS):
            raise ValueError("Unexpected physical input")
    return row["cuts"]


def evaluate(plan, digest, root):
    frozen.configure_gpu(plan)
    engine = frozen.Frozen(plan)
    waiting = []
    for panel, artists in plan["held"].items():
        for i, item in enumerate(artists):
            identity = dict(item=item, panel=panel, plan_sha256=digest, device="cuda:0")
            path = root/panel/f"{i:03}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                if not all(set(x) == set(score.KINDS) for x in recover(path, identity)):
                    raise ValueError("Incomplete finished artist")
            else:
                waiting.append((path, identity))
    if not waiting:
        return
    def load(j):
        allowed(plan)
        return frozen.read_song(plan, engine.tracks, waiting[j][1]["item"])
    with ThreadPoolExecutor(max_workers=1) as decoder:
        future = decoder.submit(load, 0)
        for j, (path, identity) in enumerate(waiting):
            allowed(plan)
            media = future.result()
            if j+1 < len(waiting):
                future = decoder.submit(load, j+1)
            part = path.with_suffix(".partial")
            saved = recover(part, identity) if part.is_file() else [{} for _ in media]
            for cut, row in zip(media, saved, strict=True):
                for kind in score.KINDS:
                    allowed(plan)
                    wave, _ = score.intervention(cut, kind)
                    if kind in row:
                        if signature(wave) != row[kind]["input_sha256"]:
                            raise ValueError("Changed recovered physical audio")
                        continue
                    row[kind] = measure(engine, cut, kind)
                    save(part, identity | dict(cuts=saved))
            pool(saved)
            part.replace(path)
            print(identity["panel"], int(path.stem)+1, "complete", sha(path), flush=True)


def report(plan, digest, root):
    results, files = {}, {}
    for panel, artists in plan["held"].items():
        rows = []
        for i, item in enumerate(artists):
            path = root/panel/f"{i:03}.json"
            cuts = recover(path, dict(item=item, panel=panel, plan_sha256=digest, device="cuda:0"))
            if len(cuts) != 2 or any(set(x) != set(score.KINDS) for x in cuts):
                raise ValueError("Incomplete registered artist")
            files[f"{panel}/{path.name}"] = sha(path)
            rows.append(dict(item=item, views=pool(cuts)))
        pairs = [(base+"_"+arm, base) for base in score.PARENTS for arm in rhythm.CONTROLS]
        pairs += [(base+"_sum", base+"_average") for base in score.PARENTS]
        pairs += [(arm, "three") for arm in score.VOCAL] + [("guide", "level_control"), ("five", "three")]
        results[panel] = {a+"_vs_"+b:score.compare(rows, a, b) for a, b in pairs}
    passes = {k:all(score.screen(v[k+"_sum_vs_"+k]) for v in results.values()) for k in score.PARENTS}
    def positive(stat, threshold=0):
        return stat["mean"] is not None and stat["mean"] > threshold
    passes["guide"] = all(positive(v["guide_vs_three"]["four_stems"])
                          and positive(v["guide_vs_three"]["vocals"], .05 - 1.e-12)
                          and v["guide_vs_three"]["vocals"]["lower"] > 0
                          and positive(v["guide_vs_level_control"]["vocals"]) for v in results.values())
    save(root/"result.json", dict(plan_sha256=digest, panels=results, files=files,
                                  ordinary_screen=passes, optimizer_updates=0, deployment_qualified=False))
    print("Ordinary input screens", passes, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("score", "report"))
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    plan = verify_plan(args.plan, args.sha256)
    with record_lock(args.output/"pilot.lock"):
        (evaluate if args.stage == "score" else report)(plan, args.sha256, args.output)


if __name__ == "__main__":
    main()
