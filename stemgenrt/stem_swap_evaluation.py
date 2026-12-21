"""Evaluate crossed Bass and Drums passages with the fixed 5.8 ms streaming specialists."""
import argparse
from pathlib import Path
import os

import numpy as np
import torch

from . import data, fader_null, stem_swap as swap
from .joint_residual_training import check_track, read_audio
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, record_lock, save, sha
from .stem_swap_report import direction, summarize
from .vocal_symmetry_training import systems


def offsets(track, warm, scored):
    """Select one active six-second passage inside each of eight disjoint time bins."""
    samples = warm + scored
    bounds = np.linspace(0, track.effective_frames // swap.HOP, 9, dtype=int) * swap.HOP
    chosen = []
    for start, stop in zip(bounds[:-1], bounds[1:], strict=True):
        slack = (int(stop - start) - samples) // swap.HOP
        if slack < 0:
            raise ValueError("Recording is too short for eight disjoint passages")
        candidates = sorted({int(start) + swap.HOP * (slack * q // 4) for q in (1, 2, 3)})
        ranked = []
        for at in candidates:
            active = []
            for stem in ("drums", "bass"):
                wave = data.CounterAddressedCropDataset._read(
                    track.files[stem], offset=at+warm+swap.START, frames=scored-swap.START).numpy()
                power = np.square(wave, dtype=np.float64).reshape(2, -1, swap.HOP).mean(axis=(0, 2))
                active.append(power >= .004 ** 2)
            ranked.append((int(np.count_nonzero(active[0] & active[1])), -at))
        activity, negative = max(ranked)
        chosen.append(dict(offset=-negative, joint_active_hops=activity))
    return chosen


def audition(directory, waves, targets, pred, warm, masks):
    import soundfile as sf
    active = np.flatnonzero(masks["kick_attack"])
    sample = int(active[0] * swap.HOP) if len(active) else swap.START
    n = 44100
    at = min(max(swap.START, sample-4410), targets.shape[-1] - n)
    ix = slice(at, at+n)
    clips = [
        ("original mix", waves[0, :, warm+at:warm+at+n]),
        ("same bass with different drums", waves[1, :, warm+at:warm+at+n]),
        ("identical reference Bass in both mixes", targets[0, 1, :, ix]),
        ("estimated Bass with original drums", pred[0, 1, :, ix]),
        ("estimated Bass with swapped drums", pred[1, 1, :, ix]),
        ("change in Bass from swapping only drums", pred[1, 1, :, ix] - pred[0, 1, :, ix]),
        ("change in Drums from swapping only bass", pred[2, 0, :, ix] - pred[0, 0, :, ix]),
    ]
    waveforms = [c.detach().cpu().numpy().T for _, c in clips]
    difference_gain = min(8., .95 / max(1e-8, *[float(abs(v).max()) for v in waveforms[-2:]]))
    shared = min(1., .95 / max(1e-8, *[float(abs(v).max()) for v in waveforms[:-2]]))
    cues, contents, cursor = [], [], 0
    for i, ((name, _), y) in enumerate(zip(clips, waveforms, strict=True)):
        gain = shared if i < len(clips) - 2 else difference_gain
        cues.append(dict(label=name, start=cursor/44100, duration=n/44100, gain=gain))
        contents.extend([y * gain, np.zeros((4410, 2), dtype=np.float32)])
        cursor += n + 4410
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "paired-swaps.wav"
    with path.open("wb") as handle:
        sf.write(handle, np.concatenate(contents[:-1]), 44100, format="WAV", subtype="PCM_24")
        handle.flush()
        os.fsync(handle.fileno())
    return dict(file=path.name, sha256=sha(path), scored_offset=at, cues=cues)


@torch.inference_mode()
def score(plan, digest, out):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != plan["gpu_uuid"] or torch.cuda.device_count() != 1:
        raise RuntimeError("Registered CUDA device unavailable")
    configure(plan["seed"], "cuda")
    if runtime("cuda") != plan["training_runtime"]:
        raise RuntimeError("Changed inference runtime")
    frozen = systems(plan, "cuda")
    tracks = frozen[0]
    peers = fader_null.peer_models(frozen)
    warm = plan["warmup_samples"]
    authenticated = set()
    for index, item in enumerate(plan["panel"]):
        allowed(plan)
        track = tracks[item["id"]]
        check_track(track, item)
        path = out / f"{index:03}.json"
        with record_lock(path.with_suffix(".lock")):
            if path.is_file():
                row = read(path)
                if row["item"] != item or row["plan_sha256"] != digest:
                    raise ValueError("Existing receipt uses a different input")
                continue
            crossings = []
            for group in range(4):
                allowed(plan)
                pair = [item["passages"][i]["offset"] for i in (group, group + 4)]
                passages = [read_audio(track, at, plan, authenticated) for at in pair]
                masks = swap.reference_masks(*passages, warm)
                for reverse in (False, True):
                    anchor, alternate = passages[::-1] if reverse else passages
                    waves, targets, gain = swap.crossing(anchor, alternate, warm)
                    device_waves = waves.to("cuda")
                    pred = fader_null.render(peers, device_waves, warm)
                    energy, controls = swap.statistics(pred, device_waves, targets.to("cuda"), warm, masks)
                    crossing = dict(offsets=pair[::-1] if reverse else pair, gain=gain, controls=controls,
                                    energy=energy, hops={k: int(v.sum()) for k, v in masks.items()})
                    if index == group == 0 and not reverse:
                        crossing["audition"] = audition(out / "listening", waves, targets, pred, warm, masks)
                    crossings.append(crossing)
            save(path, dict(item=item, plan_sha256=digest, device=str(pred.device), crossings=crossings,
                            media_sha256={s: track.files[s].sha256 for s in ("mixture", *fader_null.SOURCES)}))
        print(f"{index+1}/{len(plan['panel'])} {item['artist']}", flush=True)


def report(plan, digest, out):
    rows, files = [], {}
    for i, item in enumerate(plan["panel"]):
        file = out / f"{i:03}.json"
        row = read(file)
        if row["item"] != item or row["plan_sha256"] != digest or row["device"] != "cuda:0":
            raise ValueError("Artist or protocol differs from registered CUDA output")
        if len(row["crossings"]) != 8:
            raise ValueError("Incomplete artist")
        rows.append(row)
        files[file.name] = sha(file)
    effects = summarize(rows, plan["seed"])
    count = sum(len(r["crossings"]) for r in rows)
    hops = {k: sum(q["hops"][k] for r in rows for q in r["crossings"]) for k in swap.CONDITIONS}
    maxima = {k: max(q["controls"][k] for r in rows for q in r["crossings"])
              for k in rows[0]["crossings"][0]["controls"]}
    result = dict(plan_sha256=digest, files=files, artists=len(rows), quartets=count, factorial_views=4*count,
                  shams=count, assessed_hops=hops, controls=maxima, conditions=effects,
                  direction=direction(effects), optimizer_updates=0)
    save(out / "result.json", result)
    print("Direction", result["direction"], effects["whole"], flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("score", "report"))
    cli.add_argument("--plan", required=True, type=Path)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    plan = read(args.plan)
    if sha(args.plan) != args.sha256 or plan["schema"] != "paired-stem-swap-v1":
        raise ValueError("Wrong protocol")
    if any(sha(f) != h for f, h in (plan["source_bindings"] | plan["input_bindings"]).items()):
        raise ValueError("Frozen source or input changed")
    allowed(plan)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "score":
        score(plan, args.sha256, args.output)
    else:
        report(plan, args.sha256, args.output)


if __name__ == "__main__":
    main()
