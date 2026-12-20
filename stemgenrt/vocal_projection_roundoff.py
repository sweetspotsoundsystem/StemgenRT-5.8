"""Compare two-hop ONNX playback with its registered CUDA waveform on locked excerpts."""
import argparse
import math
import os
from pathlib import Path

import numpy as np
import torch

from . import accompaniment_invariant_vocals as remix
from . import balanced_residual_vocal_target as balanced
from . import checkpoint, fader_null, ni_stem_audio, parallel_residual_vocals as early
from . import reflected_vocal_update as reflected
from .joint_residual_training import read_audio
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, save, sha
from .vocal_symmetry_training import systems


SCHEMA = "vocal-projection-roundoff-v1"
BLOCK_SCHEMA = "bounded-vocal-streaming-v1"
MODES = ("legacy", "refined")
ARMS = ("joint", "balanced")


def difference(native, reference, atol, rtol):
    if native.shape != reference.shape or native.ndim != 3 or native.shape[:2] != (4, 2):
        raise ValueError("Expected aligned four-stem stereo output")
    if not np.isfinite(native).all() or not np.isfinite(reference).all():
        raise ArithmeticError("Non-finite waveform")
    result = {}
    for name, a, b in zip(fader_null.SOURCES, native, reference, strict=True):
        error = np.abs(a-b)
        bad = error > atol + rtol*np.abs(b)
        hops = np.pad(bad, ((0, 0), (0, -bad.shape[-1] % 128))).reshape(2, -1, 128).any((0, 2))
        result[name] = dict(maximum=float(error.max()), rms=math.sqrt(np.square(error, dtype=np.float64).mean()),
                            samples_outside_tolerance=int(bad.sum()), hops_outside_tolerance=np.flatnonzero(hops).tolist())
    return result


def native(session, wave):
    calls, initial, blocks = [], [], []
    n = wave.shape[-1]
    for start in range(0, n+256, 128):
        crop = wave[..., start:start+128]
        length = crop.shape[-1]
        chunk = np.pad(crop, ((0,0),(0,0),(0,128-length)))
        block = session.step(chunk, length)
        if len(calls) < 6:
            initial.append(block.copy())
            calls.append((chunk, length))
        blocks.append(block)
    if np.any(blocks[:2]):
        raise ArithmeticError("Invalid native pre-roll")
    all_samples = np.concatenate(blocks[2:], -1)[0]
    if np.any(all_samples[..., n:]):
        raise ArithmeticError("A partial final hop emitted invalid samples")
    output = all_samples[..., :n]
    np.testing.assert_array_equal(output[3], wave[0]-((output[0]+output[1])+output[2]))
    session.reset()
    for (chunk, length), expected in zip(calls, initial, strict=True):
        np.testing.assert_array_equal(session.step(chunk, length), expected)
    session.reset()
    impulse = np.zeros((1, 2, 128), np.float32)
    impulse[0, :, 0] = [.5, -.25]
    tail = [session.step(impulse, 1), session.step(impulse*0, 0), session.step(impulse*0, 0)]
    if np.any(tail[:2]) or np.any(tail[2][...,1:]) or not np.any(tail[2][...,0]):
        raise ArithmeticError("Incorrect single-frame impulse latency or tail")
    np.testing.assert_array_equal(tail[2][:,3], impulse-((tail[2][:,0]+tail[2][:,1])+tail[2][:,2]))
    return output


@torch.inference_mode()
def score(plan, digest, out):
    checks = plan["objective"]
    source = read(plan["source_plan"]["path"])
    target = source["target_source"]
    donor_plan = read(target["plan"])
    origin = donor_plan["continued_source"]
    children = systems(plan, "cuda")
    tracks, peers = children[0], fader_null.peer_models(children)
    models = reflected.endpoints(source, peers)
    knots = reflected.settings(source, "cuda")
    specs = {"joint": (remix, origin, origin["arm"]), "balanced": (balanced, target, balanced.RECIPE.arms[1])}
    sizes = {"discovery":32739,"commercial96":120803,"commercial64":120803,"studio":120803}
    prospective = source["assessments"]["prospective"]["songs"]
    sets = {"discovery": prospective, "commercial96": prospective, "commercial64": donor_plan["assessments"]["commercial"]["songs"],
            "studio":source["transfer"]}
    seen = set()
    folder = out/"clips"
    folder.mkdir(exist_ok=True, parents=True)
    for idx, entry in enumerate(checks["clips"]):
        allowed(plan)
        dest = folder/f"{idx:02}.json"
        if dest.is_file():
            old = read(dest)
            if old["plan_sha256"] != digest or old["item"] != entry:
                raise ValueError("Saved clip does not match the registered inputs")
            continue
        group, start, n = entry["panel"], entry["offset"], entry["frames"]
        item, = [v for v in sets[group] if v["id"] == entry["id"] and v["artist"] == entry["artist"]]
        if n < 1 or (plan["schema"] == SCHEMA and n != sizes[group]):
            raise ValueError("Unregistered waveform length")
        if group == "studio":
            material = read_audio(tracks[item["id"]], start, plan | {"warmup_samples":0, "scored_samples":n}, seen)
        else:
            media, _ = ni_stem_audio.decode(item["path"], item["source_sha256"], expected_frames=item["stream_frames"])
            material = {k:v[:,start:start+n].contiguous() for k,v in media.items()}
            del media
        w = material["mixture"][None]
        if w.shape != (1,2,n):
            raise ValueError("Incorrect physical source extent")
        info = {}
        for arm, (module, ref, name) in specs.items():
            graph = plan["graphs"][arm]
            arms = {}
            fixed_reference = fixed_native = None
            for mode in MODES:
                allowed(plan)
                refine = mode == "refined"
                scored = early.render(peers, w, "cuda", plan["teacher_gain"], models[arm], knots,
                                      "parallel", refine_roundoff=refine, block=plan.get("vocal_stream_block_samples"))[0].numpy()
                np.testing.assert_array_equal(scored[3], w.numpy()[0]-((scored[0]+scored[1])+scored[2]))
                with module.streaming_session(ref["plan"], ref["plan_sha256"], ref["checkpoint"], ref["checkpoint_sha256"],
                                              name, graph["path"], graph["sha256"], refine_roundoff=refine) as session:
                    rendered = native(session, w.numpy())
                if fixed_reference is None:
                    fixed_reference, fixed_native = scored[:2].copy(), rendered[:2].copy()
                else:
                    np.testing.assert_array_equal(scored[:2], fixed_reference)
                    np.testing.assert_array_equal(rendered[:2], fixed_native)
                differences = difference(rendered, scored, checks["absolute_tolerance"], checks["relative_tolerance"])
                for role, arr in (("native",rendered),("reference",scored)):
                    arrays = {k:torch.from_numpy(v) for k,v in zip(fader_null.SOURCES,arr,strict=True)}
                    differences[role+"_sha256"] = checkpoint.state_sha256(arrays)
                arms[mode] = differences
            info[arm] = arms
        save(dest, dict(plan_sha256=digest, item=entry, arms=info, reset_bit_exact=True, frozen_instruments=True,
                        exact_residual=True, impulse_preroll_samples=256, valid_tail=True, reference_device="cuda:0"))
        print(group, entry["artist"], idx+1, flush=True)


def report(plan, digest, out):
    docs, files = [], {}
    for i, entry in enumerate(plan["objective"]["clips"]):
        path = out/"clips"/f"{i:02}.json"; record = read(path)
        if (record["plan_sha256"] != digest or entry != record["item"] or record["reference_device"] != "cuda:0"
                or not all(record[k] for k in ("reset_bit_exact","frozen_instruments","exact_residual","valid_tail"))
                or record["impulse_preroll_samples"] != 256):
            raise ValueError("Missing waveform evidence")
        docs.append(record); files[str(path.relative_to(out))] = sha(path)
    totals = {}
    for arm in ARMS:
        totals[arm] = {}
        for mode in MODES:
            cells = [row["arms"][arm][mode][stem] for row in docs for stem in fader_null.SOURCES]
            totals[arm][mode] = {"outside":sum(v["samples_outside_tolerance"] for v in cells), "maximum":max(v["maximum"] for v in cells)}
    if docs[0]["arms"]["joint"]["legacy"]["vocals"]["samples_outside_tolerance"] == 0:
        raise ValueError("The discovery baseline was not reproduced")
    save(out/"result.json", dict(plan_sha256=digest, files=files, totals=totals, clips=len(docs), optimizer_updates=0,
                                 qualifies=all(v["refined"]["outside"]==0 for v in totals.values())))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("score","report"));ap.add_argument("--plan",type=Path,required=True)
    ap.add_argument("--sha256",required=True);ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args();p=read(args.plan)
    counts = {SCHEMA: 13, BLOCK_SCHEMA: 25}
    if (sha(args.plan) != args.sha256 or p["schema"] not in counts or p["optimizer_updates"] != 0 or p["score_device"] != "cuda"
            or len(p["objective"]["clips"]) != counts[p["schema"]]
            or any(sha(f) != h for f,h in (p["source_bindings"] | p["input_bindings"]).items())):
        raise ValueError("Changed projection comparison")
    if p["schema"] == BLOCK_SCHEMA and not (p["vocal_stream_block_samples"] == p["objective"]["stream_block_samples"] == 32768 and p["refine_vocal_roundoff"] is True):
        raise ValueError("Changed registered recurrent block or projection")
    allowed(p)
    if args.stage=="report":
        report(p,args.sha256,args.output)
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"] or torch.cuda.device_count()!=1 or not torch.cuda.is_available():
        raise RuntimeError("The registered CUDA device is unavailable")
    configure(p["seed"],"cuda")
    if runtime("cuda")!=p["training_runtime"]:
        raise RuntimeError("The registered CUDA runtime changed")
    score(p,args.sha256,args.output)


if __name__=="__main__":
    main()
