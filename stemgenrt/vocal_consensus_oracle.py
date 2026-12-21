"""Measure how much two frozen vocal experts agree on reference-supported corrections."""
import argparse
from collections import defaultdict
import hashlib
import math
import os
from pathlib import Path

import torch

from . import balanced_residual_vocal_target as balanced
from . import checkpoint, continued_accompaniment_vocals as continued, fader_null
from . import ni_stem_audio, parallel_residual_vocals as early
from .joint_residual_training import check_track, read_audio
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, record_lock, save, sha
from .vocal_symmetry_training import systems


SCHEMA = "vocal-consensus-oracle-v1"
CLIP, WARM, WINDOW = 153600, 88064, 4096


def exclusions(plans):
    """Collect the full physical singer, backing and calibration intervals."""
    occupied = defaultdict(set)
    def add(clip, size):
        start = clip["offset"]
        occupied[clip["id"]].add((start, start + size))
    for plan in plans:
        warm = plan["warmup_samples"]
        fit_length = max(CLIP, warm + plan.get("train_scored_samples", plan["scored_samples"]))
        for row in plan.get("schedule", []):
            for clip in (row, row.get("commercial")):
                if clip:
                    add(clip, fit_length)
                    if "partner" in clip:
                        add(clip["partner"], fit_length)
        for item in plan.get("backing_exchange", {}).values():
            add(item["backing"], fit_length)
        for artist in plan.get("fit", []):
            for clip in artist.get("clips", []):
                add(clip, max(CLIP, warm + plan["scored_samples"]))
    return occupied


def fresh_panel(songs, occupied, seed, clip_length=CLIP, context=0, *, allow_single=False):
    """Take two disjoint training-only tiles per artist from the free intervals."""
    if clip_length < 128 or clip_length % 128 or context < 0 or context >= clip_length or context % 128 or len({v["id"] for v in songs}) != len(songs):
        raise ValueError("Expected distinct songs and an integral number of hops")
    scored = clip_length - context
    artists = defaultdict(list)
    for song in songs:
        key = (song["root"], song["artist"])
        choices = artists[key]
        frames = song["frames"]
        cursor = context
        for left, right in sorted(occupied.get(song["id"], ())) + [(frames, frames)]:
            start = ((cursor + 127) // 128) * 128
            for score_start in range(start, min(left, frames) - scored + 1, scored):
                at = score_start - context
                rank = hashlib.sha256(f"{seed} {song['id']} {at}".encode()).hexdigest()
                choices.append((rank, song | {"offset": at}))
            cursor = max(cursor, right)
    rows, excluded = [], []
    for (root, artist), choices in sorted(artists.items()):
        ranked = [item for _,item in sorted(choices, key=lambda v:v[0])]
        def compatible(a,b):
            return a["id"]!=b["id"] or abs(a["offset"]-b["offset"])>=clip_length
        pair = next(((a,b) for i,a in enumerate(ranked) for b in ranked[i+1:] if compatible(a,b)), None)
        if pair is None:
            if allow_single and ranked:
                rows.append(ranked[0])
            else:
                excluded.append(dict(root=root, artist=artist, available=len(choices)))
        else:
            rows.extend(pair)
    return rows, excluded


@torch.no_grad()
def consensus_windows(vocal, alternate, truth, implied, window=WINDOW):
    """Stop along the available direction at the nearer of the two loss minima."""
    if (vocal.ndim != 2 or vocal.shape[0] != 2 or window < 1 or vocal.shape[-1] < 1 or vocal.shape[-1] % window
            or any(x.shape != vocal.shape or x.device != vocal.device for x in (alternate,truth,implied))):
        raise ValueError("Expected aligned stereo input and complete windows")
    y, z, v, o = [x.double().unflatten(-1, (-1, window)) for x in (vocal, alternate, truth, implied)]
    def dot(a, b):
        return (a*b).sum((0,2))
    direction = z - y
    a, cv, co = dot(direction,direction), dot(direction,v-y), dot(direction,o-y)
    scale = torch.where(a > 0, torch.minimum(cv,co) / torch.where(a > 0, a, 1.), 0.).clamp(0.,1.)
    target = y + scale[None,:,None]*direction
    stats = {"squared_step":a, "vocal_dot":cv, "other_dot":co, "fraction":scale}
    eps = torch.finfo(torch.float64).eps
    for name, ref in (("vocals",v),("other",o)):
        before, end, selected = (dot(w-ref,w-ref) for w in (y,z,target))
        proj = cv if name == "vocals" else co
        estimate = before - 2*scale*proj + scale.square()*a
        tolerance = 256*eps*(before + end + dot(y,y) + dot(ref,ref) + a).clamp_min(1e-30)
        if not torch.all(torch.isfinite(selected) & (selected <= before+tolerance) & ((selected-estimate).abs() <= tolerance)):
            raise ArithmeticError("The selected waveform violates a physical error bound")
        stats.update({name+"_joint":before, name+"_balanced":end, name+"_oracle":selected})
    return target.flatten(-2), stats



def sources(plan, peers, device):
    ref = plan["target_source"]
    for key in ("plan","checkpoint","result","native"):
        if sha(ref[key]) != ref[key+"_sha256"]:
            raise ValueError("Changed frozen source")
    base = read(ref["plan"])
    if (base["schema"] != balanced.RECIPE.schema or read(ref["native"])["preroll_samples"] != 256
            or not read(ref["native"])["exact_residual"] or read(ref["result"])["plan_sha256"] != ref["plan_sha256"]
            or any(plan[k]!=base[k] for k in ("peers","teacher_gain","shrinkage","early_source"))):
        raise ValueError("Unexpected native vocal donors")
    joint = continued.starting(base, peers, schema=balanced.RECIPE.schema)
    other = balanced.deploy(base | {"active_digest":ref["plan_sha256"]}, peers, ref["checkpoint"],
                            ref["checkpoint_sha256"], balanced.RECIPE.arms[1])["vocals"]
    knobs = plan["shrinkage"]
    knots = early.load_settings(balanced.previous(base),knobs["checkpoint"],knobs["checkpoint_sha256"],device)
    return {"joint":("parallel",joint),"balanced":("parallel",other)}, knots


def measure(plan, media, peers, donors, knots, device, *, target_fn=consensus_windows):
    if torch.device(device).type != "cuda":
        raise RuntimeError("Measurements on experimental audio require the registered CUDA GPU")
    wave = media["mixture"][None]
    stems, output, certificates = early.scheduled_signals(peers,wave,device,plan["teacher_gain"],knots,donors,
        refine_roundoff=plan.get("refine_vocal_roundoff",False),block=plan.get("vocal_stream_block_samples"))
    drums, _, bass, _, _ = stems
    instruments = (drums + bass)[0]
    start = plan["warmup_samples"]
    mix, truth, background, db, y, z = [v[:,start:].to(device) for v in
        (wave[0],media["vocals"],media["other"],instruments,output["joint"][0],output["balanced"][0])]
    implied = mix.double() - db.double() - background.double()
    target, stats = target_fn(y,z,truth,implied)
    for name, v in (("vocals",truth),("other",background)):
        stats[name+"_signal"] = v.double().unflatten(-1,(-1,WINDOW)).square().sum((0,2))
    for ratios in certificates.values():
        if not torch.all((ratios>=0) & (ratios<=early.bounds.FACTOR*(1+1e-14))):
            raise ArithmeticError("Frozen native hop certificates failed")
    return dict(window_data={k:v.cpu().tolist() for k,v in stats.items()},
                target_sha256=checkpoint.state_sha256({"target":target}),
                signals_sha256=checkpoint.state_sha256({"mixture":mix,"instruments":db,"vocals":truth,"other":background,"joint":y,"balanced":z}),
                worst_native_ratios={k:v[0].cpu().tolist() for k,v in certificates.items()})


def summarize(cases):
    artist_windows = defaultdict(list)
    for row in cases:
        item = row["item"]
        domain = "commercial" if item["root"] == "commercial_training" else "studio"
        artist_windows[domain, item["artist"]].append(row["window_data"])
    artists = []
    for (domain, artist), windows in sorted(artist_windows.items()):
        if len(windows) != 2 or any(len(row["fraction"]) != (CLIP-WARM)//WINDOW for row in windows):
            raise ValueError("Expected two complete excerpts per training artist")
        def total(k):
            return math.fsum(x for row in windows for x in row[k])
        eligible = all(total(s+"_signal")>2e-5*2*(CLIP-WARM) for s in ("vocals","other"))
        gains = {a:{s:10*math.log10(max(total(s+"_joint"),1e-24)/max(total(s+"_"+a),1e-24))
                    for s in ("vocals","other")} for a in ("oracle","balanced")}
        scales = [x for row in windows for x in row["fraction"]]
        artists.append(dict(domain=domain,artist=artist,eligible=eligible,gains=gains,
                            windows=len(scales),moved=sum(x>0 for x in scales),sum_fractions=math.fsum(scales)))
    domains, criteria = {}, {}
    for domain in ("commercial","studio"):
        rows = [a for a in artists if a["domain"]==domain]
        eligible = [a for a in rows if a["eligible"]]
        count = len(eligible)
        gains = {a:{s:math.fsum(r["gains"][a][s] for r in eligible)/count if count else None for s in ("vocals","other")}
                 for a in ("oracle","balanced")}
        windows = sum(a["windows"] for a in rows)
        positive = sum(all(r["gains"]["oracle"][s]>0 for s in ("vocals","other")) for r in eligible)
        moved = sum(a["moved"] for a in rows)
        domains[domain] = dict(artists=len(rows),eligible=count,gains=gains,jointly_improved=positive,windows=windows,moved=moved,
                               mean_fraction=math.fsum(r["sum_fractions"] for r in rows)/windows if windows else None)
        criteria[domain] = dict(coverage=count>=20, vocals=count>0 and gains["oracle"]["vocals"]>=.010,
                                 other=count>0 and gains["oracle"]["other"]>=.025, movement=windows>0 and moved>=.15*windows,
                                 artists=count>0 and positive>=.60*count)
    return artists, domains, criteria


def score(plan, digest, out, replay, *, measure_clip=measure):
    device = torch.device("cuda:0")
    children = systems(plan, device)
    tracks = children[0]
    peers = fader_null.peer_models(children)
    donors, knots = sources(plan,peers,device)
    commercial = {a["id"]:a for a in read(plan["commercial_training"]["path"])["songs"]}
    cached_id, cached = None, None
    seen = set()
    files = {}
    for i,item in enumerate(plan["clips"]):
        allowed(plan)
        record = out/"clips"/f"{i:03}.json"
        identity = dict(item=item,plan_sha256=digest,device=str(device))
        with record_lock(record.with_suffix(".lock")):
            if record.exists() and not replay:
                if any(read(record)[k]!=v for k,v in identity.items()):
                    raise ValueError("Mismatched registered crop")
            else:
                if item["root"] == "commercial_training":
                    src = commercial[item["id"]]
                    if item["artist"] != src["artist"] or item["frames"] != src["frames"]:
                        raise ValueError("Changed commercial training identity")
                    if cached_id != item["id"]:
                        cached, _ = ni_stem_audio.decode(src["path"],src["source_sha256"],expected_frames=src["stream_frames"])
                        cached_id = item["id"]
                    at = item["offset"]
                    media = {k:v[:,at:at+CLIP].contiguous() for k,v in cached.items()}
                else:
                    track = tracks[item["id"]]
                    check_track(track,item)
                    media = read_audio(track,item["offset"],plan | {"scored_samples":CLIP-WARM},seen)
                actual = identity | measure_clip(plan,media,peers,donors,knots,device)
                if replay:
                    if actual != read(record):
                        raise ValueError("CUDA replay differs from the original waveform or target")
                else:
                    save(record,actual)
            files["clips/"+record.name] = sha(record)
        print("Replay" if replay else "Measure",i+1,item["artist"],flush=True)
    if replay:
        save(out/"recovery-verification.json",dict(plan_sha256=digest,files=files,exact_cuda_replay=True))


def main(*, schema=SCHEMA, measure_clip=measure, summarize_cases=summarize):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("score","replay","report"))
    for key in ("plan","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--sha256",required=True)
    args=parser.parse_args()
    plan=read(args.plan)
    if (sha(args.plan)!=args.sha256 or plan["schema"]!=schema or plan["optimizer_updates"]!=0 or plan["score_device"]!="cuda"
            or plan["warmup_samples"]!=WARM or plan["scored_samples"]!=CLIP-WARM or plan["objective"]["window"]!=WINDOW
            or any(sha(f)!=h for f,h in (plan["source_bindings"] | plan["input_bindings"]).items())):
        raise ValueError("Changed training-crop diagnostic plan")
    allowed(plan)
    (args.output/"clips").mkdir(parents=True,exist_ok=True)
    if args.stage=="report":
        replay=read(args.output/"recovery-verification.json")
        files=replay["files"]
        if (replay["plan_sha256"]!=args.sha256 or not replay["exact_cuda_replay"] or len(files)!=len(plan["clips"])
                or any(sha(args.output/f)!=h for f,h in files.items())):
            raise ValueError("Incomplete CUDA reconstruction")
        cases=[read(args.output/f) for f in sorted(files)]
        if [row["item"] for row in cases]!=plan["clips"]:
            raise ValueError("Training crop coverage differs")
        artists,domains,checks=summarize_cases(cases)
        save(args.output/"result.json",dict(plan_sha256=args.sha256,files=files,artists=artists,domains=domains,criteria=checks,
            qualifies=all(all(v.values()) for v in checks.values()),optimizer_updates=0,deployable=False))
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") != plan["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("The registered GPU is unavailable")
    configure(plan["seed"],"cuda")
    if runtime("cuda")!=plan["training_runtime"]:
        raise ValueError("Changed CUDA runtime")
    score(plan,args.sha256,args.output,args.stage=="replay",measure_clip=measure_clip)


if __name__ == "__main__":
    main()
