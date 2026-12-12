"""Compare execution schedules using exact waveform hashes and completed recording records."""
import argparse
import gc
from pathlib import Path

import torch

from . import full_song_replay as replay, inward_protected_full_songs as full
from .peer_readout_training import allowed, read, record_lock, save, sha
from .rhythm_frozen import configure_gpu

SCHEMA = "exact-offline-block-replay-v1"
PARENT = full.SCHEMA
PROBES = (
    ("studio",0,"natural",23*32768+43), ("commercial",0,"bass_solo",27*32768),
    ("external",0,"natural",25*32768+128), ("studio",1,"vocals_absent",22*32768+85),
    ("commercial",1,"natural",30*32768+1023), ("external",1,"other_solo",19*32768+19),
)
REPLAYS = tuple((0,k) for k in full.pilot.KINDS) + ((32,"natural"),)


def validate(p,path,digest):
    parent = p["whole_song_schedule"]
    source = read(parent["plan"])
    if (sha(path)!=digest or sha(parent["plan"])!=parent["sha256"]
            or source["schema"]!=PARENT or p["schema"]!=SCHEMA or p["optimizer_updates"]
            or p["fit_device"] is not None or p["workers"]!=1 or p["score_device"]!="cuda"
            or p["assessments"]!=source["assessments"] or p["reverse_endpoint"]!=source["reverse_endpoint"]
            or p["training_runtime"]!=source["training_runtime"] or p["seed"]!=source["seed"]
            or p["objective"]["schedules"]!=list(replay.SCHEDULES)
            or p["objective"]["replays"]!=[list(pair) for pair in REPLAYS]
            or p["objective"]["probes"]!=[list(row) for row in PROBES]):
        raise ValueError("Incorrect replay plan or changed parent")
    allowed(p)
    for f,h in (p["source_bindings"] | p["input_bindings"] |
                source["source_bindings"] | source["input_bindings"]).items():
        if sha(f)!=h:
            raise ValueError("Changed replay input "+str(f))
    return source


def check_stats(row,n):
    count = (n+1023)//1024
    if (row["frames"]!=n or not row["exact_residual"] or set(row["hashes"])!=set(full.ARMS)
            or set(row["errors"])!=set(full.ARMS)):
        raise ValueError("Incomplete physical output")
    for key in ("certificate","legacy_certificate"):
        g = row[key]
        if (g["blocks"]!=count or not 0<=g["changed_blocks"]<=count or
                g["source_inequalities"]!=8*count or g["violations"]):
            raise ArithmeticError("Invalid projection proof")
    for by_role in row["hashes"].values():
        if len(by_role)!=4 or any(len(group)!=2 or any(len(t)!=64 for t in group) for group in by_role):
            raise ValueError("Missing stereo channel hashes")


def check_counters(key,counts):
    if key=="eager":
        if counts:
            raise ValueError("Incorrect original schedule")
        return
    if (len(counts["lanes"])!=replay.LANES.get(key,1) or counts["guard_replays"]<2
            or counts["guard_partial"]<1):
        raise RuntimeError("Did not exercise replay and fallback")
    for lane in counts["lanes"]:
        if (set(lane)!=set(replay.origins.ORDER) or
                any(v["compared"]!=2 or v["replays"]<2 or v["original"]<1 for v in lane.values())):
            raise RuntimeError("Did not exercise each recurrent graph")


def sample(p,index,renderer):
    panel,j,view,n = PROBES[index]
    item = p["assessments"][panel]["songs"][j]
    media = full.material(p,panel,item,renderer)
    start = p["probe_offsets"][index]
    wave,refs = full.physical(media,view)
    def subset(v):
        if v is None:
            return None
        if start<0 or start+n>v.size(-1):
            raise ValueError("Incomplete timing passage")
        return v[:,start:start+n].contiguous()
    return subset(wave), [subset(t) for t in refs]


def benchmark(p,digest,out,renderer,weights):
    engines = {key:replay.Engine(renderer,key) for key in replay.SCHEDULES}
    # Full and nonstandard blocks in every orientation before the first timed call.
    w,refs = sample(p,0,renderer)
    length = 4*replay.BLOCK+43
    warm = {}
    for key,actor in engines.items():
        allowed(p)
        a,_ = actor.timed(w[:,:length].contiguous(),[t[:,:length].contiguous() for t in refs],weights)
        check_stats(a,length)
        if warm:
            replay.matching(a,warm["eager"])
        warm[key] = a
        check_counters(key,actor.counters())
        print("Exact startup",key,flush=True)
    timings = {k:[] for k in engines}
    times = {}
    for index,case in enumerate(PROBES):
        allowed(p)
        order = list(engines)
        rotate = index%len(order)
        order = order[rotate:]+order[:rotate]
        w,refs = sample(p,index,renderer)
        rows = {}
        for name in order:
            measured,secs = engines[name].timed(w,refs,weights)
            check_stats(measured,case[-1])
            rows[name] = measured
            timings[name].append(secs)
        for row in rows.values():
            replay.matching(row,rows["eager"])
        print("Matched",index,[round(t[-1],3) for t in timings.values()],flush=True)
        times[str(index)] = dict(index=index,order=order,case=list(case),result=rows)
    winner,speeds = replay.selection(timings)
    counts = {k:actor.counters() for k,actor in engines.items()}
    for key,values in counts.items():
        check_counters(key,values)
    data = dict(plan_sha256=digest,device="cuda:0",seconds=timings,examples=times,
                warmup=warm,selected=winner,speedups=speeds,counters=counts,
                peak_gpu_bytes=torch.cuda.max_memory_allocated(),optimizer_updates=0)
    save(out/"timing.json",data)
    print("Timings",winner,speeds,flush=True)
    return data


def historical(p,index):
    src = p["whole_song_schedule"]
    path = Path(src["plan"]).parent/"records"/"studio"/f"{index:03}.json"
    row = read(path)
    if (sha(path)!=p["input_bindings"][str(path)] or row["plan_sha256"]!=src["sha256"]
            or row["item"]!=p["assessments"]["studio"]["songs"][index] or row["device"]!="cuda:0"):
        raise ValueError("Changed completed reference")
    return row


def anchor(p,panel,index):
    path = Path(p["control_folder"])/panel/f"{index:03}.json"
    row = read(path)
    if sha(path)!=p["input_bindings"][str(path)] or row["item"]!=p["assessments"][panel]["songs"][index]:
        raise ValueError("Changed original catalogue evidence")
    return row["song"]


def score(p,digest,out):
    configure_gpu(p)
    renderer=full.direction.Renderer(p)
    weights=full.load_weights(p)
    timing = out/"timing.json"
    if not timing.exists():
        benchmark(p,digest,out,renderer,weights)
        gc.collect()
        torch.cuda.empty_cache()
    result=read(timing)
    method,speed=replay.selection(result["seconds"])
    if (method!=result["selected"] or speed!=result["speedups"] or result["plan_sha256"]!=digest):
        raise RuntimeError("Changed timing result")
    if method is None:
        return
    actor=replay.Engine(renderer,method)
    tracks={}
    for idx,(index,view) in enumerate(REPLAYS):
        allowed(p)
        ref=historical(p,index)
        f=out/f"replay-{idx:02}.json"
        identity=dict(plan_sha256=digest,device="cuda:0",recording=index,kind=view,method=method,
                      timing_sha256=sha(timing))
        if not f.is_file():
            if index not in tracks:
                tracks.clear()
                tracks[index]=full.material(p,"studio",ref["item"],renderer)
            wave,truth=full.physical(tracks[index],view)
            control=anchor(p,"studio",index)["waveform_sha256"] if view=="natural" else None
            observation,seconds=actor.timed(wave,truth,weights,expected=control)
            check_stats(observation,wave.size(-1))
            replay.matching(observation,ref["views"][view])
            counts=actor.counters()
            check_counters(method,counts)
            save(f,identity|dict(result=observation,seconds=seconds,counters=counts,verified_stereo=control,
                                 peak_gpu_bytes=torch.cuda.max_memory_allocated()))
            print("Whole recording",index,view,round(seconds,3),flush=True)
            del wave,truth
        saved=read(f)
        if any(saved[k]!=v for k,v in identity.items()):
            raise ValueError("Changed whole-recording replay")
        replay.matching(saved["result"],ref["views"][view])


def report(p,digest,out):
    timing=out/"timing.json"
    trial=read(timing)
    selected,speeds=replay.selection(trial["seconds"])
    if trial["plan_sha256"]!=digest or trial["selected"]!=selected or trial["speedups"]!=speeds:
        raise ValueError("Changed timing evidence")
    files={timing.name:sha(timing)}
    for k,record in trial["examples"].items():
        if record["case"]!=list(PROBES[int(k)]) or set(record["result"])!=set(replay.SCHEDULES):
            raise ValueError("Incomplete timing cases")
        for name,value in record["result"].items():
            check_stats(value,PROBES[int(k)][-1])
            replay.matching(value,record["result"]["eager"])
    if len(trial["examples"])!=len(PROBES):
        raise ValueError("Incomplete timing trial")
    frames=0
    seconds=0.
    if selected is not None:
        for idx,(index,view) in enumerate(REPLAYS):
            f=out/f"replay-{idx:02}.json"
            item=read(f)
            if (item["plan_sha256"]!=digest or item["method"]!=selected or item["recording"]!=index
                    or item["kind"]!=view or item["timing_sha256"]!=files[timing.name] or item["seconds"]<=0):
                raise ValueError("Changed physical record")
            replay.matching(item["result"],historical(p,index)["views"][view])
            check_counters(selected,item["counters"])
            frames+=item["result"]["frames"]
            seconds+=item["seconds"]
            files[f.name]=sha(f)
    save(out/"result.json",dict(plan_sha256=digest,source_sha256=p["whole_song_schedule"]["sha256"],
        selected=selected,files=files,panels=trial["seconds"],speedups=speeds,complete_views=len(files)-1,
        frames=frames,replay_seconds=seconds,permit_continuation=selected is not None,optimizer_updates=0,
        deployment_qualified=False))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("score","report"))
    ap.add_argument("--plan",type=Path,required=True)
    ap.add_argument("--sha256",required=True)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    plan=read(a.plan)
    validate(plan,a.plan,a.sha256)
    with record_lock(a.output/"evaluation.lock"):
        (score if a.stage=="score" else report)(plan,a.sha256,a.output)


if __name__=="__main__":
    main()
