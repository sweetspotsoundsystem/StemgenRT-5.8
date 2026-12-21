"""Continue a complete-song comparison after independent verification of an exact replay.

Keep the original numerical protocol and a second, explicit implementation
identity. Never rewrite a completed reference or mix execution plans in a song.
"""
import argparse
from datetime import datetime, timezone
import math
from pathlib import Path


from . import full_song_replay as replay, inward_protected_full_songs as full
from . import offline_replay_evaluation as trial
from .peer_readout_training import allowed, read, record_lock, save, sha
from .rhythm_frozen import configure_gpu


def approval(p,digest,evidence,proof,proof_sha):
    signed = read(proof)
    summary = read(evidence/"result.json")
    if (sha(proof)!=proof_sha or signed["result_sha256"]!=sha(evidence/"result.json")
            or summary["plan_sha256"]!=digest or signed["plan_sha256"]!=digest
            or summary["source_sha256"]!=p["whole_song_schedule"]["sha256"]
            or not summary["permit_continuation"] or not signed["permit_continuation"]
            or signed["optimizer_updates"]!=0 or summary["optimizer_updates"]!=0
            or signed["whole_views"]!=len(trial.REPLAYS) or summary["complete_views"]!=len(trial.REPLAYS)
            or len(summary["files"])!=len(trial.REPLAYS)+1):
        raise ValueError("Missing independent verification of exact replay")
    for name,h in summary["files"].items():
        if sha(evidence/name)!=h:
            raise ValueError("Replay evidence has changed")
    timing = read(evidence/"timing.json")
    choice,speeds = replay.selection(timing["seconds"])
    if (choice is None or choice!=signed["selected"] or choice!=summary["selected"]
            or speeds!=summary["speedups"] or timing["plan_sha256"]!=digest):
        raise ValueError("Unapproved replay schedule")
    for j,(i,view) in enumerate(trial.REPLAYS):
        sample = read(evidence/f"replay-{j:02}.json")
        replay.matching(sample["result"],trial.historical(p,i)["views"][view])
    return choice


def check_view(kind,row,base):
    trial.check_stats(row,base["frames"])
    for data in (row["target_energy"],*row["errors"].values()):
        if len(data)!=4 or not all(t>=0 and math.isfinite(t) for t in data):
            raise ArithmeticError("Invalid source error or signal energy")
    if not (row["mix_energy"]>=0 and math.isfinite(row["mix_energy"])):
        raise ArithmeticError("Invalid input energy")
    if kind=="natural":
        before = [base["mix_energy"],*base["signal"],*base["errors"]["original"],*base["errors"]["offset"]]
        now = [row["mix_energy"],*row["target_energy"],*row["errors"]["original"],*row["errors"]["released"]]
        if not all(math.isclose(a,b,rel_tol=1.e-11,abs_tol=1.e-10) for a,b in zip(before,now,strict=True)):
            raise ArithmeticError("Changed natural baseline")
    else:
        j = full.pilot.ROLES.index(kind.split("_")[0])
        old = row["errors"]["released"][j]
        for arm in ("inward","legacy"):
            if row["errors"][arm][j]>old+1.e-11*max(1.,old):
                raise ArithmeticError("Increased isolated or missing source error")


def restored(f,identity,control,*,finished):
    entry = read(f)
    if any(entry[k]!=v for k,v in identity.items()):
        raise ValueError("Different physical run, implementation or song")
    done = entry["views"]
    if ((finished and set(done)!=set(full.pilot.KINDS)) or not set(done)<=set(full.pilot.KINDS)
            or set(done)!=set(entry["replay_seconds"])):
        raise ValueError("Incomplete intervention inventory")
    for name,result in done.items():
        if (not math.isfinite(entry["replay_seconds"][name]) or entry["replay_seconds"][name]<=0):
            raise ValueError("Missing completion time")
        check_view(name,result,control)
    if "natural" in done and entry["verified_stereo"]!=control["waveform_sha256"]:
        raise ValueError("Missing full waveform verification")
    return entry


def recording(p,digest,proof_sha,panel,index,actor,weights,destination):
    control = trial.anchor(p,panel,index)
    song = p["assessments"][panel]["songs"][index]
    identity = dict(plan_sha256=p["whole_song_schedule"]["sha256"],execution_plan_sha256=digest,
                    replay_proof_sha256=proof_sha,method=actor.key,device="cuda:0",item=song,
                    endpoint_sha256=p["reverse_endpoint"]["sha256"])
    folder = destination/panel
    folder.mkdir(exist_ok=True)
    path = folder/f"{index:03}.json"
    partial = destination/"partial"/panel/path.name
    if path.exists():
        final = restored(path,identity,control,finished=True)
        if partial.exists():
            if read(partial)!=final:
                raise ValueError("Inconsistent completed and partial physical evidence")
            partial.unlink()
        return False
    partial.parent.mkdir(parents=True,exist_ok=True)
    task = (restored(partial,identity,control,finished=False) if partial.exists() else
            identity|dict(views={},replay_seconds={},verified_stereo=None))
    media = full.material(p,panel,song,actor.source)
    for name in full.pilot.KINDS:
        allowed(p)
        if name in task["views"]:
            continue
        wave,truth = full.physical(media,name)
        expected = control["waveform_sha256"] if name=="natural" else None
        stats,seconds = actor.timed(wave,truth,weights,expected=expected)
        check_view(name,stats,control)
        if name=="natural":
            task["verified_stereo"]=expected
        task["views"][name] = stats
        task["replay_seconds"][name] = seconds
        save(partial,task)
        print(datetime.now(timezone.utc).isoformat(),panel,index+1,name,round(seconds,3),flush=True)
        del wave,truth
    restored(partial,identity,control,finished=True)
    if path.exists():
        raise RuntimeError("Another worker wrote the same physical recording")
    save(path,task)
    if read(path)!=task:
        raise RuntimeError("Changed recording while saving")
    partial.unlink()
    return True


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan",type=Path,required=True)
    cli.add_argument("--sha256",required=True)
    cli.add_argument("--evidence",type=Path,required=True)
    cli.add_argument("--proof",type=Path,required=True)
    cli.add_argument("--proof-sha256",required=True)
    cli.add_argument("--panel",choices=full.PANELS,required=True)
    cli.add_argument("--first",type=int,required=True)
    cli.add_argument("--until",type=int,required=True)
    a=cli.parse_args()
    p=read(a.plan)
    trial.validate(p,a.plan,a.sha256)
    lower = p["prior_count"] if a.panel=="studio" else 0
    if not lower<=a.first<a.until<=len(p["assessments"][a.panel]["songs"]):
        raise ValueError("Range must be inside the uncompleted partition")
    original=Path(p["whole_song_schedule"]["plan"]).parent
    with record_lock(original/"run.lock"):
        selected=approval(p,a.sha256,a.evidence,a.proof,a.proof_sha256)
        configure_gpu(p)
        actor=replay.Engine(full.direction.Renderer(p),selected)
        weights=full.load_weights(p)
        for i in range(a.first,a.until):
            allowed(p)
            recording(p,a.sha256,a.proof_sha256,a.panel,i,actor,weights,original/"records")


if __name__=="__main__":
    main()
