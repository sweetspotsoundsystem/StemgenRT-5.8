"""Measure a fixed four-phase offline teacher from existing streaming specialists."""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from . import bass_agreement_training as aligned, data
from .bass_coherence_training import load_streams
from .mask_teacher_training import authenticated_track, render
from .peer_readout_training import allowed, read, record_lock, save, sha

SCHEMA = "quarter-hop-phase-teacher-v1"
PHASES = (0, 32, 64, 96)
ROLES = ("release", "parent", "shift64", "bass_average", "peer_average", "full_average")
METRICS = ("Bass", "physical Other", "quiet Bass", "quiet Other", "isolated Bass", "absent output level", "Drums", "Vocals")


def render_phase(model, audio, warm, phase):
    """Return one grid's prediction on the original physical source coordinates."""
    if (phase not in PHASES or warm < 128 or warm % 128 or audio.shape[-1] % 128 or warm >= audio.shape[-1]):
        raise ValueError("Require a supported phase, full-hop history and complete scored hops")
    if phase == 0:
        return render(model, audio, warm)
    shifted = F.pad(audio, (phase, (-phase) % 128))
    # render independently authenticates its physical mixture and performs a complete flush.
    prediction = render(model, shifted, warm)
    return prediction[..., phase:phase + audio.shape[-1]-warm]


def phase_views(model, audio, warm):
    views = [render_phase(model, audio, warm, phase) for phase in PHASES]
    return views[0], views[2], torch.stack(views).mean(0)


def measure(track, item, device, plan, release, parent):
    warm = plan["warmup_samples"]
    errors = np.zeros((len(ROLES), len(METRICS)))
    boundary, high = np.zeros((len(ROLES), 2)), np.zeros((len(ROLES), 2))
    signal = np.zeros(len(METRICS))
    activity = np.zeros(2, dtype=np.int64)
    taper = torch.hann_window(2048, periodic=True, dtype=torch.float64, device=device)
    first_bin = math.ceil(4000*2048/44100)
    for offset in item["offsets"]:
        allowed(plan)
        full, truth6 = aligned.read_views(track, offset, plan, device)
        extra = [data.CounterAddressedCropDataset._read(track.files[stem], offset=offset+warm, frames=plan["scored_samples"])
                 for stem in ("drums", "vocals")]
        truth = torch.cat((truth6, torch.stack(extra).to(device)), dim=0).double()
        mix = full[..., warm:]
        energy = truth.square().sum((1, 2))
        energy[5] = mix[3].double().square().sum()
        signal += energy.cpu().numpy()
        activity += (truth[:2, :, :176400].reshape(2, 2, 4, 44100).square().mean((1, 3))>=1e-5).sum(1).cpu().numpy()
        baseline, half, averaged = zip(*(phase_views(child, full, warm) for child in (release["drums"], parent, release["vocals"])))
        original_bass = render_phase(release["bass"], full, warm, 0)
        anchors = ((baseline[0],original_bass,baseline[2]), baseline, half,
                   (baseline[0],averaged[1],baseline[2]), (averaged[0],baseline[1],averaged[2]), averaged)
        for n, (drums, bass, vocals) in enumerate(anchors):
            target = aligned.predictions(bass, mix, drums, vocals)
            if not torch.equal(target[1], mix[0]-((drums[0]+bass[0])+vocals[0])):
                raise ValueError("Physical residual mismatch after phase aggregation")
            values = torch.cat((target, drums[:1], vocals[:1])).double()
            error = values-truth
            errors[n] += error.square().sum((1,2)).cpu().numpy()
            boundary[n] += (error[:2,:,128::128]-error[:2,:,127:-1:128]).square().sum((1,2)).cpu().numpy()
            spectrum = torch.fft.rfft(error[:2].unfold(-1,2048,1024)*taper)
            high[n] += spectrum[...,first_bin:].abs().square().sum((1,2,3)).cpu().numpy()
    return {"error":errors.tolist(),"signal":signal.tolist(),"active":activity.tolist(),
            "boundary":boundary.tolist(),"high_frequency":high.tolist()}


@torch.inference_mode()
def collect(plan, digest, output, device, *, indexes=None):
    release, parent, tracks = load_streams(plan, device)
    seen = set()
    for group in ("replication","primary"):
        folder=output/device/group
        folder.mkdir(parents=True,exist_ok=True)
        for i,item in enumerate(plan[group]):
            if indexes is not None and (group,i) not in indexes:
                continue
            allowed(plan)
            f=folder/f"{i:03d}.json"
            identity=dict(item,device=device,plan_sha256=digest)
            with record_lock(f.with_suffix(".lock")):
                if f.exists():
                    row=read(f)
                    if any(row.get(k)!=v for k,v in identity.items()):
                        raise ValueError("Saved phase scores differ from their registered inputs")
                else:
                    was_seen=item["id"] in seen
                    track=authenticated_track(tracks,item,seen)
                    if not was_seen:
                        for stem in ("drums","vocals"):
                            if sha(track.files[stem].path)!=track.files[stem].sha256:
                                raise ValueError("A scoring reference changed")
                    save(f,identity|measure(track,item,device,plan,release,parent))
            print(device,group,i+1,item["name"],flush=True)


def panel(plan,rows):
    active=[r for r in rows if min(r["active"])>0]
    roots=np.asarray([r["root"] for r in active])
    strata={r:np.flatnonzero(roots==r) for r in sorted({i["root"] for i in rows})}
    if len(strata)!=2 or not all(len(ix) for ix in strata.values()):
        return {"active":len(active),"checks":{"coverage":False},"merits_distillation":False}
    rng=np.random.default_rng(plan["seed"])
    picks=np.concatenate([rng.choice(ix,(20000,len(ix))) for ix in strata.values()],axis=1)
    e=np.asarray([r["error"] for r in active]);sig=np.asarray([r["signal"] for r in active])[:,None]
    sdr=np.clip(10*np.log10((sig+1e-12)/(e+1e-12)),-60,60)
    effects={}
    pairs=[(a,"parent") for a in ROLES[2:]]+[("full_average","release"),("full_average","shift64"),("full_average","bass_average")]
    for role,baseline in pairs:
        a,b=ROLES.index(role),ROLES.index(baseline)
        d=sdr[:,a]-sdr[:,b]
        d[:,5]=10*np.log10((e[:,a,5]+1e-12)/(e[:,b,5]+1e-12))
        joint=d[:,:2].mean(1)
        record={"mean_db":d.mean(0).tolist(),"joint_db":float(joint.mean()),"joint_ci95":np.percentile(joint[picks].mean(1),[2.5,97.5]).tolist(),
                "per_corpus_means":{k:d[ix].mean(0).tolist() for k,ix in strata.items()}}
        for metric in ("boundary","high_frequency"):
            err=np.asarray([r[metric] for r in active])
            record[metric+"_error_db"]=(10*np.log10((err[:,a]+1e-12)/(err[:,b]+1e-12))).mean(0).tolist()
        effects[role+"_minus_"+baseline]=record
    full=effects["full_average_minus_parent"];means=full["mean_db"]
    checks={"coverage":min(map(len,strata.values()))>=8,
            "ordinary_stems":min(means[:2])>=.10,"joint":full["joint_db"]>=.15 and full["joint_ci95"][0]>0,
            "per_corpus":min(min(v[:2]) for v in full["per_corpus_means"].values())>0,
            "quiet":min(means[2:4])>=-.10,"isolated":means[4]>=-.10,"absent":means[5]<=.25,
            "drums_vocals":min(means[6:])>=-.05,"boundary":max(full["boundary_error_db"])<=.10,
            "high_frequency":max(full["high_frequency_error_db"])<=.10,
            "beats_single_shift":effects["full_average_minus_shift64"]["joint_ci95"][0]>0}
    return {"active":len(active),"per_corpus":{k:len(ix) for k,ix in strata.items()},"effects":effects,
            "checks":checks,"merits_distillation":all(checks.values())}


def report(plan,digest,output,device):
    panels, files = {}, {}
    for group in ("replication","primary"):
        rows=[]
        for i,item in enumerate(plan[group]):
            f=output/device/group/f"{i:03d}.json"
            row=read(f)
            if any(row.get(k)!=v for k,v in dict(item,plan_sha256=digest,device=device).items()):
                raise ValueError("Unexpected artist report")
            rows.append(row);files[group+"/"+f.name]=sha(f)
        panels[group]=panel(plan,rows)
    result={"plan_sha256":digest,"device":device,"phases":list(PHASES),"metrics":list(METRICS),"artist_files":files,
            "panels":panels,"merits_distillation":all(p["merits_distillation"] for p in panels.values())}
    save(output/device/"result.json",result)
    return result


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("score","report"))
    cli.add_argument("--plan",type=Path,required=True)
    cli.add_argument("--sha256",required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args=cli.parse_args();p=read(args.plan)
    if sha(args.plan)!=args.sha256 or p["schema"]!=SCHEMA or tuple(p["phases"])!=PHASES:
        raise ValueError("Supply the frozen four-phase plan")
    allowed(p)
    if any(sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items()):
        raise ValueError("A frozen input changed")
    if set(a["artist"] for a in p["replication"]) & set(a["artist"] for a in p["primary"]):
        raise ValueError("Phase panels must be artist-disjoint")
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    if args.stage=="score":collect(p,args.sha256,args.output,args.device)
    else:report(p,args.sha256,args.output,args.device)


if __name__=="__main__":
    main()
