"""Collect supervised waveform statistics, fit vocal masks and score the deployed networks."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import checkpoint, vocal_continuation_training as scoring
from . import vocal_low_rate_repeat as repeat, vocal_mask_calibration as cal
from .joint_teacher_training import configure
from .peer_readout_training import allowed, read, record_lock, save, sha

PANELS = ("historical", "transfer")
CONTRASTS = (("original","filtered"), ("repeat","filtered"), ("midpoint","filtered"),
             ("midpoint","original"), ("midpoint","repeat"), ("vocal_fit","midpoint"),
             ("joint_fit","midpoint"), ("joint_fit","vocal_fit"), ("vocal_fit","filtered"),
             ("joint_fit","filtered"), ("joint_fit","release"))


def systems(p, device):
    ref = p["vocal_endpoint"]
    if sha(ref["path"]) != ref["sha256"]:
        raise ValueError("Registered low-rate checkpoint receipt changed")
    seal = read(ref["path"])
    tracks, released_bass, drums, bass, voices = repeat.systems_for(p, seal, device)
    voices["midpoint"] = cal.midpoint({k:voices[k] for k in repeat.ARMS})
    peers = {k:checkpoint.state_sha256(m.state_dict()) for k,m in (("drums",drums),("bass",bass))}
    return (tracks, released_bass, drums, bass, voices), seal["endpoints"], peers


@torch.inference_mode()
def artist_moments(p, item, streams, seen, device, audit):
    tracks, _, drums, bass, voices = streams
    track = tracks[item["id"]]
    scoring.check_track(track, item)
    warm = p["warmup_samples"]
    dim = cal.DIM
    moments = torch.zeros(6, dim+1, dim+1, dtype=torch.float64, device=device)
    power = moments.new_zeros(6)
    active = torch.zeros(3, dtype=torch.int64, device=device)
    view = [0, 0, 1, 1, 2, 3]
    maximum = 0.
    for position, offset in enumerate(item["offsets"]):
        allowed(p)
        refs = scoring.read_audio(track, offset, p, seen)
        m, b, v, o = (refs[k].to(device) for k in ("mixture", "bass", "vocals", "other"))
        quiet = b + .25*(m-b)
        audio = torch.stack((m, quiet, v, m-v))
        d = scoring.render(drums, audio[:2], warm)
        peers = bass.render(F.pad(audio[:2], (0, 128)))
        if not torch.equal(peers.delayed_mixture[...,warm+128:], audio[:2,:,warm:]):
            raise ValueError("Filtered Bass lost physical alignment")
        v0, basis = cal.waveform_basis(voices["midpoint"], audio, warm)
        other = audio[:2,:,warm:] - ((d + peers.deployed[:,0,:,warm+128:]) + v0[:2])
        vt, ot = v[:,warm:].double(), o[:,warm:].double()
        targets = torch.stack((vt-v0[0], other[0]-ot, .25*vt-v0[1], other[1]-.25*ot,
                               vt-v0[2], -v0[3].double()))
        if audit and position == 0:
            pattern = np.tile([.04,-.025,.006], (len(cal.EDGES)-1, 1))
            pattern[1::2] *= -1
            folded = cal.fold(voices["midpoint"], pattern)
            direct = folded.render(F.pad(audio,(0,128))).deployed[:,0,:,warm+128:]
            linear = v0 + torch.einsum("d,bdct->bct", basis.new_tensor(pattern.ravel()), basis)
            torch.testing.assert_close(direct, linear, rtol=4e-5, atol=1e-5)
            torch.testing.assert_close(basis[:,::3].sum(1), v0, rtol=3e-5, atol=5e-6)
            torch.testing.assert_close(basis[:,2::3].sum(1), audio[:,:,warm:], rtol=3e-5, atol=5e-6)
            maximum = float((direct-linear).abs().max())
        x = basis.flatten(2).double()
        y = targets.flatten(1)
        n = x.size(-1)
        gram = torch.bmm(x, x.transpose(1,2)) / n
        for cond, which in enumerate(view):
            cross = torch.mv(x[which], y[cond]) / n
            moments[cond,:dim,:dim] += gram[which]
            moments[cond,:dim,-1] += cross
            moments[cond,-1,:dim] += cross
            moments[cond,-1,-1] += y[cond].square().mean()
        power += audio[:,:,warm:].double().square().mean((1,2))[view]
        truth = torch.stack((vt,ot,b[:,warm:].double()))
        active += (truth[:,:,:176400].reshape(3,2,4,44100).square().mean((1,3)) >= 1e-5).sum(1)
    return {"moments":moments.tolist(), "input_power":power.tolist(), "active":active.tolist(),
            "fold_audit_max_error": maximum if audit else None}


def collect_stats(p, digest, out, device):
    streams, ids, peers = systems(p, device)
    midpoint = checkpoint.state_sha256(streams[-1]["midpoint"].state_dict())
    seen = set()
    (out/"statistics").mkdir(parents=True, exist_ok=True)
    first = {next(i for i,r in enumerate(p["fit"]) if r["root"]==root) for root in {r["root"] for r in p["fit"]}}
    for i, item in enumerate(p["fit"]):
        allowed(p)
        f = out/"statistics"/f"{i:03d}.json"
        key = dict(item, plan_sha256=digest, midpoint_state_sha256=midpoint, endpoints=ids, peers=peers, device=device)
        if f.exists():
            if any(read(f).get(k) != v for k,v in key.items()):
                raise ValueError("A saved fitting artist differs")
        else:
            save(f, key | artist_moments(p,item,streams,seen,device,i in first))
        print("statistics", i+1, item["artist"], flush=True)


def fit(p, digest, out):
    streams, ids, peers = systems(p, "cpu")
    parent = streams[-1]["midpoint"]
    files, active = {}, []
    for i,item in enumerate(p["fit"]):
        f = out/"statistics"/f"{i:03d}.json"
        row = read(f)
        if (any(row.get(k)!=v for k,v in item.items()) or row["plan_sha256"]!=digest
                or row["endpoints"]!=ids or row["peers"]!=peers or row["device"]!=p["fit_device"]
                or row["midpoint_state_sha256"]!=checkpoint.state_sha256(parent.state_dict())):
            raise ValueError("Fitting statistics have different provenance")
        files[f.name] = sha(f)
        if min(row["active"])>0:
            active.append(row)
    arms = {}
    for arm in cal.ARMS:
        solution = cal.solve(active, arm)
        folded = cal.fold(parent, solution["coefficients"])
        arms[arm] = dict(solution, state_sha256=checkpoint.state_sha256(folded.state_dict()))
    weights = {"schema":cal.SCHEMA, "plan_sha256":digest, "endpoints":ids, "peers":peers,
               "midpoint_state_sha256":checkpoint.state_sha256(parent.state_dict()), "edges":list(cal.EDGES),
               "limits":list(cal.LIMITS), "ridge":cal.RIDGE, "files":files, "active_fit_artists":len(active), "arms":arms}
    f = out/"weights.json"
    if f.exists() and read(f)!=weights:
        raise ValueError("Refitted weights differ from the sealed endpoint")
    save(f,weights)
    print("fit", {arm:v["strength"] for arm,v in arms.items()}, flush=True)


def score(p, digest, out, device, panel, indices=None):
    streams, ids, peers = systems(p, device)
    path = out/"weights.json"
    weights_hash = sha(path)
    if read(path)["plan_sha256"] != digest:
        raise ValueError("Fitted vocal calibration belongs to a different plan")
    voices = streams[-1]
    for arm in cal.ARMS:
        voices[arm] = cal.deploy(voices["midpoint"], ids, peers, path, weights_hash, arm).to(device)
    seen = set()
    (out/panel/device).mkdir(parents=True, exist_ok=True)
    for i,item in enumerate(p[panel]):
        if indices is not None and i not in indices:
            continue
        allowed(p)
        f=out/panel/device/f"{i:03d}.json"
        key=dict(item,plan_sha256=digest,weights_sha256=weights_hash,device=device)
        if f.exists():
            if any(read(f).get(k)!=v for k,v in key.items()):
                raise ValueError("Recovered vocal transfer observation differs")
        else:
            track=streams[0][item["id"]]
            scoring.check_track(track,item)
            save(f,key | scoring.measure(p,track,item,streams,seen,device))
        print(device,panel,i+1,item["artist"],flush=True)


def report(p, digest, out, device):
    weights_hash = sha(out/"weights.json")
    panels, files = {}, {}
    for panel in PANELS:
        active=[]
        for i,item in enumerate(p[panel]):
            f=out/panel/device/f"{i:03d}.json"
            row=read(f)
            if (row["plan_sha256"]!=digest or row["weights_sha256"]!=weights_hash or row["device"]!=device
                    or any(row[k]!=v for k,v in item.items())):
                raise ValueError("Saved transfer panel changed")
            files[panel+"/"+f.name]=sha(f)
            if min(row["active"])>0:
                active.append(row)
        groups={k:np.flatnonzero([r["root"]==k for r in active]) for k in sorted({r["root"] for r in p[panel]})}
        checks={"coverage":len(groups)==2 and min(map(len,groups.values()))>=8}
        effects={}; advantage=False
        if len(groups)==2 and min(map(len,groups.values())):
            rng=np.random.default_rng(p["seed"])
            draws=np.concatenate([rng.choice(ix,(20000,len(ix))) for ix in groups.values()],axis=1)
            for arm,base in CONTRASTS:
                x=np.stack([scoring.delta(row,arm,base) for row in active])
                fields=np.c_[x[:,:2],x[:,:2].mean(1)]
                effects[arm+"_minus_"+base]={"mean_db":x.mean(0).tolist(), "median_db":np.median(x,0).tolist(),
                    "intervals_vocals_other_joint":np.quantile(fields[draws].mean(1),[.025,.975],axis=0).tolist(),
                    "by_corpus":{k:x[ix].mean(0).tolist() for k,ix in groups.items()}}
            ref=effects["joint_fit_minus_filtered"]; m=ref["mean_db"]
            base=effects["joint_fit_minus_midpoint"]; d=base["mean_db"]
            checks.update(vocals=m[0]>=.04, other=m[1]>=.03, paired_lower=min(ref["intervals_vocals_other_joint"][0][1:])>0,
                positive_corpora=all(sum(v[:2])>0 for v in ref["by_corpus"].values()), incremental=min(d[:2])>0 and base["intervals_vocals_other_joint"][0][2]>0,
                quiet=min(m[2],d[2])>=-.05, isolated=min(m[3],d[3])>=-.10, absent=max(m[4],d[4])<=.25,
                bass_exact=all(y==0 for y in [*m[5:7],*d[5:7]]), boundaries=max(*m[7:],*d[7:])<=.10)
            matched=effects["joint_fit_minus_vocal_fit"]
            advantage=matched["mean_db"][1]>0 and matched["intervals_vocals_other_joint"][0][2]>0
        panels[panel]={"active":len(active), "counts":{k:len(ix) for k,ix in groups.items()}, "effects":effects,
                       "checks":checks, "residual_objective_advantage":bool(advantage)}
    result={"plan_sha256":digest, "weights_sha256":weights_hash, "artist_files":files, "device":device,
            "metrics":scoring.METRICS,"panels":panels,"eligible_for_development":all(panels["transfer"]["checks"].values())}
    save(out/("result-"+device+".json"),result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("statistics","fit","score","report"))
    parser.add_argument("--plan",type=Path,required=True)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args=parser.parse_args()
    p=read(args.plan)
    if (sha(args.plan)!=args.sha256 or p["schema"]!=cal.SCHEMA
            or {r["artist"] for r in p["fit"]} & {r["artist"] for r in p["transfer"]}
            or any(len({r["artist"] for r in p[g]})!=len(p[g]) for g in ("fit",*PANELS))
            or any(sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Invalid vocal calibration plan, artist split or source")
    if args.stage=="statistics" and args.device!=p["fit_device"]:
        raise ValueError("Use the registered fitting device")
    allowed(p)
    configure(p["seed"], args.device if args.stage in ("score","statistics") else "cpu")
    args.output.mkdir(parents=True,exist_ok=True)
    with record_lock(args.output/"run.lock"):
        if args.stage=="statistics": collect_stats(p,args.sha256,args.output,args.device)
        elif args.stage=="fit": fit(p,args.sha256,args.output)
        elif args.stage=="report": report(p,args.sha256,args.output,args.device)
        else:
            for panel in PANELS:
                score(p,args.sha256,args.output,args.device,panel)


if __name__ == "__main__":
    main()
