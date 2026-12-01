"""Seal the matched trajectories and measure prespecified vocal weight contrasts on real recordings."""
import argparse
from pathlib import Path

import numpy as np

from . import checkpoint, data, vocal_mask_training, vocal_objective_transport as method
from . import vocal_continuation_training as scoring
from .joint_teacher_training import configure
from .peer_readout_training import allowed, read, record_lock, save, sha

PANELS = ("anchor", "transfer", "development")
CONTRASTS = (("midpoint","filtered"), ("forward","filtered"), ("forward","midpoint"),
             ("half","midpoint"), ("reverse","midpoint"), ("forward","reverse"), ("forward","release"))


def networks(p):
    streams, ids, peers = vocal_mask_training.systems(p, "cpu")
    tracks, rb, drums, bass, voices = streams
    for k in ("original","repeat"):
        del voices[k]
    seal = p["trained_endpoint"]
    if sha(seal["path"]) != seal["sha256"]:
        raise ValueError("Matched trainer receipt changed")
    matched = read(seal["path"])
    models, refs = method.load_pair(voices["midpoint"], ids, peers, matched["checkpoints"])
    if refs != matched["arms"] or matched["matched_steps"] != method.training.STEPS:
        raise ValueError("Trained vocals differ from their supervised arms")
    new = {k:method.compose(voices["midpoint"], models, refs, k) for k in method.SCALES}
    stats = method.direction_statistics(voices["midpoint"], models)
    return (tracks, rb, drums, bass, voices | new), refs, stats


def seal(p, digest, out):
    trajectories = p["journals"]
    for refs in trajectories.values():
        if any(sha(r["path"]) != r["sha256"] for r in refs):
            raise ValueError("A registered training journal changed")
    sequence = method.matched_journals(*([r["path"] for r in trajectories[a]] for a in method.training.ARMS))
    receipt = read(p["trained_endpoint"]["path"])
    if sequence != receipt["matched_sequence_sha256"]:
        raise ValueError("The journal comparison differs from the recorded training sequence")
    streams, refs, stats = networks(p)
    record = {"schema":method.SCHEMA, "plan_sha256":digest, "training":refs, "matched_sequence_sha256":sequence,
              "scales":method.SCALES, "direction":stats,
              "vocal_states":{k:checkpoint.state_sha256(m.state_dict()) for k,m in streams[-1].items()}}
    path = out/"endpoint.json"
    if path.exists() and read(path) != record:
        raise ValueError("Reconstructed objective-transport endpoint differs")
    save(path, record)


def score(p, digest, out, device, panel, indices=None):
    endpoint = out/"endpoint.json"
    proof = read(endpoint)
    streams, refs, _ = networks(p)
    voices = streams[-1]
    if (proof["plan_sha256"] != digest or proof["training"] != refs
            or proof["vocal_states"] != {k:checkpoint.state_sha256(m.state_dict()) for k,m in voices.items()}):
        raise ValueError("Streaming models differ from the confirmed weight contrasts")
    tracks, released, drums, bass, _ = streams
    if panel == "development":
        valid = p["valid"]
        corpus = data.load_manifest(valid["path"], expected_sha256=valid["sha256"], expected_split="valid", verify_audio_hashes=False)
        tracks = {t.track_id:t for t in corpus.tracks}
    streams = (tracks, released.to(device), drums.to(device), bass.to(device), {k:m.to(device) for k,m in voices.items()})
    folder = out/panel/device
    folder.mkdir(parents=True, exist_ok=True)
    seen = set()
    endpoint_hash = sha(endpoint)
    for i,item in enumerate(p[panel]):
        if indices is not None and i not in indices:
            continue
        allowed(p)
        f = folder/f"{i:03d}.json"
        key = dict(item, plan_sha256=digest, endpoint_sha256=endpoint_hash, device=device)
        if f.exists():
            if any(read(f).get(k) != v for k,v in key.items()):
                raise ValueError("Saved artist measurement differs from registration")
        else:
            track = tracks[item["id"]]
            scoring.check_track(track,item)
            save(f,key | scoring.measure(p,track,item,streams,seen,device))
        print(device, panel, i+1, item["artist"], flush=True)


def decisions(panel, counts, effects):
    a,b,s = [effects[k]["mean_db"] for k in ("forward_minus_filtered","forward_minus_midpoint","forward_minus_reverse")]
    ref, mid = effects["forward_minus_filtered"],effects["forward_minus_midpoint"]
    checks = {"coverage": (len(counts)==1 and min(counts.values())>=10 if panel=="development"
                           else len(counts)==2 and min(counts.values())>=8),
              "positive_vs_filtered":min(a[:2])>0, "other_vs_midpoint":b[1]>0,
              "quiet":min(a[2],b[2])>=-.05, "solo":min(a[3],b[3])>=-.10, "absent":max(a[4],b[4])<=.25,
              "bass_exact":all(v==0 for v in a[5:7]+b[5:7]), "boundaries":max(a[7:]+b[7:])<=.10}
    if panel=="transfer":
        checks.update(vocals=a[0]>=.04, other=a[1]>=.03, interval=min(ref["intervals_vocals_other_joint"][0][1:])>0,
            positive_corpora=all(sum(v[:2])>0 for v in ref["by_corpus"].values()),
            direction=b[1]>=.01 and b[0]>=-.02 and mid["intervals_vocals_other_joint"][0][1]>0 and s[1]>0)
    if panel=="development":
        checks.update(positive_paired_joint=ref["intervals_vocals_other_joint"][0][2]>0, vocals_vs_midpoint=b[0]>=-.02)
    return checks


def report(p,digest,out,device):
    endpoint = sha(out/"endpoint.json")
    panels, files = {}, {}
    for panel in PANELS:
        rows = []
        for i,item in enumerate(p[panel]):
            f = out/panel/device/f"{i:03d}.json"
            r = read(f)
            if (any(r.get(k)!=v for k,v in item.items()) or r["endpoint_sha256"]!=endpoint
                    or r["plan_sha256"]!=digest or r["device"]!=device):
                raise ValueError("Saved objective transport measurement differs")
            files[panel+"/"+f.name] = sha(f)
            if min(r["active"])>0:
                rows.append(r)
        groups = {k:np.flatnonzero([r["root"]==k for r in rows]) for k in sorted({r["root"] for r in p[panel]})}
        counts = {k:len(v) for k,v in groups.items()}
        effects, checks = {}, {"coverage":False}
        if counts and min(counts.values())>0:
            rng = np.random.default_rng(p["seed"])
            draw = np.concatenate([rng.choice(ix,(20000,len(ix))) for ix in groups.values()],axis=1)
            for arm,base in CONTRASTS:
                x = np.stack([scoring.delta(r,arm,base) for r in rows])
                fields = np.c_[x[:,:2],x[:,:2].mean(1)]
                effects[arm+"_minus_"+base] = {"mean_db":x.mean(0).tolist(),"median_db":np.median(x,0).tolist(),
                    "positive_vocals_other":(x[:,:2]>0).sum(0).tolist(),
                    "by_corpus":{k:x[ix].mean(0).tolist() for k,ix in groups.items()},
                    "intervals_vocals_other_joint":np.quantile(fields[draw].mean(1),[.025,.975],axis=0).tolist()}
            checks = decisions(panel,counts,effects)
        panels[panel] = {"active":len(rows),"counts":counts,"effects":effects,"checks":checks}
    result = {"plan_sha256":digest,"endpoint_sha256":endpoint,"device":device,"artist_files":files,
              "metrics":scoring.METRICS,"panels":panels,
              "eligible_for_full_songs":all(all(panels[g]["checks"].values()) for g in ("transfer","development"))}
    save(out/("result-"+device+".json"),result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("seal","score","report"))
    parser.add_argument("--plan",type=Path,required=True)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args=parser.parse_args()
    p=read(args.plan)
    if (sha(args.plan)!=args.sha256 or p["schema"]!=method.SCHEMA
            or any(len({r["artist"] for r in p[k]})!=len(p[k]) for k in PANELS)
            or {r["artist"] for r in p["anchor"]}&{r["artist"] for r in p["transfer"]}
            or any(sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Invalid objective transport study, source, or artist split")
    allowed(p)
    configure(p["seed"],args.device if args.stage=="score" else "cpu")
    args.output.mkdir(parents=True,exist_ok=True)
    with record_lock(args.output/"run.lock"):
        if args.stage=="seal":seal(p,args.sha256,args.output)
        elif args.stage=="report":report(p,args.sha256,args.output,args.device)
        else:
            for panel in PANELS:score(p,args.sha256,args.output,args.device,panel)
