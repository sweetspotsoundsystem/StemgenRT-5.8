"""Compare the native release, its symmetry projections and both single-pass vocal students."""
import numpy as np

from . import checkpoint, data, vocal_continuation_training as scoring, vocal_symmetry as method
from .mask_teacher_training import render
from .peer_readout_training import allowed,read,save,sha
from .vocal_symmetry_training import systems

PANELS=("transfer","development")
CONTRASTS=(("polarity","filtered"),("exchange","filtered"),("group","filtered"),
           ("group","polarity"),("group","exchange"),("reference","filtered"),
           ("distilled","filtered"),("distilled","reference"),("distilled","group"),("distilled","release"))


def score(p,digest,out,device,panel,indices=None):
    tracks,rb,d,b,parent=systems(p,device)
    if panel=="development":
        m=p["valid"]
        corpus=data.load_manifest(m["path"],expected_split="valid",expected_sha256=m["sha256"],verify_audio_hashes=False)
        tracks={t.track_id:t for t in corpus.tracks}
    receipt=out/"endpoint.json";end=read(receipt)
    path=out/"checkpoint.pt"
    if end["plan_sha256"]!=digest or sha(path)!=end["checkpoint_sha256"]:
        raise ValueError("Unrecognized vocal student checkpoint")
    students={k:method.deploy(parent,p["peers"],path,end["checkpoint_sha256"],k).to(device) for k in method.RECIPE.arms}
    if {k:checkpoint.state_sha256(m.state_dict()) for k,m in students.items()}!=end["states"]:
        raise ValueError("Student state differs from original training")
    roles={k:parent for k in ("filtered","polarity","exchange","group")}|students
    streams=(tracks,rb,d,b,roles)
    def estimates(audio,warm):
        return method.projected_views(parent,audio,warm)|{k:render(m,audio,warm) for k,m in students.items()}
    folder=out/panel/device;folder.mkdir(parents=True,exist_ok=True)
    seen=set();endpoint=sha(receipt)
    for i,item in enumerate(p[panel]):
        if indices is not None and i not in indices:continue
        allowed(p)
        f=folder/f"{i:03d}.json";key=dict(item,plan_sha256=digest,endpoint_sha256=endpoint,device=device)
        if f.exists():
            if any(read(f).get(k)!=v for k,v in key.items()):raise ValueError("Saved vocal artist observation differs")
        else:
            t=tracks[item["id"]];scoring.check_track(t,item)
            save(f,key|scoring.measure(p,t,item,streams,seen,device,render_vocals=estimates))
        print(device,panel,i+1,item["artist"],flush=True)


def quality(panel,counts,effects,role):
    e=effects[role+"_minus_filtered"];avg=e["mean_db"];lower=e["intervals_vocals_other_joint"][0]
    required=(.04,.03) if panel=="transfer" else (0.,0.)
    checks={"coverage":len(counts)==(2 if panel=="transfer" else 1) and min(counts.values())>=(8 if panel=="transfer" else 10),
            "vocals":avg[0]>0 and avg[0]>=required[0], "other":avg[1]>0 and avg[1]>=required[1],
            "paired_intervals":min(lower[1:])>0, "corpora":all(sum(x[:2])>0 for x in e["by_corpus"].values()),
            "quiet":avg[2]>=-.05, "isolated":avg[3]>=-.10, "absent":avg[4]<=.25,
            "bass_exact":all(v==0 for v in avg[5:7]), "boundaries":max(avg[7:])<=.10}
    if role=="distilled":
        match=effects["distilled_minus_reference"]
        checks["matched"]=match["mean_db"][1]>0 and match["intervals_vocals_other_joint"][0][2]>0
    return checks


def report(p,digest,out,device, *, roles=("group","distilled"), contrasts=CONTRASTS):
    endpoint=sha(out/"endpoint.json")
    panels,files={},{}
    for panel in PANELS:
        rows=[]
        for i,item in enumerate(p[panel]):
            f=out/panel/device/f"{i:03d}.json";r=read(f)
            if (any(r.get(k)!=v for k,v in item.items()) or r["endpoint_sha256"]!=endpoint
                    or r["plan_sha256"]!=digest or r["device"]!=device):
                raise ValueError("Incomplete or differently registered symmetry measurements")
            files[panel+"/"+f.name]=sha(f)
            if min(r["active"])>0:rows.append(r)
        groups={k:np.flatnonzero([r["root"]==k for r in rows]) for k in sorted({r["root"] for r in p[panel]})}
        counts={k:len(v) for k,v in groups.items()}
        effects={};checks={k:{"coverage":False} for k in roles}
        if counts and min(counts.values())>0:
            rng=np.random.default_rng(p["seed"])
            draw=np.concatenate([rng.choice(ix,(20000,len(ix))) for ix in groups.values()],axis=1)
            for a,b in contrasts:
                x=np.stack([scoring.delta(r,a,b) for r in rows])
                fields=np.c_[x[:,:2],x[:,:2].mean(1)]
                effects[a+"_minus_"+b]={"mean_db":x.mean(0).tolist(),"median_db":np.median(x,0).tolist(),
                   "positive_vocals_other":(x[:,:2]>0).sum(0).tolist(),"by_corpus":{k:x[ix].mean(0).tolist() for k,ix in groups.items()},
                   "intervals_vocals_other_joint":np.quantile(fields[draw].mean(1),[.025,.975],axis=0).tolist()}
            checks={k:quality(panel,counts,effects,k) for k in roles}
        panels[panel]={"active":len(rows),"counts":counts,"effects":effects,"checks":checks}
    result={"plan_sha256":digest,"endpoint_sha256":endpoint,"device":device,"artist_files":files,"metrics":scoring.METRICS,
            "panels":panels,"qualifies":{arm:all(all(panels[g]["checks"][arm].values()) for g in PANELS) for arm in roles}}
    save(out/("result-"+device+".json"),result)
    return result
