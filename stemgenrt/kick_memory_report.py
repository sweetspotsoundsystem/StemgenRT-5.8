"""Paired artist-level effects and predeclared decision for causal kick memory."""
import numpy as np

from . import fader_null as fader
from .kick_memory_evaluation import PAIRS, ROLES
from .peer_readout_training import read, save, sha

METRICS=(*fader.SOURCES,"bass_drums",*("solo_"+s for s in fader.SOURCES),"wrong_null","bass_null")


def db(before,after):
    return float(10*np.log10(max(float(before),1e-20)/max(float(after),1e-20)))


def artist(row,candidate,reference,frames):
    song=row["song"];older=song["errors"][reference];new=song["errors"][candidate]
    ordinary=[db(a,b) if s/(2*song["frames"])>1e-5 else None for a,b,s in zip(older,new,song["signal"],strict=True)]
    joint=(ordinary[0] + ordinary[1]) / 2 if None not in ordinary[:2] else None
    values=[*ordinary,joint]
    for i in range(4):
        enabled=[r for r in row["probes"] if r["signal"][i]/(2*frames)>1e-5]
        values.append(db(*(sum(r["outputs"][role]["solo_errors"][i] for r in enabled)
                           for role in (reference,candidate))) if enabled else None)
    active=[r for r in row["probes"] if r["event"]]
    for stems in ((0,2,3),(1,)):
        values.append(db(*(sum(sum(r["outputs"][role]["null"]["error_energy"][i] for i in stems) for r in active)
                           for role in (reference,candidate))) if active else None)
    return dict(zip(METRICS,values,strict=True))


def aggregate(rows,plan):
    roots=sorted({r["item"]["root"] for r in rows});table={}
    for candidate,reference in PAIRS:
        values=[(r["item"]["root"],artist(r,candidate,reference,plan["scored_samples"])) for r in rows]
        rng=np.random.default_rng(plan["seed"]);metrics={}
        for key in METRICS:
            means={};counts={};reps=[]
            for root in roots:
                a=np.array([m[key] for k,m in values if k==root and m[key] is not None])
                counts[root]=len(a)
                if len(a):
                    means[root]=float(a.mean())
                    reps.append(a[rng.integers(len(a),size=(20000,len(a)))].mean(axis=1))
            valid=len(means)==len(roots)
            metrics[key]=dict(mean=float(np.mean(list(means.values()))) if valid else None,
                ci95=np.percentile(np.mean(reps,axis=0),[2.5,97.5]).tolist() if valid else [None,None],
                counts=counts,corpus_means=means,improved_artists=sum(m[key] is not None and m[key]>0 for _,m in values))
        table[candidate+"_vs_"+reference]=metrics
    return table


def criteria(table,plan):
    baseline=table["same_vs_original"];foreign=table["same_vs_foreign"]
    def above(metric,threshold,*,low=False):
        x=metric["ci95"][0] if low else metric["mean"]
        return x is not None and (x>threshold if low else x>=threshold)
    return dict(joint_target=above(baseline["bass_drums"],plan["joint_target_db"]),
        superior_to_original=above(baseline["bass_drums"],0,low=True),superior_to_foreign=above(foreign["bass_drums"],0,low=True),
        both_stems_preserved=all(above(baseline[k],0) for k in ("bass","drums")),
        solo_sources=all(above(baseline["solo_"+k],-plan["solo_limit_db"]) for k in fader.SOURCES))


def coverage(rows):
    songs=[r["song"] for r in rows]
    total=lambda k:sum(s[k] for s in songs)
    hops=total("hops");frames=total("frames")
    return dict(songs=len(rows),frames=frames,hours=frames/(44100*3600),eligible_fader_edits=sum(bool(x["event"]) for r in rows for x in r["probes"]),
        songs_with_templates=sum(s["clean_hits"]>0 for s in songs),clean_hits=total("clean_hits"),onsets=total("onsets"),
        percent_hops_with_earlier_template=100*total("hops_with_memory")/hops,ambiguous_hops=total("ambiguous_hops"),
        matched_hops=np.sum([s["matched_hops"] for s in songs],axis=0).tolist(),
        percent_samples_corrected=(100*np.sum([s["wet_samples"] for s in songs],axis=0)/frames).tolist(),
        applied_correction_energy=np.sum([s["correction_energy"] for s in songs],axis=0).tolist(),
        median_first_template_seconds=float(np.median([s["first_template_after_samples"]/44100 for s in songs if s["clean_hits"]])) if total("clean_hits") else None,
        average_foreign_level_gap_db=sum(s["clean_hits"]*s["foreign_commit_level_gap_db"] for s in songs)/max(total("clean_hits"),1))


def report(plan,digest,out):
    panels={};counts={};files={};gates={}
    for panel in ("development","transfer"):
        rows=[]
        for i,item in enumerate(plan[panel]):
            file=out/panel/f"{i:03}.json";r=read(file)
            if r["item"]!=item or r["plan_sha256"]!=digest:raise ValueError("Different panel or plan")
            rows.append(r);files[panel+"/"+file.name]=sha(file)
        panels[panel]=aggregate(rows,plan);counts[panel]=coverage(rows);gates[panel]=criteria(panels[panel],plan)
    qualifies=all(gates["transfer"].values())
    save(out/"result.json",dict(plan_sha256=digest,roles=list(ROLES),panels=panels,coverage=counts,criteria=gates,
        qualifies=qualifies,files=files,donor_inventory_sha256=sha(out/"donor-inventory.json"),optimizer_updates=0))
    print("Complete",counts,gates,flush=True)
