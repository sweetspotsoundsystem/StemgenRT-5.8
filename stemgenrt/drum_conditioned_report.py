"""Compare aligned full-song errors for actual drum estimates, controls and reference drums."""
import math

import numpy as np

from .peer_readout_training import read,save,sha

COMPARISONS=(("second_pass","parent"),("second_pass","direct"),("direct","parent"),("reference_drums","parent"))
NAMES=("drums","bass","vocals","other")


def per_artist(row,candidate,base):
    w=row["song"];a=w["errors"][candidate];b=w["errors"][base]
    db=lambda old,new:10*math.log10(max(1e-24,old)/max(1e-24,new))
    metrics={s:(db(b[i],a[i]) if w["signal"][i]>2e-5*w["frames"] else None) for i,s in enumerate(NAMES)}
    metrics["four_stems"]=float(np.mean(list(metrics.values()))) if all(v is not None for v in metrics.values()) else None
    for k in ("solo","absent"):
        active=[g[k] for g in row["guards"] if g[k]["mix_energy"]>2e-5*g[k]["frames"]]
        metrics[k]=db(*(math.fsum(v["errors"][j][1] for v in active) for j in (base,candidate))) if active else None
    return metrics


def cohort(docs,seed,*,comparisons=COMPARISONS):
    reports={}
    for a,b in comparisons:
        data=[(d["item"]["root"],per_artist(d,a,b)) for d in docs];table={}
        for metric in data[0][1]:
            groups={root:np.array([v[metric] for r,v in data if r==root and v[metric] is not None])
                    for root in sorted({r for r,_ in data})}
            n={k:len(v) for k,v in groups.items()}
            if min(n.values())==0:table[metric]=dict(artists=n,mean=None,ci95=[None,None]);continue
            rng=np.random.default_rng(seed)
            boot=[v[rng.integers(len(v),size=(20000,len(v)))].mean(1) for v in groups.values()]
            table[metric]=dict(artists=n,mean=float(np.mean([v.mean() for v in groups.values()])),
                               ci95=np.quantile(np.mean(boot,axis=0),[.025,.975]).tolist())
        reports[a+"_vs_"+b]=table
    return reports


def report(p,digest,out):
    endpoint=out/"endpoint.json";end=read(endpoint)
    if end["plan_sha256"]!=digest or sha(out/"calibration.pt")!=end["checkpoint_sha256"]:raise ValueError("Calibration changed")
    panels={};files={};coverage={}
    for label in ("development","transfer"):
        docs=[]
        for i,item in enumerate(p[label]):
            f=out/label/f"{i:03}.json";x=read(f)
            if x["item"]!=item or x["plan_sha256"]!=digest or x["endpoint_sha256"]!=sha(endpoint) or x["device"]!="cuda:0":
                raise ValueError("Incomplete full-song evidence")
            docs.append(x);files[label+"/"+f.name]=sha(f)
        panels[label]=cohort(docs,p["seed"])
        coverage[label]=dict(songs=len(docs),frames=sum(x["song"]["frames"] for x in docs))
    b=panels["transfer"]["second_pass_vs_parent"];control=panels["transfer"]["second_pass_vs_direct"];dev=panels["development"]["second_pass_vs_parent"]
    def v(table,key,lower=False):
        value=table[key]["ci95"][0] if lower else table[key]["mean"]
        return -math.inf if value is None else value
    checks=dict(bass_gain=v(b,"bass")>=.10 and v(b,"bass",True)>0,beats_direct=v(control,"bass",True)>0,
                other=v(b,"other")>=0,full_mix=v(b,"four_stems")>=0,development=v(dev,"bass")>=0,
                isolated_bass=v(b,"solo")>=-.10,absent_bass=v(b,"absent")>=-.10)
    save(out/"result.json",dict(plan_sha256=digest,endpoint_sha256=sha(endpoint),files=files,panels=panels,
         coverage=coverage,criteria=checks,qualifies=all(checks.values()),weights=end["weights"],fit_device=end["device"]))
    print(coverage,checks,flush=True)
