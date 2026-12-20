"""Compare a fixed pair of trained Bass heads on full songs and source-specific interventions."""
import math

import numpy as np
import torch

from . import fader_evaluation as ordinary, source_consistency as method
from .peer_readout_training import allowed, read, save, sha


@torch.inference_mode()
def challenge(plan, tracks, item, groups, seen, device):
    addresses = plan["challenge"][item["id"]]
    outcomes = []
    for address in addresses:
        allowed(plan)
        waves,truth,active,gain = method.inputs(plan,tracks,address,seen)
        waves,truth,active = waves[:4].to(device),truth[:4].to(device),active.to(device)
        power = float(truth[:,:,active].double().square().mean())
        count = int(active.sum())*2
        errors = {}
        components = {}
        for role,peers in groups.items():
            output = method.render_bass(peers["bass"],waves,plan["warmup_samples"])
            errors[role] = float(method.contrast_energy(output,active,plan["method"])) * count
            if plan["method"] == "polarity":
                fixed,drums,both,bass = method.polarity_components(output[:,:,active])
                residuals = (fixed,drums,both,bass-truth[0,:,active].double())
                components[role] = {k:float(v.square().sum()) for k,v in zip(method.POLARITY_COMPONENTS,residuals,strict=True)}
        row = dict(address=address,scored_values=count,reference_power=power,common_gain=gain,errors=errors)
        if components:
            row["components"] = components
        outcomes.append(row)
    return outcomes


def compare_rows(rows,candidate,baseline,seed):
    by_corpus = {}
    has_components = any("components" in entry for r in rows for entry in r["challenge"])
    for row in rows:
        domain = row["item"]["root"]
        effects = ordinary.effects(row,candidate,baseline)
        vals = {k:effects[k] for k in ("bass_sdr","drums_sdr","vocals_sdr","other_sdr","four_stem_sdr","bass_solo","bass_absent")}
        vals["drums_bass_sdr"] = (.5*(vals["bass_sdr"]+vals["drums_sdr"])
                                  if vals["bass_sdr"] is not None and vals["drums_sdr"] is not None else None)
        active = [q for q in row["challenge"] if q["reference_power"]>1e-5 and q["scored_values"]>0]
        def error(role):
            return math.fsum(x["errors"][role] for x in active)
        vals["contrast_reduction"] = ordinary.gain(error(baseline),error(candidate)) if active else None
        if has_components:
            for component in method.POLARITY_COMPONENTS:
                def summed(role):
                    return math.fsum(x["components"][role][component] for x in active)
                vals[component] = ordinary.gain(summed(baseline),summed(candidate)) if active else None
        by_corpus.setdefault(domain,[]).append(vals)
    result = {}
    for key in next(iter(by_corpus.values()))[0]:
        strata = {name:np.asarray([v[key] for v in vals if v[key] is not None]) for name,vals in sorted(by_corpus.items())}
        available = {name:len(vals) for name,vals in strata.items()}
        if min(available.values())==0:
            result[key] = dict(mean=None,ci95=[None,None],artists=available)
            continue
        rng = np.random.default_rng(seed)
        means = [vals[rng.integers(len(vals),size=(20000,len(vals)))].mean(axis=1) for vals in strata.values()]
        result[key] = dict(mean=float(np.mean([v.mean() for v in strata.values()])),
                           ci95=np.quantile(np.mean(means,axis=0),[.025,.975]).tolist(),artists=available)
    return result


def report(plan,digest,out):
    endpoint = out/"endpoint.json"
    end = read(endpoint)
    if end["plan_sha256"]!=digest or end["checkpoint_sha256"]!=sha(out/"paired.pt"):
        raise ValueError("Evaluation requires the completed paired checkpoint")
    panels,files,totals = {},{},{}
    for panel in ("development","transfer"):
        rows = []
        for i,item in enumerate(plan[panel]):
            path = out/panel/"cuda"/f"{i:03}.json"
            row = read(path)
            if (row["item"]!=item or row["plan_sha256"]!=digest or row["endpoint_sha256"]!=sha(endpoint) or
                    row["device"]!="cuda:0" or [q["address"] for q in row["challenge"]]!=plan["challenge"][item["id"]]):
                raise ValueError("Incomplete or mismatched artist evidence")
            if plan["method"] == "polarity" and any("components" not in entry for entry in row["challenge"]):
                raise ValueError("Missing a registered polarity component")
            for k in ("supervised","difference"):
                if any(row["song"]["errors"][k][j]!=row["song"]["errors"]["parent"][j] for j in (0,2)):
                    raise ValueError("A frozen Drums or Vocals waveform changed")
            files[panel+"/"+path.name]=sha(path)
            row["probe_frames"] = plan["scored_samples"]
            rows.append(row)
        panels[panel] = {a+"_vs_"+b:compare_rows(rows,a,b,plan["seed"]) for a,b in ordinary.PAIRS}
        totals[panel]=dict(songs=len(rows),frames=sum(r["song"]["frames"] for r in rows),
                           source_challenges=sum(len(r["challenge"]) for r in rows))
    transfer=panels["transfer"]; parent=transfer["difference_vs_parent"]; ctrl=transfer["difference_vs_supervised"]
    dev=panels["development"]["difference_vs_parent"];limits=plan["thresholds"]
    def value(table,name,lower=False):
        r=table[name];v=r["ci95"][0] if lower else r["mean"]
        return v if v is not None else -math.inf
    criteria=dict(
        full_song_bass=value(parent,"bass_sdr")>=limits["bass_gain"] and value(parent,"bass_sdr",True)>0 and value(ctrl,"bass_sdr",True)>0,
        full_song_drums_and_bass=value(parent,"drums_bass_sdr")>=limits["drums_bass_gain"],
        full_song_other=value(parent,"other_sdr")>=0 and value(parent,"four_stem_sdr")>0,
        source_response=value(parent,"contrast_reduction")>=limits["contrast_gain"] and value(ctrl,"contrast_reduction",True)>0,
        coverage=min(parent["contrast_reduction"]["artists"].values())>=limits["artists_per_transfer_corpus"],
        isolated_bass=value(parent,"bass_solo")>=limits["solo_floor"],
        absent_bass=value(parent,"bass_absent")>=limits["absent_floor"],
        development=value(dev,"bass_sdr")>=0 and value(dev,"contrast_reduction")>=0)
    result=dict(plan_sha256=digest,endpoint_sha256=sha(endpoint),method=plan["method"],panels=panels,
                coverage=totals,files=files,criteria=criteria,qualifies=all(criteria.values()))
    save(out/"result-cuda.json",result)
    print(plan["method"],totals,criteria,flush=True)
