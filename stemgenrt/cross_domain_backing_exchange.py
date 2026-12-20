"""Exchange commercial and studio backings while holding singer and backing exposure fixed."""
from collections import Counter
from functools import partial
import hashlib
import json
import sys

import torch

from . import accompaniment_invariant_vocals as remix
from . import balanced_residual_vocal_target as balanced
from . import bass_mask_pilot as paired
from . import checkpoint, commercial_remix_domain_training as domain
from . import continued_accompaniment_vocals as continued
from . import parallel_vocal_regret as joint
from . import shrinkage_catalogues as catalog
from . import stereo_wiener_training as study
from .joint_residual_training import check_track, read_audio
from .peer_readout_training import read, save, sha

RECIPE = paired.PairedHeadRecipe("cross-domain-backing-exchange-v1", ("within_domain","cross_domain"), ("backing_exchange",))
STEPS, LR = domain.STEPS, domain.LR
INCUMBENT = domain.INCUMBENT
ARCHIVED = "archived_commercial"
ORIGIN = "cross_domain_backing_exchange"
SCORE_PANELS = balanced.SCORE_PANELS
parameters = remix.parameters


def active(row):
    return row["commercial"] or {k:v for k,v in row.items() if k!="commercial"}


def key(clip):
    return json.dumps([clip["id"],clip["offset"],clip["partner"]["id"],clip["partner"]["offset"]],separators=(",",":"))


def exchanges(schedule, seed):
    """Pair opposite domains reciprocally at the same intervention without changing backing counts."""
    groups = {}
    for index, row in enumerate(schedule):
        a = active(row)
        source = "commercial" if row["commercial"] is not None else "studio"
        groups.setdefault((a["guard"],source),[]).append(index)
    if set(groups) != {(v,d) for v in ("vocal_absent","vocal_solo") for d in ("studio","commercial")}:
        raise ValueError("Require both interventions in both domains")
    result = {}
    for guard in ("vocal_absent","vocal_solo"):
        def ranked(domain_name):
            return sorted(groups[guard,domain_name],
                          key=lambda i: hashlib.sha256(f"{seed} {domain_name} {i}".encode()).digest())
        for i,j in zip(ranked("studio"),ranked("commercial"),strict=True):
            for own,mate in ((i,j),(j,i)):
                a, b = active(schedule[own]), active(schedule[mate])["partner"]
                if a["artist"]==b["artist"] or a["root"]==b["root"]:
                    raise ValueError("Require a different artist and different domain")
                result[key(a)] = dict(source_index=own, mate_index=mate, backing=b)
    if len(result)!=len(schedule):
        raise ValueError("The original singer and backing pairs must be distinct")
    return result


def previous(p):
    old=balanced.previous(p,schema=RECIPE.schema)
    expected=exchanges(p["schedule"],p["objective"]["exchange_seed"])
    if expected!=p["backing_exchange"] or len(expected)!=1024:
        raise ValueError("Changed cross-domain pairing")
    return old


def matched_views(singer, ordinary, foreign, guard, warm):
    # Select a common peak scale first, then render each view just once at its final scale.
    first = remix.views(singer,ordinary,guard,warm)
    second = remix.views(singer,foreign,guard,warm)
    limit = torch.minimum(first[-1],second[-1])
    local = first if torch.equal(first[-1],limit) else remix.views(singer,ordinary,guard,warm,max_output_scale=limit)
    cross = second if torch.equal(second[-1],limit) else remix.views(singer,foreign,guard,warm,max_output_scale=limit)
    if (not torch.equal(local[0][[0,2]],cross[0][[0,2]]) or not torch.equal(local[1],cross[1])
            or not torch.equal(local[2][[0,2]],cross[2][[0,2]]) or not torch.equal(local[-1],cross[-1])):
        raise ValueError("The matched natural, solo/mute or vocal target waveforms differ")
    as_state=lambda views: {"mix":views[0],"vocals":views[1],"other":views[2]}
    stats=dict(original_views_sha256=checkpoint.state_sha256(as_state(first)),
               shared_views_sha256=checkpoint.state_sha256({"natural_guard_mix":local[0][[0,2]],"vocals":local[1],"natural_guard_other":local[2][[0,2]]}),
               within_output_scale=first[-1].item(),cross_output_scale=second[-1].item(),common_output_scale=limit.item())
    return local,cross,stats


def step(p,tracks,base,students,opts,address,seen,*,incumbent,loader):
    device=next(base.parameters()).device
    if device.type!="cuda":raise RuntimeError("Backing exchange training requires CUDA")
    a=active(address);pair=p["backing_exchange"][key(a)]
    def load_clip(clip):
        if clip["root"]=="commercial_training":
            material=loader(clip)
        else:
            track=tracks[clip["id"]];check_track(track,clip)
            material=read_audio(track,clip["offset"],p|{"scored_samples":p["train_scored_samples"]},seen)
        return {k:material[k].to(device) for k in ("mixture","vocals","other")}
    singer,local,foreign=map(load_clip,(a,a["partner"],pair["backing"]))
    local_views,cross_views,stats=matched_views(singer,local,foreign,a["guard"],p["warmup_samples"])
    views,arms={},{}
    for name,waves in zip(RECIPE.arms,(local_views,cross_views),strict=True):
        row=remix.step(p,tracks,base,{name:students[name]},{name:opts[name]},a,seen,incumbent=incumbent,supervised_only=True,
                       source_sha=p["continued_source"]["checkpoint_sha256"],prepared_views=waves)
        views[name]={k:row[k] for k in ("audio_sha256","incumbent_sha256","accompaniment_scale","common_output_scale")}
        arms[name]=row["arms"][name]
    return dict(address=address,training_device=str(device),source_checkpoint_sha256=p["continued_source"]["checkpoint_sha256"],
                arms=arms,views=views,exchange=pair,matched_views=stats)


train=partial(domain.train,method=sys.modules[__name__])
deploy=partial(continued.deploy,method=sys.modules[__name__])
streaming_session=partial(continued.streaming_session,method=sys.modules[__name__])
assess=partial(domain.assess,method=sys.modules[__name__],catalogue_labels=("commercial","reference_level"))


def donors(p,d,peers,path,h):
    models=continued.donors(p,d,peers,path,h,method=sys.modules[__name__])
    ref=p["domain_control"]
    old=read(ref["plan"])|{"active_digest":ref["plan_sha256"]}
    model=domain.deploy(old,peers,ref["checkpoint"],ref["checkpoint_sha256"],ref["arm"])["vocals"]
    return models|{ARCHIVED:("parallel",model)}


def criteria(panels):
    within,cross=RECIPE.arms
    def tab(label,reference):
        return panels[label][cross+"_vs_"+reference]
    def ge(row,k,min_value):
        return row[k]["mean"] is not None and row[k]["mean"]>=min_value
    top=tab("reference_level",INCUMBENT);local=tab("reference_level",within)
    commercial=tab("commercial",INCUMBENT);studio=tab("transfer",INCUMBENT)
    vocal=top["vocals"];low=vocal["by_stratum"].get("lower_vocal_level")
    return dict(
        coverage=all(vocal["artists"].get(k,0)>=48 for k in ("lower_vocal_level","higher_vocal_level")),
        matched_vocals=ge(local,"vocals",.004) and local["vocals"]["ci975"][0]>0,
        matched_other=ge(local,"other",-.007),matched_four=ge(local,"four_stems",-.001) and local["four_stems"]["ci95"][0]>=-.004,
        joint_vocals=ge(top,"vocals",0) and vocal["ci95"][0]>=-.006 and low is not None and low>=-.005,
        joint_four=ge(top,"four_stems",.004) and top["four_stems"]["ci95"][0]>0,
        joint_other=ge(top,"other",.015) and top["other"]["ci95"][0]>0,
        commercial=ge(commercial,"vocals",-.003) and ge(commercial,"other",.015) and ge(commercial,"four_stems",.003)
                   and ge(tab("commercial",within),"vocals",.002),
        studio=ge(studio,"vocals",-.004) and ge(studio,"other",-.005) and ge(studio,"four_stems",-.003),
        guards=all(t[k]["mean"] is None or ge(t,k,-.05) for t in (top,commercial,studio) for k in study.KINDS[1:]),
        stems=all(t["drums"]["mean"]==t["bass"]["mean"]==0. for t in (top,commercial,studio)),per_hop_bounds=True)


def report(p,d,out):
    ref=p["domain_control"];old=torch.load(ref["checkpoint"],map_location="cpu",weights_only=True)
    raw=torch.load(out/"paired.pt",map_location="cpu",weights_only=True)
    within,cross=RECIPE.arms
    lower=0
    used=Counter()
    for i,(row,prior) in enumerate(zip(raw["history"],old["history"],strict=True)):
        a=active(row["address"]);pair=p["backing_exchange"][key(a)];stats=row["matched_views"]
        baseline=prior["views"][ref["arm"]]
        if (row["address"]!=prior["address"] or row["exchange"]!=pair or pair["source_index"]!=i
                or stats["original_views_sha256"]!=baseline["audio_sha256"] or stats["within_output_scale"]!=baseline["common_output_scale"]
                or row["views"][within]["accompaniment_scale"]!=baseline["accompaniment_scale"]
                or any(v["common_output_scale"]!=min(stats["within_output_scale"],stats["cross_output_scale"]) for v in row["views"].values())):
            raise ValueError("A frozen original view, partner or exposure changed")
        lower+=int(stats["common_output_scale"]<stats["within_output_scale"])
        used[(pair["backing"]["id"],pair["backing"]["offset"])]+=1
    expected=Counter((v["partner"]["id"],v["partner"]["offset"]) for v in map(active,p["schedule"]))
    if used!=expected:raise ValueError("Backing exposure counts differ")
    arms=("parallel",INCUMBENT,ARCHIVED,within,cross)
    pairs=[(a,b) for a in arms for b in ("teacher","parent")]+[(a,b) for a in (within,cross) for b in ("parallel",INCUMBENT,ARCHIVED)]
    pairs.extend([(cross,within),(ARCHIVED,INCUMBENT),(INCUMBENT,"parallel"),("teacher","parent")])
    panels,files,cov,cert=study.summarize_results(p,d,out,arms,pairs)
    held,c2,f2,tails=catalog.summarize(p,d,out,arms,pairs,labels=("commercial","reference_level"));panels.update(held)
    checks=criteria(panels);ok=all(checks.values())
    save(out/"result.json",dict(plan_sha256=d,endpoint_sha256=sha(out/"endpoint.json"),panels=panels,files=files|f2,coverage=cov|c2,
        certificates=cert,vocal_tails=tails,criteria={cross:checks},qualified_arms={cross:ok},qualifies=ok,fit_device="cuda:0",
        exchange=dict(rows=len(raw["history"]),reciprocal_pairs=len(raw["history"])//2,distinct_backing_crops=len(used),
                      within_scale_reduced=lower,all_original_views_exact=True)))


if __name__=="__main__":
    joint.main(sys.modules[__name__])
