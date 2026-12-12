"""Measure whether selective polarity reversals add information to the offset ensemble."""
import argparse
import math
from pathlib import Path

import torch

from . import phase_carrier_data as grid, signed_remix as change, rhythm_measurements as metrics
from .peer_readout_training import allowed, read, record_lock, save, sha
from .recurrent_history import hash_audio
from .reverse_context_fusion_training import Renderer
from .rhythm_frozen import configure_gpu, read_song

SCHEMA = "signed-remix-response-v1"
SEED = 2026121213
METHODS = (*change.METHODS, "reference")
KEYS = ("single","parent",*("raw_"+k for k in METHODS),*("safe_"+k for k in METHODS))
PROOF = grid.LENGTH // change.BLOCK * 8
REFERENCES = ("parent","safe_polarity")
VIEWS = ("studio","commercial")
REAL = ("rhythm","coded","mirror","blend")


def validate(p, path, digest):
    opts = p["objective"]
    if (sha(path) != digest or p["schema"] != SCHEMA or p["seed"] != SEED
            or p["score_device"] != "cuda" or p["fit_device"] is not None or p["optimizer_updates"]
            or opts["samples"] != [grid.LENGTH, grid.START, grid.END] or opts["primary"] != "coded"
            or opts["signs"] != [list(t) for t in change.SIGNS] or opts["methods"] != list(METHODS)
            or opts["block"] != change.BLOCK or opts["offsets"] != list(change.ensemble.OFFSETS)
            or len(p["artists"]) != 70 or len({s["artist"] for s in p["artists"]}) != 70):
        raise ValueError("Incorrect signed-remix plan")
    allowed(p)
    for f,h in (p["source_bindings"] | p["input_bindings"]).items():
        if sha(f) != h:
            raise ValueError("Changed input "+str(f))


def certify(x, parent, value):
    """Use a different reduction order and check a second inward margin."""
    change.require_stems(x,parent)
    change.require_stems(x,value)
    def split(a):
        return a.unflatten(-1, (-1,change.BLOCK))
    modified = split(parent != value).any(-1).any(1)
    for y in (0.,x.double()):
        def distance(z):
            return split(z.double()-y).square().sum(-1).sum(1)
        a,b = distance(parent),distance(value)
        if not ((b <= a) & (~modified | (b <= a*(1.-2.**-38)))).all():
            raise ArithmeticError("Incorrect inward protection")
    return int(modified.any(0).sum().item())


def measure(dry,truth,render):
    single,parent = change.baseline(dry,render)
    odd = change.two_polarities(dry,render,single)
    signed = change.recode(dry,parent,render)
    raw = change.proposals(dry,parent,odd,signed)
    estimates = dict(single=single,parent=parent)
    proofs = {}
    # Finish every mixture-only estimate before constructing any reference probe.
    def keep(key,trial):
        estimates["raw_"+key] = trial
        final, proof = change.protect(dry,parent,trial)
        if (certify(dry,parent,final)!=proof["changed_blocks"] or proof["source_inequalities"]!=PROOF
                or proof["violations"]!=0):
            raise ArithmeticError("Invalid stereo certificate")
        estimates["safe_"+key] = final
        proofs[key] = proof
    for key in change.METHODS:
        keep(key,raw[key])
    d,b,v = truth[:3]
    closed = torch.stack((d,b,v,dry-((d+b)+v)))
    ideal = change.recode(dry,closed,render)
    keep("reference", change.candidate(dry,parent,ideal.mean(0)-odd))
    sl = slice(grid.START,grid.END)
    target = truth[...,sl].double()
    errors = {k:metrics.power(estimates[k][...,sl].double()-target).tolist() for k in KEYS}
    waveforms = {k:hash_audio(estimates[k]) for k in KEYS}
    return dict(mix=metrics.power(dry[:,sl]).item(),target=metrics.power(target).tolist(),
                errors=errors,certificates=proofs,output_sha256=waveforms,exact_residual=True)


def check(row,p,index,digest):
    if (row["plan_sha256"]!=digest or row["item"]!=p["artists"][index] or row["device"]!="cuda:0"
            or row["dry_sha256"]!=p["dry_sha256"][index] or row["calls"]!=16
            or not row["exact_residual"] or set(row["errors"])!=set(KEYS)
            or set(row["certificates"])!=set(METHODS) or set(row["output_sha256"])!=set(KEYS)):
        raise ValueError("Wrong or incomplete polarity record")
    for values in [*row["errors"].values(),row["target"],[row["mix"]]*4]:
        if len(values)!=4 or any(not math.isfinite(v) or v<0 for v in values):
            raise ValueError("Invalid measurement")
    for proof in row["certificates"].values():
        if (proof["source_inequalities"]!=PROOF or proof["violations"] or
                proof["blocks"]*8!=PROOF or not 0<=proof["changed_blocks"]<=proof["blocks"]):
            raise ValueError("Invalid certificate")


@torch.inference_mode()
def score(p,digest,out):
    configure_gpu(p)
    engine = Renderer(p)
    for j,item in enumerate(p["artists"]):
        allowed(p)
        f = out/f"{j:03}.json"
        if not f.exists():
            cut, = read_song(p,engine.tracks,item,grid.LENGTH)
            dry,truth = metrics.intervention(cut,"natural")
            if hash_audio(dry) != p["dry_sha256"][j]:
                raise ValueError("Changed fitting waveform")
            inputs = []
            def render(x):
                allowed(p)
                inputs.append(hash_audio(x))
                y = engine.render(x.cpu().contiguous().numpy())
                return torch.from_numpy(y).to(x.device)
            result = measure(dry.cuda(),truth.cuda(),render)
            row = result | dict(plan_sha256=digest,item=item,dry_sha256=hash_audio(dry),device="cuda:0",
                                calls=len(inputs),inputs=inputs)
            check(row,p,j,digest)
            save(f,row)
            print("artist",j+1,flush=True)
        check(read(f),p,j,digest)


def effect(row,key,reference):
    a,b = row["errors"][key],row["errors"][reference]
    dry = row["mix"]
    eps = max(1.e-24,1.e-8*dry)
    changes = {role:10*math.log10((pre+eps)/(post+eps)) if dry>1.e-8 and target>=dry*1.e-5 else None
               for role,pre,post,target in zip(metrics.ROLES,b,a,row["target"],strict=True)}
    changes["four_stems"] = sum(changes.values())/4 if None not in changes.values() else None
    return changes


def screen(tables,key):
    if key not in REAL:
        return False
    for tab in tables.values():
        primary = tab[f"safe_{key}_vs_parent"]
        delta = tab[f"safe_{key}_vs_safe_polarity"]["four_stems"]
        overall = primary["four_stems"]
        if not (overall["n"]>=16 and overall["mean"] is not None and overall["mean"]>=.05
                and overall["lower"]>0 and delta["lower"] is not None and delta["lower"]>0
                and all(primary[r]["mean"] is not None and primary[r]["mean"]>=0 for r in metrics.ROLES)):
            return False
    return set(tables)==set(VIEWS)


def report(p,digest,out):
    files = {}
    panels = {d:[] for d in VIEWS}
    for i,item in enumerate(p["artists"]):
        f=out/f"{i:03}.json"
        row=read(f)
        check(row,p,i,digest)
        files[f.name]=sha(f)
        panels["commercial" if "path" in item else "studio"].append(row)
    tables = {}
    for d,rows in panels.items():
        groups = [r["item"]["root"] for r in rows]
        tables[d] = {}
        for ref in REFERENCES:
            for key in KEYS:
                if key==ref or (ref!="parent" and not key.startswith("safe_")):
                    continue
                effects = [effect(row,key,ref) for row in rows]
                tables[d][key+"_vs_"+ref] = {name:metrics.stats([v[name] for v in effects],groups)
                                              for name in effects[0]}
    leads = {key:screen(tables,key) for key in REAL}
    save(out/"result.json",dict(plan_sha256=digest,files=files,panels=tables,leads=leads,
                                optimizer_updates=0,certificates=PROOF*len(METHODS)*len(files),
                                assessment="fitting_artists_only",deployment_qualified=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("score","report"))
    parser.add_argument("--plan",type=Path,required=True)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--output",type=Path,required=True)
    a=parser.parse_args()
    p=read(a.plan)
    validate(p,a.plan,a.sha256)
    with record_lock(a.output/"remix.lock"):
        (score if a.stage=="score" else report)(p,a.sha256,a.output)


if __name__=="__main__":
    main()
