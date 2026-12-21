"""Independent short rhythm limits on the frozen, long-window correction.

The controls must already have passed the complete native comparison. Reuse
its immutable native centres and repeat its CUDA estimates before measuring
the additional postprocessing. Do not fit or change any separator weights.
"""
import argparse
from collections import defaultdict
import math
import os
from pathlib import Path
import statistics
import sys

import numpy as np
import torch

from . import mixed_window_protection as guard
from . import preloaded_protection_challenge as controls
from .peer_readout_training import allowed, read, record_lock, save, sha

original = controls.original
SCHEMA = "two-scale-rhythm-constraints-v1"
ROLES = ("drums","bass","vocals","other")
SYSTEMS = ("released","long","short","combined")
RULES = dict(active=6, minimum_db=.001, retain=.6, wins=2/3, minimum_song_db=-.01,
             stem_db=-.01, attacks=3, attack_step=512, rise_factor=4.,
             attack_mean=-.1, attack_tail=-.5, seam_mean=-.1, seam_tail=-.5,
             absolute=2e-5, relative=2e-4, optimizer_updates=0, analytic_fits=0)


def validated(plan, digest, decision, approved):
    if sha(plan) != digest or sha(decision) != approved:
        raise ValueError("Changed pilot plan or comparison receipt")
    p = read(plan)
    allowed(p)
    if (p["schema"] != SCHEMA or p["objective"] != RULES or p["score_device"] != "cuda"
            or p["fit_device"] is not None or p["optimizer_updates"] or p["analytic_fits"]):
        raise ValueError("Unregistered comparison")
    source = p["control_plan"]
    prior, parent, held = controls.validate(source["path"], source["sha256"])
    if (p["gpu_uuid"] != prior["gpu_uuid"] or p["seed"] != prior["seed"]
            or not set(prior["stop_files"]).issubset(p["stop_files"])):
        raise ValueError("Controller or device changed")
    if any(sha(f) != h for f,h in (p["input_bindings"] | p["source_bindings"]).items()):
        raise ValueError("The comparison implementation changed")
    base = Path(source["path"]).parent
    proof = read(decision)
    earlier = base / "records/result.json"
    control = read(earlier)
    if (decision.resolve() != (base/"checks/independent-result.json").resolve()
            or proof["plan_sha256"] != source["sha256"] or proof["result_sha256"] != sha(earlier)
            or proof["verifier_sha256"] != sha(base/"checks/operations/verify.py")
            or not proof["qualifies"] or proof["physical_inputs"] != len(controls.KEYS)
            or proof["samples_outside_tolerance"] != 0 or control["plan_sha256"] != source["sha256"]
            or not control["within_tolerance"] or set(control["files"]) != set(controls.KEYS)):
        raise ValueError("Controls need full native agreement before this comparison")
    paths = {}
    for key in controls.KEYS:
        path = base / "records" / key
        if (not sha(path) == control["files"][key] == proof["files"][key]["paired"]
                or prior["native_files"][key]["sha256"] != proof["files"][key]["native"]):
            raise ValueError("Control recording changed")
        paths[key] = dict(path=str(path), sha256=control["files"][key])
    return p, prior, parent, held, paths


def energy(x):
    return float(np.square(x, dtype=np.float64).sum())


def physical(dry, released, short, y, counts):
    """Check the final float32 samples independently of the implementation."""
    if (y.dtype != np.float32 or y.shape != (4, *dry.shape)
            or not np.isfinite(y).all() or not np.array_equal(y[3],dry-((y[0]+y[1])+y[2]))):
        raise ArithmeticError("Invalid combined waveform or residual")
    n = dry.shape[-1]
    full = original.certified(dry, released, y, guard.LONG)
    local = ends = 0
    for start in range(0,n,guard.LONG):
        end = min(start+guard.LONG,n)-1
        for k in {start,end}:
            if not np.array_equal(y[...,k], short[...,k]):
                raise ArithmeticError("Long window shifted a boundary sample")
            ends += 1
    for start in range(0,n,guard.SHORT):
        part = slice(start,start+guard.SHORT)
        ref = np.square(short[:2,:,part], dtype=np.float64).sum((1,2))
        new = np.square(y[:2,:,part], dtype=np.float64).sum((1,2))
        if np.any(new > ref + 1e-12*np.maximum(1.,ref)):
            raise ArithmeticError("Short rhythm energy exceeded")
        local += 2
    if (counts["global_inequalities"] != full or counts["rhythm_inequalities"] != local
            or counts["regions"]*8 != full or counts["short_blocks"]*2 != local
            or counts["violations"] or min(counts["rounded_fallbacks"],counts["changed_regions"]) < 0
            or counts["rounded_fallbacks"]+counts["changed_regions"] > counts["regions"]):
        raise ArithmeticError("Inconsistent counts for the returned estimates")
    return dict(guard=counts, matched_endpoints=ends, hash=original.waveform_hash(y))


def attack(signal, mix_energy):
    """Select a reference rise only for scoring, with four preceding frames."""
    power = np.square(signal.reshape(2,-1,512),dtype=np.float64).sum((0,2))
    if len(power) < 6 or mix_energy <= 1e-8 or power.sum() < 1e-5*mix_energy:
        return None
    previous = sum(power[i:len(power)-5+i] for i in range(4))/4.
    now = power[4:-1]
    valid = (now > RULES["rise_factor"]*previous) & (now >= 1e-5*mix_energy/len(power))
    if not np.any(valid):
        return None
    return (4 + int(np.argmax(np.where(valid, now-previous, -np.inf)))) * 512


def quality(wave, truth, arms, natural):
    """Save unmixed reference energies and all errors needed for a second decision."""
    e = energy(wave)
    output = {}
    power = [energy(x) for x in truth]
    for arm in SYSTEMS:
        output[arm] = [energy(x.astype(np.float64)-target) for x,target in zip(arms[arm],truth,strict=True)]
    result = dict(mix_energy=e, target_energy=power, errors=output)
    if not natural:
        return result
    hits, joins = {}, {}
    for j,label in enumerate(ROLES[:2]):
        ref = truth[j]
        at = attack(ref,e)
        if at is not None:
            sl = slice(at,at+1024)
            values = {}
            for arm in SYSTEMS:
                y = arms[arm][j,:,sl].astype(np.float64)
                values[arm] = dict(energy=energy(y),error=energy(y-ref[:,sl]))
            hits[label] = dict(sample=at, estimates=values, mix_energy=energy(wave[:,sl]))
        if power[j] >= 1e-5*e and e>1e-8:
            for name,stride in (("short",1024),("long",65536)):
                cut = np.arange(stride,wave.shape[-1],stride)
                jumps = {}
                for arm in SYSTEMS:
                    err = arms[arm][j].astype(np.float64)-ref
                    jumps[arm] = energy(err[:,cut]-err[:,cut-1])
                joins[label+"_"+name] = dict(energy=jumps, samples=len(cut))
    result.update(attacks=hits,seams=joins)
    return result


def process(dry, truth, values, natural, device):
    # Both routes see the exact physical samples and the same four controls.
    args = [torch.from_numpy(np.ascontiguousarray(x).copy()).to(device)
            for x in (dry,values["released"],values["long"],values["short"])]
    y, counts = guard.protect(*args)
    out = y.cpu().numpy()
    verified = physical(dry,values["released"],values["short"],out,counts)
    stats = quality(dry,truth,values | {"combined":out},natural)
    return out, verified | dict(metrics=stats)


def compare(native, cuda):
    baseline = cuda.astype(np.float64)
    error = np.abs(native.astype(np.float64)-baseline)
    if error.shape != controls.SHAPE or not np.isfinite(error).all():
        raise ValueError("Incomplete or nonfinite comparison")
    outside = int((error>RULES["absolute"]+RULES["relative"]*np.abs(baseline)).sum())
    return dict(samples=int(error.size), outside=outside, peak=float(error.max()))


def gain(before, after, floor):
    return 10*math.log10((before+floor)/(after+floor))


def collect(data, kind, groups):
    errors = data["errors"]
    scale = data["mix_energy"]
    floor = max(1e-24, 1e-8*scale)
    if kind != "natural":
        stem, mode = kind.split("_")
        j = ROLES.index(stem)
        controls_to_check = ["released"]
        if j < 2 and mode == "absent":
            controls_to_check.append("short")
        for ref in controls_to_check:
            prior = errors[ref][j]
            if errors["combined"][j] > prior + 1e-12*max(1.,prior):
                raise ArithmeticError("An isolation or absence error increased")
        if scale>1e-8 and (mode=="absent" or data["target_energy"][j] >= 1e-5*scale):
            groups[kind].append(gain(errors["short"][j],errors["combined"][j],floor))
        return
    if scale>1e-8 and all(x>=1e-5*scale for x in data["target_energy"]):
        for name in ("long","combined"):
            changes = [gain(b,a,floor) for b,a in zip(errors["short"],errors[name],strict=True)]
            groups[name].append(statistics.mean(changes))
            if name == "combined":
                for role,x in zip(ROLES,changes,strict=True):
                    groups[role].append(x)
    for stem,row in data["attacks"].items():
        f = max(1e-24,1e-8*row["mix_energy"])
        base = row["estimates"]["short"]
        y = row["estimates"]["combined"]
        groups[stem+"_attack"].append(gain(base["error"],y["error"],f))
        groups[stem+"_level"].append(gain(y["energy"],base["energy"],f))
    for name,row in data["seams"].items():
        power = row["energy"]
        f = floor * row["samples"] / controls.WIDTH
        groups[name+"_seam"].append(gain(power["short"],power["combined"],f))


def decision(groups):
    summaries = {k:dict(n=len(v),mean=statistics.mean(v),minimum=min(v),wins=sum(t>0 for t in v))
                 for k,v in groups.items() if v}
    def clear(name,n,avg,tail=-math.inf):
        row = summaries.get(name)
        return bool(row and row["n"]>=n and row["mean"]>=avg and row["minimum"]>=tail)
    test = summaries.get("combined",{})
    target = summaries.get("long",{}).get("mean",0)
    enough = clear("combined",RULES["active"],RULES["minimum_db"],RULES["minimum_song_db"])
    checks = dict(active_gain=enough, retained=enough and target>0 and test["mean"]>=RULES["retain"]*target,
                  wins=enough and test["wins"]>=RULES["wins"]*test["n"],
                  stems=all(clear(role,RULES["active"],RULES["stem_db"]) for role in ROLES),
                  attacks=all(clear(k+"_"+v,RULES["attacks"],RULES["attack_mean"],RULES["attack_tail"])
                              for k in ROLES[:2] for v in ("attack","level")),
                  seams=all(clear(k+"_"+v+"_seam",RULES["active"],RULES["seam_mean"],RULES["seam_tail"])
                            for k in ROLES[:2] for v in ("long","short")),
                  mutes=all(clear(k+"_absent",RULES["active"],-1e-9,-1e-9) for k in ROLES[:2]))
    return dict(statistics=summaries, criteria=checks, passed=all(checks.values()))


def audit_row(row, expected, prior, ref):
    if any(row.get(key)!=v for key,v in expected.items()):
        raise ValueError("Wrong study or recovered recording")
    comparison = row["comparison"]
    if (comparison["samples"] != controls.SAMPLES or not math.isfinite(comparison["peak"])
            or comparison["peak"]<0 or type(comparison["outside"]) is not int
            or not 0<=comparison["outside"]<=controls.SAMPLES):
        raise ValueError("Incomplete float32 agreement check")
    for method,canonical in (("native",ref), ("cuda",prior["cuda"])):
        r=row[method]
        proof=r["guard"]
        if (proof["global_inequalities"]!=16 or proof["rhythm_inequalities"]!=256
                or proof["regions"]!=2 or proof["short_blocks"]!=128 or proof["violations"]!=0
                or r["matched_endpoints"]!=4 or len(bytes.fromhex(r["hash"]))!=32
                or min(proof["changed_regions"],proof["rounded_fallbacks"])<0
                or proof["changed_regions"]+proof["rounded_fallbacks"]>2):
            raise ValueError("Incomplete mixed protection check")
        m=r["metrics"]
        if m["mix_energy"]!=canonical["mix_energy"] or m["target_energy"]!=canonical["target_energy"]:
            raise ValueError("Reference alignment changed")
        for name in SYSTEMS[:-1]:
            if m["errors"][name]!=canonical["arms"][name]["errors"]:
                raise ArithmeticError("Different control measurement")
        if not (len(m["errors"]["combined"])==4 and all(x>=0 and math.isfinite(x) for x in m["errors"]["combined"])):
            raise ValueError("Invalid waveform errors")
    return row


@torch.inference_mode()
def score(p, prior, parent, held, paths, digest, approved, source, output):
    controls.cuda_ready(p, parent)
    renderer = original.direction.Renderer(parent)
    weights = torch.from_numpy(controls.weights(parent)).to("cuda")
    tables = {k:defaultdict(list) for k in ("native","cuda")}
    counts = {k:dict(changed=0, fallback=0) for k in tables}
    files = {}
    samples = outside = 0
    peak = 0.
    for group in original.GROUPS:
        for key, wave, dry, target, ref in controls.cases(prior,parent,held,group):
            allowed(p)
            paired = controls.bound_record(paths[key])
            expected = dict(plan_sha256=digest, control_decision_sha256=approved, key=key,
                            control_sha256=paths[key]["sha256"], native_reference_sha256=prior["native_files"][key]["sha256"],
                            device="cuda:0", host="cpu", optimizer_updates=0, exact_residual=True)
            native = controls.receive(source,ref)
            path = output/key
            if not path.exists():
                if original.measurements(dry,target,native,ref["certificates"]) != ref:
                    raise ArithmeticError("Native replay changed")
                gpu,cert = original.cuda_outputs(wave,renderer,weights)
                original.check_proofs(dry,gpu,cert)
                if (original.measurements(dry,target,gpu,cert) != paired["cuda"]
                        or original.compare(native,gpu) != paired["compare"]):
                    raise ArithmeticError("CUDA replay changed")
                natural = path.stem == "natural"
                host,n = process(dry,target,native,natural,"cpu")
                foreign,g = process(dry,target,gpu,natural,"cuda")
                row = expected | dict(native=n,cuda=g,comparison=compare(host,foreign))
                audit_row(row,expected,paired,ref)
                allowed(p)
                path.parent.mkdir(exist_ok=True,parents=True)
                save(path,row)
            row = audit_row(read(path),expected,paired,ref)
            for method,table in tables.items():
                collect(row[method]["metrics"],path.stem,table)
                counts[method]["changed"] += row[method]["guard"]["changed_regions"]
                counts[method]["fallback"] += row[method]["guard"]["rounded_fallbacks"]
            samples += row["comparison"]["samples"]
            outside += row["comparison"]["outside"]
            peak = max(peak,row["comparison"]["peak"])
            files[key] = sha(path)
            print(key, row["comparison"]["outside"], counts, flush=True)
    if source.read(1) or list(files)!=list(controls.KEYS) or samples!=len(files)*controls.SAMPLES:
        raise ValueError("Incomplete or extraneous native reference")
    tests={device:decision(table) for device,table in tables.items()}
    passed=(outside==0 and all(t["passed"] for t in tests.values()))
    return dict(plan_sha256=digest, control_decision_sha256=approved, files=files,
                physical_inputs=len(files), samples=samples, outside=outside, peak=peak,counts=counts,
                assessments=tests, passed_pilot=passed, deployment_qualified=False,optimizer_updates=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan",required=True,type=Path)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--decision",required=True,type=Path)
    parser.add_argument("--decision-sha256",required=True)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    bound=validated(args.plan,args.sha256,args.decision,args.decision_sha256)
    args.output.mkdir(exist_ok=True,parents=True)
    with record_lock(args.output/"run.lock"):
        result=score(*bound,args.sha256,args.decision_sha256,sys.stdin.buffer,args.output)
        allowed(bound[0])
        target=args.output/"result.json"
        if target.exists():
            if result!=read(target):
                raise ArithmeticError("Aggregate changed")
        else:
            save(target,result)


if __name__=="__main__":
    main()
