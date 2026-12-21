"""Evaluate float32-safe backward separation on registered source interventions."""
import argparse
import os
from pathlib import Path

import torch

from . import solo_mute_protection_evaluation as fine, inward_protection as inward
from . import reverse_context_fusion as fusion,reverse_context_fusion_training as direction,solo_mute_protection as protection
from .joint_teacher_training import configure,runtime
from .peer_readout_training import allowed,read,save,sha
from .reverse_context_fusion_playback import load_weights

SCHEMA="inward-certified-backward-pass-v1"
SEED=20261589
START, STOP = direction.START, direction.STOP
ROLES=direction.ROLES
KINDS=("natural",)+tuple(k+"_"+v for k in ROLES for v in ("solo","absent"))
PAIRS=(("inward","released"),("legacy","released"),("raw","released"),("inward","raw"),("inward","legacy"))
waveforms=fine.waveforms


def compare(dry, released, fourth, weights):
    components = direction.bands(released, fourth, START, STOP)
    raw = direction.estimate(dry, released, components, weights, START, STOP)
    mixture = dry[:, START:STOP]
    baseline = released[..., START:STOP]
    legacy, legacy_proof = protection.protect(mixture, baseline, raw)
    stable, proof = inward.protect(mixture, baseline, raw)
    return {"released": baseline, "raw": raw, "legacy": legacy, "inward": stable}, proof, legacy_proof


def evaluate(wave, materials, weights):
    base, extra = fusion.passes(wave.numpy(), materials.render, ("reverse",))
    return compare(wave.to("cuda"), torch.from_numpy(base).to("cuda"),
                   torch.from_numpy(extra["reverse"]).to("cuda"), weights)


@torch.inference_mode()
def score(p,d,out,*,replay=False):
    ref=p["reverse_endpoint"]
    wt=load_weights(ref["path"],ref["sha256"],ref["plan_sha256"],"reverse")
    material=direction.Renderer(p);weights=torch.from_numpy(wt).to("cuda");held=read(p["inward_addresses"]["path"])["held"]
    identity=dict(plan_sha256=d,endpoint_sha256=ref["sha256"],score_device="cuda:0")
    hashes={}
    for label,items in held.items():
        folder=out/label;folder.mkdir(exist_ok=True)
        for i,item in enumerate(items[:1] if replay else items):
            f=folder/f"{i:03}.json";meta=identity|dict(item=item)
            if f.exists() and not replay:
                if any(read(f)[k]!=v for k,v in meta.items()):raise ValueError("Changed registered held recording")
                continue
            cuts=[]
            for offset in item["offsets"][:1] if replay else item["offsets"]:
                allowed(p);data=material.material(item|{"offset":offset});views={}
                for kind,w,t in waveforms(data):
                    allowed(p);ys,proof,legacy_proof=evaluate(w,material,weights)
                    x=w[:,START:STOP].to("cuda").double();target=t[...,START:STOP].to("cuda").double()
                    if any(not torch.isfinite(y).all() or not torch.equal(y[3],x.float()-((y[0]+y[1])+y[2])) for y in ys.values()):raise ArithmeticError("Incorrect residual after protection")
                    views[kind]=dict(frames=STOP-START,mix_energy=x.square().sum().item(),target_energy=target.square().sum((1,2)).tolist(),
                        errors={a:(y.double()-target).square().sum((1,2)).tolist() for a,y in ys.items()},hashes={a:direction.tensor_hash(y) for a,y in ys.items()},
                        certificate=proof,legacy_certificate=legacy_proof,exact_residual=True)
                cuts.append(dict(offset=offset,views=views))
            if replay:
                refdoc=read(f)
                if any(refdoc[k]!=v for k,v in meta.items()) or cuts!=refdoc["cuts"][:1]:raise ArithmeticError("Independent protected CUDA rerender differs")
                hashes[label]=sha(f)
            else:save(f,meta|dict(cuts=cuts));print(label,i+1,item["artist"],flush=True)
    if replay:save(out/"recovery-verification.json",dict(plan_sha256=d,endpoint_sha256=ref["sha256"],exact_cuda_replay=True,clips=hashes,physical_inputs=18))


def table(docs,seed,equal):
    return fine.table(docs,seed,equal,pairs=PAIRS,protected_arm="inward",retained_fraction=.5)


def requirements(t,c,legacy_coverage):
    a=t["inward_vs_released"];control=t["inward_vs_legacy"]["four_stems"];r=t["gain_retention"]["four_stems"]
    enough=all(q["mean"] is not None and sum(q["artists"].values())>=20 for q in [*a.values(),r,control])
    return dict(coverage=enough,four=enough and a["four_stems"]["mean"]>=.010 and a["four_stems"]["ci95"][0]>0,
        vocals_other=enough and min(a[k]["mean"] for k in ("vocals","other"))>=0,
        rhythm=enough and min(a[k]["mean"] for k in ("drums","bass"))>=-.007,
        guards=enough and min(a[k]["mean"] for k in KINDS[1:])>=-1e-9,
        retention=enough and r["mean"]>=0 and r["ci95"][0]>=-.005,
        against_legacy=enough and control["mean"]>=-.005 and control["ci95"][0]>=-.010,changed=c["changed_blocks"]>.05*c["blocks"],
        certificates=all(row["violations"] == 0 and row["source_inequalities"] == 8*row["all_physical_blocks"]
                         for row in (c, legacy_coverage)))


def report(p,d,out):
    held=read(p["inward_addresses"]["path"])["held"];panels={};checks={};coverage={};legacy_coverage={};files={}
    cert=read(out/"recovery-verification.json")
    if not cert["exact_cuda_replay"] or cert["plan_sha256"]!=d:raise ValueError("Missing independent CUDA replay")
    for label,items in held.items():
        docs=[]
        for i,item in enumerate(items):
            f=out/label/f"{i:03}.json";doc=read(f)
            if doc["item"]!=item or doc["plan_sha256"]!=d or [v["offset"] for v in doc["cuts"]]!=item["offsets"] or doc["endpoint_sha256"]!=p["reverse_endpoint"]["sha256"]:raise ValueError("Incomplete held protection panel")
            docs.append(doc);files[label+"/"+f.name]=sha(f)
        metrics,info=table(docs,SEED,label=="studio")
        coverage[label]=info
        legacy_coverage[label]=fine.certificate_counts(docs, "legacy_certificate")
        panels[label]=metrics
        checks[label]=requirements(metrics,info,legacy_coverage[label])
    save(out/"result.json",dict(plan_sha256=d,stage="held",endpoint_sha256=p["reverse_endpoint"]["sha256"],panels=panels,criteria=checks,certificates=coverage,legacy_certificates=legacy_coverage,files=files,
        qualifies=all(all(v.values()) for v in checks.values()),new_fits=0,optimizer_updates=0))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("preflight","score","replay","report"))
    cli.add_argument("--plan",type=Path,required=True)
    cli.add_argument("--sha256",required=True)
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    p=read(args.plan)
    rule=p["objective"]
    if (sha(args.plan)!=args.sha256 or p["schema"]!=SCHEMA or p["analytic_fits"]!=0 or p["optimizer_updates"]!=0
            or (rule["seed"],rule["block_samples"],rule["cycles"],rule["retreat"])!=(SEED,protection.BLOCK,protection.CYCLES,inward.MAX_RETREAT)
            or any(sha(f)!=v for f,v in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Changed registered rounding comparison")
    allowed(p)
    if args.mode=="report":
        report(p,args.sha256,args.output)
        return
    if os.environ["CUDA_VISIBLE_DEVICES"]!=p["gpu_uuid"] or torch.cuda.device_count()!=1 or not torch.cuda.is_available():
        raise RuntimeError("Registered GPU unavailable")
    configure(SEED,"cuda")
    if runtime("cuda")!=p["training_runtime"]:
        raise RuntimeError("Changed registered CUDA environment")
    if args.mode=="preflight":
        from .inward_native_replay import compare_waveforms
        result=compare_waveforms(p,args.sha256,args.output,exposed=True)
        save(args.output/"native-engineering.json",result)
        if not result["passes"]:
            save(args.output/"result.json",dict(stage="preflight",plan_sha256=args.sha256,qualifies=False,
                 engineering_sha256=sha(args.output/"native-engineering.json"),panels={},files={},new_fits=0,optimizer_updates=0))
        return
    check=read(args.output/"native-engineering.json")
    if not check["passes"] or check["plan_sha256"]!=args.sha256:
        raise ValueError("The prior native challenge must pass before scoring fresh artists")
    score(p,args.sha256,args.output,replay=args.mode=="replay")


if __name__=="__main__":
    main()
