"""Replay frozen long and short protected stems on newly addressed physical recordings."""
import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import torch

from . import accompaniment_invariant_vocals as joint
from . import data, inward_protection, offline_ensemble_playback as playback
from . import phrase_protection_evaluation as phrase
from . import reverse_context_fusion as fusion, reverse_context_fusion_training as direction
from . import solo_mute_protection, solo_routing_catalogues as catalog
from .joint_residual_training import read_audio
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, save, sha
from .reverse_context_fusion_playback import load_weights


GROUPS = ("studio", "commercial", "external")
ARMS = ("released", "raw", "long", "short")
SIZE, START, STOP = 393216, 131072, 262144


def material(parent, tracks, group, item, seen):
    start = item["challenge_offset"]
    if group == "studio":
        return read_audio(tracks[item["id"]], start, parent | dict(warmup_samples=0, scored_samples=SIZE), seen)
    audio = catalog.material(item, "ni" if group=="commercial" else "stems")
    cropped = {key:value[:,start:start+SIZE].contiguous().clone() for key,value in audio.items()}
    if any(v.shape!=(2,SIZE) for v in cropped.values()):
        raise ValueError("The registered excerpt is incomplete")
    return cropped


def certified(mix, baseline, estimate, width):
    inequalities = 0
    for start in range(0, mix.shape[-1], width):
        part = slice(start, start+width)
        dry = mix[...,part].astype(np.float64)
        b = baseline[...,part].astype(np.float64)
        z = estimate[...,part].astype(np.float64)
        for center in (0.0, dry):
            old = np.square(b-center).sum((1,2))
            new = np.square(z-center).sum((1,2))
            if np.any(new > old+1e-12*np.maximum(1.,old)):
                raise ArithmeticError("Returned waveform exceeded a physical protection bound")
            inequalities += len(old)
    return inequalities


def protect(mix, baseline, raw):
    long, lp = solo_mute_protection.protect(mix, baseline, raw, block_samples=65536)
    short, sp = inward_protection.protect(mix, baseline, raw)
    return {"released":baseline, "raw":raw, "long":long, "short":short}, {"long":lp, "short":sp}


def host_outputs(wave, host, weights):
    dry = wave.numpy()
    base, extra = fusion.passes(dry,lambda x:playback.stream(host,x),("reverse",))
    raw = fusion.blend(dry,base,extra["reverse"],weights)
    arms, proofs = protect(wave,torch.from_numpy(base),torch.from_numpy(raw))
    return ({k:v.numpy() for k,v in arms.items()},proofs)


def cuda_outputs(wave, renderer, weights):
    base, extra = fusion.passes(wave.numpy(),renderer.render,("reverse",))
    mix = wave.to("cuda")
    released = torch.from_numpy(base).to("cuda")
    fourth = torch.from_numpy(extra["reverse"]).to("cuda")
    q = direction.bands(released,fourth,START,STOP)
    raw = direction.estimate(mix,released,q,weights,START,STOP)
    arms, proofs = protect(mix[:,START:STOP],released[...,START:STOP],raw)
    return {k:v.cpu().numpy() for k,v in arms.items()},proofs


def waveform_hash(y):
    return hashlib.sha256(np.ascontiguousarray(y).tobytes()).hexdigest()


def measurements(dry, truth, arms, proofs):
    output = {}
    if set(arms)!=set(ARMS):
        raise ValueError("Incomplete native comparison")
    for name,y in arms.items():
        if not np.isfinite(y).all() or not np.array_equal(y[3],dry-((y[0]+y[1])+y[2])):
            raise ArithmeticError("Incorrect returned mixture residual")
        output[name] = dict(hash=waveform_hash(y), errors=np.square(y.astype(np.float64)-truth).sum((1,2)).tolist())
    return dict(frames=dry.shape[-1], dry_sha256=waveform_hash(dry), mix_energy=np.square(dry,dtype=np.float64).sum().item(),
                target_energy=np.square(truth).sum((1,2)).tolist(), arms=output, certificates=proofs)


def check_proofs(dry, arms, proofs):
    for arm,width in (("short",1024),("long",65536)):
        proof = proofs[arm]
        n = (dry.shape[-1]+width-1)//width
        if proof["blocks"]!=n or proof["violations"] or proof["source_inequalities"]!=8*n:
            raise ValueError("Incomplete certified blocks")
        if certified(dry,arms["released"],arms[arm],width)!=8*n:
            raise ValueError("Incomplete independent waveform verification")


def compare(ours, reference):
    rows={}
    for name in ARMS:
        baseline=reference[name].astype(np.float64)
        err=abs(ours[name].astype(np.float64)-baseline)
        rows[name]=dict(samples=int(err.size), outside=int((err>2e-5+2e-4*abs(baseline)).sum()), maximum=float(err.max()))
    return rows


@torch.inference_mode()
def run(p, digest, directory, mode, group):
    parent = read(p["source_plan"]["path"])
    if sha(p["source_plan"]["path"])!=p["source_plan"]["sha256"]:
        raise ValueError("Changed source model plan")
    if mode=="paired":
        if os.environ.get("CUDA_VISIBLE_DEVICES")!=parent["gpu_uuid"] or torch.cuda.device_count()!=1 or not torch.cuda.is_available():
            raise RuntimeError("The registered CUDA device is unavailable")
        configure(p["seed"],"cuda")
        if runtime("cuda")!=parent["training_runtime"]:
            raise RuntimeError("Changed CUDA runtime")
        renderer=direction.Renderer(parent)
    else:
        if os.environ.get("CUDA_VISIBLE_DEVICES"):
            raise ValueError("Native playback must use the registered ONNX CPU runtime")
        renderer=None
    source = read(parent["target_source"]["plan"])["continued_source"]
    graph = parent["native_graph"]
    endpoint = parent["reverse_endpoint"]
    weights = load_weights(endpoint["path"],endpoint["sha256"],endpoint["plan_sha256"],"reverse")
    cuda_weights = torch.from_numpy(weights).to("cuda") if mode=="paired" else None
    manifest=parent["manifest"]
    tracks = {t.track_id:t for t in data.load_manifest(manifest["path"],expected_sha256=manifest["sha256"],verify_audio_hashes=False).tracks} if group=="studio" else {}
    seen = set()
    items=read(p["addresses"]["path"])["held"][group]
    with joint.streaming_session(source["plan"],source["plan_sha256"],source["checkpoint"],source["checkpoint_sha256"],
                                 source["arm"],graph["path"],graph["sha256"],refine_roundoff=True) as host:
        for i,item in enumerate(items):
            allowed(p)
            folder=directory/mode/group/f"{i:03}"
            folder.mkdir(parents=True,exist_ok=True)
            audio=material(parent,tracks,group,item,seen)
            for kind,wave,truth in phrase.waveforms(audio):
                allowed(p)
                dest=folder/(kind+".json")
                identity=dict(plan_sha256=digest, group=group,artist=item["artist"],offset=item["challenge_offset"],kind=kind,mode=mode)
                if dest.is_file():
                    if any(read(dest)[k]!=v for k,v in identity.items()):
                        raise ValueError("Changed recovered native recording")
                    continue
                entire,full_proof=host_outputs(wave,host,weights)
                check_proofs(wave.numpy(),entire,full_proof)
                view={k:v[...,START:STOP] for k,v in entire.items()}
                dry=wave[:,START:STOP].numpy()
                target=truth[...,START:STOP].double().numpy()
                native=measurements(dry,target,view,full_proof)
                if mode=="native":
                    result=identity|dict(native=native)
                else:
                    recorded=directory/"native"/group/f"{i:03}"/(kind+".json")
                    old=read(recorded)
                    if old["plan_sha256"]!=digest or old["native"]!=native:
                        raise ArithmeticError("Independent native rerender changed")
                    gpu,proofs=cuda_outputs(wave,renderer,cuda_weights)
                    check_proofs(dry,gpu,proofs)
                    result=identity|dict(native_reference_sha256=sha(recorded),cuda=measurements(dry,target,gpu,proofs),
                                         compare=compare(view,gpu))
                save(dest,result)
                del entire,view,truth,wave
            print(mode,group,i+1,item["artist"],flush=True)
            del audio


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("native","paired"))
    cli.add_argument("--plan",type=Path,required=True)
    cli.add_argument("--sha256",required=True)
    cli.add_argument("--group",choices=GROUPS,required=True)
    cli.add_argument("--output",type=Path,required=True)
    a=cli.parse_args()
    p=read(a.plan)
    if (sha(a.plan)!=a.sha256 or p["schema"]!="fresh-native-protection-comparison-v1" or p["optimizer_updates"]!=0
            or any(sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Changed numerical challenge")
    allowed(p)
    run(p,a.sha256,a.output,a.mode,a.group)


if __name__=="__main__":
    main()
