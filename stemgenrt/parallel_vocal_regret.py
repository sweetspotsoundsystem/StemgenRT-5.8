"""Continue a native vocal head against the frozen early caller, on disjoint training audio."""
from collections import defaultdict
from functools import partial
import math
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import torch

from . import bass_mask_pilot as paired, checkpoint, drum_conditioned_bass as cascade, fader_training
from . import fader_null, instrument_vocal_training as scoring, parallel_residual_vocals as early
from . import projected_vocal_expert as projected, residual_vocal, residual_vocal_expert as expert, source_consistency
from . import stereo_wiener_training as study, vocal_correction_shrinkage as shrink
from .joint_residual_training import check_track, read_audio
from .peer_readout_training import allowed, read, save, sha
from .vocal_projection_gradient import NearestVocal

RECIPE = paired.PairedHeadRecipe("parallel-vocal-regret-training-v1", ("mean_regret","tail_regret"), ("bounded_early_vocal",))
STEPS, LR = 1024, 3e-5
WINDOW = 4096
parameters = expert.parameters
ORIGIN = "parallel_vocal_regret"


def disjoint_schedule(projected_plan, bands, shrinkage, tracks, seed, *, steps=STEPS):
    length = projected_plan["warmup_samples"] + projected_plan["train_scored_samples"]
    if length != 153600 or steps <= 0 or steps%16:
        raise ValueError("Expected complete physical excerpts and balanced view conditions")
    known = defaultdict(list)
    for row in projected_plan["schedule"]:
        known[row["id"]].append(row["offset"])
    for plan in (bands,shrinkage):
        for artist in plan["fit"]:
            for row in artist["clips"]:
                known[row["id"]].append(row["offset"])
    by_id = {x["track_id"]:x for x in tracks}
    decks = defaultdict(lambda:defaultdict(list))
    rng = random.Random(seed)
    for item in sorted(projected_plan["fit"],key=lambda x:x["id"]):
        song = by_id[item["id"]]
        cursor = 0
        for right in [*sorted(known[item["id"]]),song["effective_frames"]]:
            if right-cursor >= length:
                start = cursor + 128*rng.randrange(((right-cursor)%length)//128+1)
                for at in range(start,right-length+1,length):
                    decks[item["root"]][item["artist"]].append(dict(id=item["id"],name=item["name"],artist=item["artist"],root=item["root"],offset=at))
            cursor = max(cursor,right+length)
    roots = sorted(decks)
    if len(roots)!=2 or any(sum(map(len,decks[k].values()))<steps//2 for k in roots):
        raise ValueError("Insufficient unvisited audio in either training corpus")
    names = {}
    for root in roots:
        names[root] = sorted(decks[root])
        rng.shuffle(names[root])
        for clips in decks[root].values():
            rng.shuffle(clips)
    seen = defaultdict(int)
    schedule = []
    for i in range(steps):
        root = roots[i%2]
        while True:
            name = names[root][seen[root]%len(names[root])]
            seen[root] += 1
            if decks[root][name]:
                break
        group = (i//2+i%2)%8
        schedule.append(decks[root][name].pop() | dict(vocal_gain=(.25,.5,1.5,2.)[group//2],guard=("vocal_solo","vocal_absent")[group%2]))
    return schedule


def previous(p, *, schema=RECIPE.schema):
    ref = p["early_source"]
    if sha(ref["plan"]) != ref["plan_sha256"]:
        raise ValueError("Changed early vocal reference plan")
    old = read(ref["plan"])
    if (p["schema"] != schema or old["schema"] != early.SCHEMA
            or any(p[k] != old[k] for k in ("teacher","peers","projected_reference","shrinkage","teacher_gain","correction_gain"))):
        raise ValueError("The continued vocal arm must share all established sources")
    return old


def start_donor(p, peers):
    return shrink.source(previous(p),peers)


def deployed_vocal(mix, anchor, extra, fraction, knots, *, refine_roundoff=False):
    # Frozen streaming outputs can share the device with the active student.
    # Autograd needs ordinary tensors to save the two projection centres.
    if torch.is_grad_enabled() and extra.requires_grad:
        mix = mix.clone() if mix.is_inference() else mix
        anchor = anchor.clone() if anchor.is_inference() else anchor
    full = NearestVocal.apply(mix, anchor, anchor+.7*extra, refine_roundoff)
    smooth = (anchor.double()+.75*(full.double()-anchor.double())).float()
    with torch.no_grad():
        exact = shrink.estimate(mix,anchor,full,fraction,knots[None])[0]
    return exact+(smooth-smooth.detach())


def objectives(mix, instruments, candidate, incumbent, voice, other):
    if mix.shape != candidate.shape or mix.ndim!=3 or mix.shape[0]!=3 or mix.shape[-1]%WINDOW:
        raise ValueError("Expected three stereo views and whole local regret windows")
    def power(x):
        return x.double().reshape(3,2,-1,WINDOW).square().mean((1,3))
    floor = (.001*power(mix)).clamp_min(1e-10)
    def errors(v):
        return torch.stack((power(v-voice),power((mix-(instruments+v))-other)),1)+floor[:,None]
    changes = (errors(candidate)/errors(incumbent)).log()
    mean = changes.mean((1,2))
    worst_target = (torch.logsumexp(8*changes,dim=1)-math.log(2))/8
    count = max(1,worst_target.shape[1]//4)
    tail = .5*mean+.5*worst_target.topk(count,dim=1).values.mean(1)
    weights = mix.new_tensor([.4,.3,.3],dtype=torch.float64)
    return torch.dot(weights,mean),torch.dot(weights,tail),changes.mean((0,2))


def step(p, tracks, base, students, opts, address, seen, *, incumbent):
    allowed(p)
    device = next(base.parameters()).device
    if device.type!="cuda" or p["fit_device"]!="cuda" or torch.cuda.device_count()!=1:
        raise RuntimeError("Vocal continuation requires the registered GPU")
    track = tracks[address["id"]]
    check_track(track,address)
    media = read_audio(track,address["offset"],p|{"scored_samples":p["train_scored_samples"]},seen)
    waves,target,other = expert.views(media,address["vocal_gain"],address["guard"])
    block = p.get("vocal_stream_block_samples")
    stream_options = {} if block is None else {"block": block}
    warm = p["warmup_samples"]
    with torch.no_grad():
        d,b0,b,v,_ = residual_vocal.base_signals(base,waves,device,p["teacher_gain"],**stream_options)
        early_input = (waves-((d+b0)+v)).to(device)
        m,db,v0,vt,ot = (x[...,warm:].to(device) for x in (waves,d+b,v,target,other))
        frac,_ = shrink.activity(waves.to(device),v.to(device),torch.zeros((3,2,15),device=device,dtype=torch.float64))
        frac = frac[:,warm//128:]
        knots = torch.full((3,),.75,device=device,dtype=torch.float64)
        refextra = source_consistency.render_bass(incumbent,early_input,warm,**stream_options)
        ref = early.correction(m,v0,refextra,frac,knots,refine_roundoff=p.get("refine_vocal_roundoff",False))
    rows = {}
    for arm,student in students.items():
        opt = opts[arm]
        opt.zero_grad(set_to_none=True)
        extra = source_consistency.render_bass(student["vocals"],early_input,warm,**stream_options)
        output = deployed_vocal(m,v0,extra,frac,knots,refine_roundoff=p.get("refine_vocal_roundoff",False))
        mean,tail,changes = objectives(m,db,output,ref,vt,ot)
        loss = mean if arm=="mean_regret" else tail
        if loss.device!=device or not torch.isfinite(loss):
            raise ArithmeticError("Invalid local continuation regret")
        loss.backward()
        trainable = tuple(parameters(student).values())
        if not trainable or any(w.device!=device or w.grad is None or w.grad.device!=device for w in trainable):
            raise RuntimeError("Vocal head gradients must stay on CUDA")
        norm = torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True)
        opt.step()
        if any(t.device!=device for state in opt.state.values() for t in state.values()):
            raise RuntimeError("Vocal optimizer left CUDA")
        with torch.no_grad():
            ratios = projected.bounds.bound_ratios(m,v0,output).amax(0).tolist()
        rows[arm] = dict(supervised=mean.item(),null=tail.item(),loss=loss.item(),gradient_norm=norm.item(),
                         vocal_log_ratio=changes[0].item(),other_log_ratio=changes[1].item(),worst_vocal_ratios=ratios,
                         incumbent_peak_difference=float((output.detach()-ref).abs().max()))
    return dict(address=address,training_device=str(device),source_checkpoint_sha256=p["projected_reference"]["checkpoint_sha256"],
                audio_sha256=checkpoint.state_sha256({"mix":waves,"vocals":target,"other":other}),
                incumbent_sha256=checkpoint.state_sha256({"early_input":early_input,"incumbent_vocal":ref}),arms=rows)


def deploy(p, peers, path, digest, arm, *, method=None):
    method = sys.modules[__name__] if method is None else method
    original = shrink.source(method.previous(p),peers)
    models = expert.deploy(peers,path,digest,arm,recipe=method.RECIPE,origin_key=method.ORIGIN,learning_rate=method.LR,parameter_selector=method.parameters)
    payload = torch.load(path,map_location="cpu",weights_only=True)
    if (payload["plan_sha256"] != p["active_digest"] or [v["address"] for v in payload["history"]] != p["schedule"]
            or any(v["source_checkpoint_sha256"] != p["projected_reference"]["checkpoint_sha256"] for v in payload["history"])
            or any(v["incumbent_peak_difference"] != 0 for v in payload["history"][0]["arms"].values())):
        raise ValueError("Changed continuation schedule or warm-start weights")
    child = models["vocals"]
    count = original.provenance["training_updates"]
    child.provenance.update(parent_training_updates=count,training_updates=count+STEPS)
    child.provenance[method.ORIGIN].update(earlier_projected_checkpoint_sha256=p["projected_reference"]["checkpoint_sha256"],post_gain=.75)
    return models


def train(p,digest,out,children,*,replay):
    peers = fader_null.peer_models(children)
    inc = start_donor(p,peers)
    heads = {"vocals."+k:v.detach() for k,v in inc.named_parameters() if k.startswith("backbone.mask_heads.")}
    if tuple(heads) != tuple(parameters(peers)):
        raise ValueError("The starting model has different native vocal mask heads")
    protocol = SimpleNamespace(RECIPE=RECIPE,LR=LR,STEPS=STEPS,parameters=parameters,
                               step=partial(step,incumbent=inc),deploy=partial(deploy,p|{"active_digest":digest}))
    fader_training.fit(p,digest,out,children,STEPS,replay=replay,protocol=protocol,initial_heads=heads)


def donors(p,digest,peers,path,signature,*,method=None):
    method = sys.modules[__name__] if method is None else method
    raw = {a:method.deploy(p|{"active_digest":digest},peers,path,signature,a)["vocals"] for a in method.RECIPE.arms}
    inc = shrink.source(method.previous(p),peers)
    return {"serial":("serial",inc),"parallel":("parallel",inc),**{a:("parallel",v) for a,v in raw.items()}}


def measured(peers,mix,truth,start,device,gain,models,knots,*,refine_roundoff=False,block=None):
    leaves,outputs,cert = early.scheduled_signals(peers,mix,device,gain,knots,models,refine_roundoff=refine_roundoff,block=block)
    rows = scoring.score_signals(leaves,mix,truth,start,device,vocal_outputs=outputs)
    for i,row in enumerate(rows):
        row.update(verified_hops=(mix.shape[-1]+127)//128,bounds={a:v[i].tolist() for a,v in cert.items()})
    return rows


def assess(p,digest,out,children,label,*,method=None):
    method = sys.modules[__name__] if method is None else method
    peers = fader_null.peer_models(children)
    device = next(peers.parameters()).device
    end = read(out/"endpoint.json")
    models = donors(p,digest,peers,out/"paired.pt",end["checkpoint_sha256"],method=method)
    ref = p["shrinkage"]
    knots = early.load_settings(method.previous(p),ref["checkpoint"],ref["checkpoint_sha256"],device)
    scoring.score_panel(p,digest,out,children,label,device,
                        lambda m,t,s:measured(peers,m,t,s,device,p["teacher_gain"],models,knots,refine_roundoff=p.get("refine_vocal_roundoff",False),block=p.get("vocal_stream_block_samples")),
                        interventions=study.views,kinds=study.KINDS)


def report(p,digest,out,*,recipe=RECIPE,matched_improvement=None):
    arms = ("serial","parallel",*recipe.arms)
    pairs = [(a,b) for a in arms for b in ("teacher","parent")]
    pairs.extend((a,b) for a in recipe.arms for b in ("parallel","serial"))
    pairs.extend([(recipe.arms[1],recipe.arms[0]),("parallel","serial"),("teacher","parent")])
    panels,files,coverage,cert = study.summarize_results(p,digest,out,arms,pairs)
    criteria = {}
    for a in recipe.arms:
        matched = panels["transfer"][a+"_vs_parallel"]
        base = panels["transfer"][a+"_vs_teacher"]
        dev = panels["development"][a+"_vs_parallel"]["four_stems"]["mean"]
        def ge(table,k,target):
            value = table[k]["mean"]
            return value is not None and value>=target
        criteria[a] = dict(four=ge(matched,"four_stems",.005) and matched["four_stems"]["ci975"][0]>0,
                           vocal=ge(matched,"vocals",.003),other=ge(matched,"other",.003),
                           established=ge(base,"other",.040) and ge(base,"vocals",.005),
                           development=dev is not None and dev>=0,interventions=all(ge(matched,k,-.05) for k in study.KINDS[1:]),
                           frozen_stems=all(matched[k]["mean"]==0 for k in ("drums","bass")),per_hop_bounds=True)
    if matched_improvement is not None:
        a,b=recipe.arms[1],recipe.arms[0]
        value=panels["transfer"][a+"_vs_"+b]["four_stems"]["mean"]
        criteria[a]["matched_supervision"]=value is not None and value>=matched_improvement
    passed = {a:all(v.values()) for a,v in criteria.items()}
    save(out/"result.json",dict(plan_sha256=digest,endpoint_sha256=sha(out/"endpoint.json"),fit_device="cuda:0",panels=panels,files=files,
                               coverage=coverage,certificates=cert,criteria=criteria,qualified_arms=passed,qualifies=any(passed.values())))
    print("Matched regret continuation",passed,flush=True)

def streaming_session(plan_path,plan_sha,path,digest,arm,graph,graph_sha,*,trace=None,method=None,refine_roundoff=None):
    method = sys.modules[__name__] if method is None else method
    if sha(plan_path)!=plan_sha or sha(path)!=digest or arm not in method.RECIPE.arms:
        raise ValueError("Changed vocal continuation plan, arm or checkpoint")
    p=read(plan_path)
    state=paired.validated_payload(torch.load(path,map_location="cpu",weights_only=True),plan_sha256=plan_sha,recipe=method.RECIPE,learning_rate=method.LR)
    if state["step"]!=STEPS or state["parents"]!=p["peers"] or [v["address"] for v in state["history"]]!=p["schedule"]:
        raise ValueError("Unexpected learned vocal continuation cursor")
    old=method.previous(p);ref=p["shrinkage"]
    knots=early.load_settings(old,ref["checkpoint"],ref["checkpoint_sha256"],"cpu")
    graphs=old["parallel_graphs"]|{"donor":{"path":str(graph),"sha256":graph_sha}}
    origin=dict(arm=arm,plan_sha256=plan_sha,checkpoint_sha256=digest,steps=STEPS,
                earlier_projected_checkpoint_sha256=p["projected_reference"]["checkpoint_sha256"],post_gain=.75)
    mode = p.get("refine_vocal_roundoff",False) if refine_roundoff is None else refine_roundoff
    return early.ParallelSession.from_graphs(graphs,p["teacher_gain"],knots,method.ORIGIN,origin,trace=trace,refine_roundoff=mode)


def main(method=None):
    method = sys.modules[__name__] if method is None else method
    import argparse
    import os
    from .bandwise_drum_blend import teacher_gain
    from .joint_teacher_training import configure,runtime
    from .peer_readout_training import record_lock
    from .vocal_symmetry_training import systems
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("fit","replay","score","report","export"))
    for k in ("plan","output"):ap.add_argument("--"+k,required=True,type=Path)
    ap.add_argument("--sha256",required=True);ap.add_argument("--panel",choices=getattr(method,"SCORE_PANELS",("transfer","development")))
    ap.add_argument("--arm",choices=method.RECIPE.arms);ap.add_argument("--onnx",type=Path)
    a=ap.parse_args();p=read(a.plan)
    if (sha(a.plan)!=a.sha256 or p["schema"]!=method.RECIPE.schema or p["fit_device"]!="cuda" or p["lr"]!=method.LR or p["steps"]!=method.STEPS
            or len(p["schedule"])!=method.STEPS or p["schedule"]!=read(p["addresses"]["path"])["schedule"] or (p["warmup_samples"],p["train_scored_samples"])!=(88064,65536)
            or (a.panel is not None)!=(a.stage=="score") or (a.arm is not None)!=(a.stage=="export") or (a.onnx is not None)!=(a.stage=="export")
            or any(sha(f)!=v for f,v in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Changed continued vocal objective, addresses, runtime or stage")
    allowed(p);method.previous(p);a.output.mkdir(parents=True,exist_ok=True)
    if a.stage=="report":
        end=read(a.output/"endpoint.json")
        if end["plan_sha256"]!=a.sha256 or end["checkpoint_sha256"]!=sha(a.output/"paired.pt") or end["steps"]!=method.STEPS:
            raise ValueError("Changed trained vocal endpoint")
        method.report(p,a.sha256,a.output);return
    if a.stage=="export":
        from .band_export import export_fp32
        peers=fader_null.peer_models(systems(p,"cpu"));end=read(a.output/"endpoint.json")
        child=method.deploy(p|{"active_digest":a.sha256},peers,a.output/"paired.pt",end["checkpoint_sha256"],a.arm)["vocals"]
        meta=export_fp32(child,a.onnx);save(a.onnx.with_suffix(".json"),meta);return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("The registered vocal-training GPU is unavailable")
    configure(p["seed"],"cuda")
    if runtime("cuda")!=p["training_runtime"] or teacher_gain(p,"cuda")!=p["teacher_gain"]:
        raise RuntimeError("The original physical training runtime or Bass source differs")
    children=systems(p,"cuda")
    if a.stage=="score":
        method.assess(p,a.sha256,a.output,children,a.panel);return
    with record_lock(a.output/"fit.lock"):method.train(p,a.sha256,a.output,children,replay=a.stage=="replay")


if __name__=="__main__":main()
