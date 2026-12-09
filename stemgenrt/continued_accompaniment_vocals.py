"""Continue the confirmed transfer-screen donor with natural or newly remixed accompaniments."""
from functools import partial
import random
import sys
from types import SimpleNamespace

import torch

from . import accompaniment_invariant_vocals as remix, bass_mask_pilot as paired, fader_null, fader_training
from . import instrument_vocal_training as scoring, parallel_residual_vocals as early, parallel_vocal_regret as trained
from . import residual_vocal_expert as expert, stereo_wiener_training as study, vocal_correction_shrinkage as shrink
from .peer_readout_training import read,save,sha

RECIPE=paired.PairedHeadRecipe("continued-accompaniment-vocals-v1",("natural_continuation","remix_continuation"),("fresh_backings",))
STEPS,LR=1024,1e-5
ORIGIN="continued_accompaniment_vocals"
INCUMBENT="trained_remix"
parameters=remix.parameters


def fresh_schedule(original,band,scalar,continuation,stereo,tracks,clip_seed,partner_seed):
    donor=original|{"schedule":[*original["schedule"],*continuation["schedule"]]}
    used=band|{"fit":[*band["fit"],*stereo["fit"]]}
    clips=trained.disjoint_schedule(donor,used,scalar,tracks,clip_seed,steps=480)
    return repeat_pairs(clips,partner_seed)


def repeat_pairs(clips,seed):
    if len(clips)!=480:raise ValueError("Require 480 fresh excerpts")
    rng=random.Random(seed)
    roots=sorted({x["root"] for x in clips})
    if len(roots)!=2 or any(sum(x["root"]==k for x in clips)!=240 for k in roots):
        raise ValueError("Expected two equal training corpora")
    seen=set();rows=[]
    for epoch,length in enumerate((240,240,32)):
        groups=[]
        for root in roots:
            values=[v for v in clips if v["root"]==root];rng.shuffle(values);groups.append(values[:length])
        physical=[v for pair in zip(*groups,strict=True) for v in pair]
        for _ in range(512):
            paired_rows=remix.pair_schedule(physical,rng.randrange(2**32))
            pairs={(v["id"],v["offset"],v["partner"]["id"],v["partner"]["offset"]) for v in paired_rows}
            if len(pairs)==len(physical) and seen.isdisjoint(pairs):
                seen.update(pairs);break
        else:raise ValueError("Could not find a new artist background for each singer crop")
        for i,v in enumerate(paired_rows):
            guard=("vocal_solo","vocal_absent")[(i//2+i%2+epoch)%2]
            rows.append(v|dict(guard=guard,exposure=epoch+1))
    return rows


def previous(p,*,schema=RECIPE.schema):
    old=trained.previous(p,schema=schema)
    source=p["continued_source"]
    if any(sha(source[k])!=source[k+"_sha256"] for k in ("plan","result","checkpoint","native")):
        raise ValueError("Changed trained accompaniment donor")
    src=read(source["plan"]);out=read(source["result"]);native=read(source["native"])
    if (src["schema"]!=remix.RECIPE.schema or source["arm"]!=remix.RECIPE.arms[0] or not out["qualified_arms"][source["arm"]]
            or not native["exact_residual"] or native["preroll_samples"]!=256 or out["plan_sha256"]!=native["plan_sha256"]
            or out["plan_sha256"]!=source["plan_sha256"] or any(src[k]!=p[k] for k in ("peers","early_source","shrinkage","projected_reference"))):
        raise ValueError("The continuation must begin at the successful five-call donor")
    return old


def starting(p,peers,*,schema=RECIPE.schema):
    previous(p,schema=schema);source=p["continued_source"]
    src=read(source["plan"])|dict(active_digest=source["plan_sha256"])
    return remix.deploy(src,peers,source["checkpoint"],source["checkpoint_sha256"],source["arm"])["vocals"]


def step(p,tracks,base,students,opts,address,seen,*,incumbent):
    arms={};views={}
    for a,net in students.items():
        row=remix.step(p,tracks,base,{a:net},{a:opts[a]},address,seen,incumbent=incumbent,natural=a==RECIPE.arms[0],
                       supervised_only=True,source_sha=p["continued_source"]["checkpoint_sha256"])
        arms[a]=row["arms"][a]
        views[a]={k:row[k] for k in ("audio_sha256","incumbent_sha256","accompaniment_scale","common_output_scale")}
    return dict(address=address,training_device="cuda:0",source_checkpoint_sha256=p["continued_source"]["checkpoint_sha256"],
                views=views,arms=arms)


def deploy(p,peers,path,digest,arm,*,method=None):
    method=sys.modules[__name__] if method is None else method
    origin=starting(p,peers,schema=method.RECIPE.schema);raw=torch.load(path,map_location="cpu",weights_only=True)
    model=expert.deploy(peers,path,digest,arm,recipe=method.RECIPE,origin_key=method.ORIGIN,learning_rate=method.LR,parameter_selector=method.parameters,expected_steps=method.STEPS)
    if (raw["plan_sha256"]!=p["active_digest"] or [v["address"] for v in raw["history"]]!=p["schedule"]
            or any(v["source_checkpoint_sha256"]!=p["continued_source"]["checkpoint_sha256"] for v in raw["history"])
            or any(q["incumbent_peak_difference"]!=0 for q in raw["history"][0]["arms"].values())):
        raise ValueError("Changed continuation checkpoint, schedule or initial playback")
    child=model["vocals"]
    count=origin.provenance["training_updates"];child.provenance.update(parent_training_updates=count,training_updates=count+method.STEPS)
    child.provenance[method.ORIGIN].update(previous_checkpoint_sha256=p["continued_source"]["checkpoint_sha256"],previous_arm=p["continued_source"]["arm"],post_gain=.75)
    return model


def train(p,digest,out,children,*,replay):
    peers=fader_null.peer_models(children);inc=starting(p,peers);names=parameters(peers)
    initial={"vocals."+k:v.detach() for k,v in inc.named_parameters() if "vocals."+k in names}
    if tuple(initial)!=tuple(names):raise ValueError("The starting trained recurrence is incomplete")
    protocol=SimpleNamespace(RECIPE=RECIPE,STEPS=STEPS,LR=LR,parameters=parameters,step=partial(step,incumbent=inc),
                             deploy=partial(deploy,p|{"active_digest":digest}))
    fader_training.fit(p,digest,out,children,STEPS,replay=replay,protocol=protocol,initial_heads=initial)


def donors(p,digest,peers,path,h,*,method=None):
    method=sys.modules[__name__] if method is None else method
    raw={a:("parallel",method.deploy(p|{"active_digest":digest},peers,path,h,a)["vocals"]) for a in method.RECIPE.arms}
    return {"parallel":("parallel",shrink.source(method.previous(p),peers)),INCUMBENT:("parallel",starting(p,peers,schema=method.RECIPE.schema)),**raw}


def assess(p,digest,out,children,label,*,method=None):
    method=sys.modules[__name__] if method is None else method
    peers=fader_null.peer_models(children);device=next(peers.parameters()).device;ref=p["shrinkage"]
    models=method.donors(p,digest,peers,out/"paired.pt",read(out/"endpoint.json")["checkpoint_sha256"])
    knots=early.load_settings(method.previous(p),ref["checkpoint"],ref["checkpoint_sha256"],device)
    scoring.score_panel(p,digest,out,children,label,device,lambda w,t,s:trained.measured(peers,w,t,s,device,p["teacher_gain"],models,knots,refine_roundoff=p.get("refine_vocal_roundoff",False),block=p.get("vocal_stream_block_samples")),
                        interventions=study.views,kinds=study.KINDS)


def criteria(panels,a):
    t=panels["transfer"][a+"_vs_"+INCUMBENT];old=panels["transfer"][a+"_vs_parallel"]
    def ge(table,k,v):return table[k]["mean"] is not None and table[k]["mean"]>=v
    dev=panels["development"][a+"_vs_"+INCUMBENT]
    tests=dict(four=ge(t,"four_stems",.003) and t["four_stems"]["ci975"][0]>0,vocals=ge(t,"vocals",.002),other=ge(t,"other",.003),
               development=ge(dev,"four_stems",0),guards=all(ge(t,k,-.05) for k in study.KINDS[1:]),
               earlier=ge(old,"four_stems",.005) and ge(old,"other",.020),stems=t["drums"]["mean"]==t["bass"]["mean"]==0.,per_hop_bounds=True)
    if a==RECIPE.arms[1]:
        m=panels["transfer"][a+"_vs_"+RECIPE.arms[0]]
        tests["new_backgrounds"]=ge(m,"four_stems",.001) and ge(m,"vocals",-.001)
    return tests


def report(p,digest,out,*,method=None):
    method=sys.modules[__name__] if method is None else method
    arms=("parallel",INCUMBENT,*method.RECIPE.arms)
    pairs=[(a,b) for a in arms for b in ("parent","teacher")]
    pairs += [(a,b) for a in method.RECIPE.arms for b in ("parallel",INCUMBENT)]
    pairs.extend(((method.RECIPE.arms[1],method.RECIPE.arms[0]),(INCUMBENT,"parallel"),("teacher","parent")))
    panels,files,coverage,cert=study.summarize_results(p,digest,out,arms,pairs);checks={a:method.criteria(panels,a) for a in method.RECIPE.arms}
    passed={k:all(v.values()) for k,v in checks.items()}
    save(out/"result.json",dict(plan_sha256=digest,endpoint_sha256=sha(out/"endpoint.json"),panels=panels,files=files,coverage=coverage,
                               certificates=cert,criteria=checks,qualified_arms=passed,qualifies=any(passed.values()),fit_device="cuda:0"))
    print(method.RECIPE.schema,passed,flush=True)


def streaming_session(plan_path,plan_sha,path,digest,arm,graph,graph_sha,*,trace=None,method=None,refine_roundoff=None):
    method=sys.modules[__name__] if method is None else method
    if sha(plan_path)!=plan_sha or sha(path)!=digest or arm not in method.RECIPE.arms:raise ValueError("Changed native remix continuation")
    p=read(plan_path);old=method.previous(p);ref=p["shrinkage"]
    state=paired.validated_payload(torch.load(path,map_location="cpu",weights_only=True),plan_sha256=plan_sha,recipe=method.RECIPE,learning_rate=method.LR)
    if (state["step"]!=method.STEPS or state["parents"]!=p["peers"] or [v["address"] for v in state["history"]]!=p["schedule"]
            or any(v["source_checkpoint_sha256"]!=p["continued_source"]["checkpoint_sha256"] for v in state["history"])):
        raise ValueError("Unexpected native continuation cursor or donor")
    knots=early.load_settings(old,ref["checkpoint"],ref["checkpoint_sha256"],"cpu")
    graphs=old["parallel_graphs"]|{"donor":{"path":str(graph),"sha256":graph_sha}}
    origin=dict(arm=arm,plan_sha256=plan_sha,checkpoint_sha256=digest,steps=method.STEPS,previous_checkpoint_sha256=p["continued_source"]["checkpoint_sha256"],
                previous_arm=p["continued_source"]["arm"],post_gain=.75)
    mode = p.get("refine_vocal_roundoff",False) if refine_roundoff is None else refine_roundoff
    return early.ParallelSession.from_graphs(graphs,p["teacher_gain"],knots,method.ORIGIN,origin,trace=trace,refine_roundoff=mode)


if __name__=="__main__":trained.main(sys.modules[__name__])
