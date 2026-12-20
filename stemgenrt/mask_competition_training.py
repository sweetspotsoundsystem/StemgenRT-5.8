"""Train the matched local, joint and unguarded stereo mask adapters on CUDA."""
import argparse
from functools import partial
import math
from pathlib import Path

import torch

from . import checkpoint, rhythm_frozen
from . import mask_competition as model, mask_competition_data as data
from . import specialist_exchange_training as engine
from .peer_readout_training import read, record_lock, save, sha

ARMS, DEV = model.ARMS, data.DEVICE
TOTAL, INTERVAL = data.SHARDS*data.BATCHES, 20
TEST_STEPS = (2,1+2*data.BATCHES)
PEAK, END, RAMP = .004,.0002,80
CONFIG = dict(schema=model.SCHEMA,seed=data.SEED,score_device="cuda",fit_device="cuda",
              batch_size=2,optimizer_updates=TOTAL*len(ARMS),updates_per_arm=TOTAL,
              repeated_updates=len(TEST_STEPS)*len(ARMS),analytic_fits=0,arms=list(ARMS),
              primary="joint",control="local",models_frozen=True,reset_after_seek=True)
TRAINING = engine.TRAINING|dict(epochs=data.PASSES,shards=data.SHARDS,examples_per_shard=data.PER_SHARD,
                peak_lr=PEAK,final_lr=END,ramp=RAMP,replay=list(TEST_STEPS),cut_phase=data.CUT_PHASE,
                mixture_examples=1120,physical_examples=2240,artists=data.ARTISTS,songs=175,
                controls=dict(fade=280,cut=280,solo=280,absent=280),
                geometry=[model.specification(k) for k in ARMS])
require_cuda = data.require_cuda


def learning_rate(step):
    if type(step) is not int or not 1<=step<=TOTAL:
        raise ValueError("Unexpected training cursor")
    if step<=RAMP:
        return PEAK*step/RAMP
    return END+.5*(PEAK-END)*(1.+math.cos(math.pi*(step-RAMP)/(TOTAL-RAMP)))


RECIPE = engine.AdapterRecipe(model.SCHEMA,ARMS,model.Competition,model.inspect_adapter,data.predict,
                              TOTAL,PEAK,learning_rate,TEST_STEPS)
new = partial(engine.new,recipe=RECIPE)
checked = partial(engine.checked,recipe=RECIPE)
bundle = partial(engine.bundle,recipe=RECIPE)
restore = partial(engine.restore,recipe=RECIPE)
update = partial(engine.update,recipe=RECIPE)
load_adapters = partial(engine.load_adapters,recipe=RECIPE)


def validate(p):
    from .mask_competition_metrics import RULE
    if (any(p.get(k)!=v or type(p[k]) is not type(v) for k,v in CONFIG.items()) or p["training"]!=TRAINING
            or p.get("identity_check_only") or not p.get("stop_files") or not p["source_bindings"]
            or not p["input_bindings"] or p["objective"]!=RULE or len(p["order"])!=TOTAL
            or len({t["id"] for t in p["schedule"]})!=TRAINING["songs"]):
        raise ValueError("Changes to the mask experiment are not allowed")
    data.validate(p)


def binding(p,path,digest):
    if p!=read(path) or sha(path)!=digest:
        raise ValueError("The registered plan changed")
    validate(p)
    for k,v in (p["source_bindings"]|p["input_bindings"]).items():
        if sha(k)!=v:
            raise ValueError("Source or input changed: "+str(k))


def cache_layout(visits):
    """Each cache holds one 280-pair shard for all passes or a single pass."""
    if type(visits) is not int or visits not in (1,data.PASSES):
        raise ValueError("Invalid cache visit count")
    return data.SHARDS*visits,data.BATCHES//visits


def signature(out,h,step,*,visits=1):
    """Bind a checkpoint to all shards used through its last completed batch."""
    if type(step) is not int or not 0<=step<=TOTAL:
        raise ValueError("Invalid shard cursor")
    selected = []
    _,updates = cache_layout(visits)
    for i in range((step+updates-1)//updates):
        path = out/f"features-{i}.json"
        row = read(path)
        group = i//visits
        ids = range(group*data.PER_SHARD,(group+1)*data.PER_SHARD)
        if visits!=1 and (type(row.get("visit")) is not int or row["visit"]!=i%visits
                or type(row.get("source_shard")) is not int or row["source_shard"]!=group
                or any(type(clip.get("offset")) is not int or clip["offset"]<65536 or clip["offset"]%4096
                       or "donor_offset" not in clip or (clip["donor_offset"] is not None and
                           (type(clip["donor_offset"]) is not int or clip["donor_offset"]<65536
                            or clip["donor_offset"]%4096)) for clip in row["clips"])):
            raise ValueError("Changed cache visit or missing excerpt offsets")
        if (row["plan_sha256"]!=h or row["device"]!="cuda:0" or row["shard"]!=i
                or [v["index"] for v in row["clips"]]!=list(ids) or row["sha256"]!=engine.seal(row["clips"])):
            raise ValueError("Inputs or order changed in a cached shard")
        selected.append(sha(path))
    return engine.seal(selected)


def fit(p,h,out,peers,*,recipe=RECIPE,prepare=data.prepare,visits=1):
    """Use the same update addresses and recovery evidence for any matched readout."""
    require_cuda(p)
    if (len(recipe.arms)!=len(ARMS) or len(set(recipe.arms))!=len(ARMS)
            or p.get("arms")!=list(recipe.arms) or recipe.steps!=TOTAL or recipe.replays!=TEST_STEPS
            or p.get("schema")!=recipe.schema):
        raise ValueError("Adapter and registered optimizer schedule differ")
    groups,updates = cache_layout(visits)
    if visits!=1 and (p.get("visits",{}).get("pages")!=groups
                      or p["visits"].get("updates_per_page")!=updates):
        raise ValueError("The refresh schedule and cache layout disagree")
    if visits==1 and "visits" in p:
        raise ValueError("Refusing a fixed cache for changing training offsets")
    fingerprint_at = partial(signature,out,h,visits=visits)
    checked = partial(engine.checked,recipe=recipe)
    new = partial(engine.new,recipe=recipe)
    update = partial(engine.update,recipe=recipe)
    restore = partial(engine.restore,recipe=recipe)
    bundle = partial(engine.bundle,recipe=recipe)
    state = out/"recovery.pt"
    if state.exists():
        digest = sha(state)
        completed = checked(state,digest,h)["step"]
        systems,history,replays = restore(p,state,digest,h,fingerprint_at(completed))
    else:
        systems,history,replays = new(p),[],[]
    for shard in range(len(history)//updates,groups):
        require_cuda(p)
        with torch.random.fork_rng(devices=[DEV]):
            cache,info = prepare(p,peers,shard)
        record = out/f"features-{shard}.json"
        receipt = dict(plan_sha256=h,device="cuda:0",shard=shard,clips=info,sha256=engine.seal(info))
        if visits!=1:
            receipt.update(visit=shard%visits,source_shard=shard//visits)
        if record.exists():
            if read(record)!=receipt:
                raise ArithmeticError("Regenerated features differ")
        else:
            save(record,receipt)
        stop = (shard+1)*updates
        key = fingerprint_at(stop)
        print("Matched training",len(history),stop,key,flush=True)
        for step in range(len(history)+1,stop+1):
            require_cuda(p)
            row = update(p,peers,cache,systems,step)
            history.append(row)
            if step in TEST_STEPS:
                saved = out/f"before-{step}.pt"
                test,trace,prior = restore(p,saved,sha(saved),h,fingerprint_at(step-1))
                test_row = update(p,peers,cache,test,step)
                trace.append(test_row)
                a = bundle(p,h,key,systems,history,replays)
                b = bundle(p,h,key,test,trace,prior)
                if b["sha256"]!=a["sha256"] or test_row!=row:
                    raise ArithmeticError("Replaying an optimizer step changed the result")
                replays.append(dict(step=step,checkpoint=sha(saved),after=a["sha256"]))
                del test,a,b,trace
            if step%INTERVAL==0 or step+1 in TEST_STEPS or step in TEST_STEPS or step==stop:
                require_cuda(p)
                data.verify_parents(peers)
                doc = bundle(p,h,key,systems,history,replays)
                if step+1 in TEST_STEPS:
                    checkpoint._atomic_save(out/f"before-{step+1}.pt",doc)
                checkpoint._atomic_save(state,doc)
                print("Completed",step,[(k,round(z[0],6)) for k,z in row["values"].items()],
                      "peak",torch.cuda.max_memory_allocated(),flush=True)
        del cache
    require_cuda(p)
    previous = checked(state,sha(state),h)
    fingerprint = fingerprint_at(TOTAL)
    if (previous["step"]!=TOTAL or previous["cache"]!=fingerprint or len(replays)!=len(TEST_STEPS)
            or any(previous["history"][i]["step"]!=i+1 for i in range(TOTAL))):
        raise ArithmeticError("Incomplete paired training")
    endpoint = dict(plan_sha256=h,parents=data.RELEASE,device="cuda:0",gpu_uuid=p["gpu_uuid"],
            feature_sha256=fingerprint,optimizer_updates=TOTAL*len(ARMS),repeated_updates=len(ARMS)*len(TEST_STEPS),
            recovery_sha256=sha(state),replays=replays,logical_state=engine.seal(previous),
            ema={k:checkpoint.state_sha256(v) for k,v in previous["ema"].items()})
    if len(set(endpoint["ema"].values()))!=len(ARMS):
        raise ArithmeticError("The three fitted models collapsed to identical weights")
    save(out/"endpoint.json",endpoint)
    print("Saved final CUDA adapters",sha(out/"endpoint.json"),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("fit","score"))
    parser.add_argument("--plan",required=True,type=Path)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--output",required=True,type=Path)
    args = parser.parse_args()
    p = read(args.plan)
    h = args.sha256
    require_cuda(p)
    rhythm_frozen.configure_gpu(p)
    binding(p,args.plan,h)
    if args.output.resolve()!=args.plan.resolve().parent/"records":
        raise ValueError("Use the allocated records directory")
    with record_lock(args.output/"run.lock"):
        peers = data.load_peers(p)
        if args.stage=="fit":
            if (args.output/"endpoint.json").exists():
                raise ValueError("The final adapter is already sealed")
            fit(p,h,args.output,peers)
        else:
            from . import mask_competition_evaluation as evaluation
            evaluation.score(p,h,args.output,peers,load_adapters(args.output,h,DEV))
        data.verify_parents(peers)
        require_cuda(p)


if __name__=="__main__":
    main()
