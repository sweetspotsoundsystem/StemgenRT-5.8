"""Fit opposite Drums and Bass adjustments with exact CUDA checkpoint replays."""
from functools import partial
import math

from . import rhythm_contrast as model, rhythm_contrast_data as data
from . import mask_competition_training as shards
from . import specialist_exchange_training as engine
from . import rhythm_contrast_objective as loss
from .peer_readout_training import read, sha

ARMS, DEV = model.ARMS, data.DEVICE
TOTAL, INTERVAL, TEST_STEPS = shards.TOTAL, shards.INTERVAL, shards.TEST_STEPS
PEAK, END, RAMP = .002,.0001,80
CONFIG = shards.CONFIG|dict(schema=model.SCHEMA,seed=data.SEED,arms=list(ARMS))
TRAINING = shards.TRAINING|dict(peak_lr=PEAK,final_lr=END,ramp=RAMP,
               geometry=[model.specification(k) for k in ARMS],isolation_time_floor=loss.GUARD_FLOOR,
               balance_weight=loss.BALANCE_WEIGHT,overrun_weight=loss.OVERRUN_WEIGHT,
               frozen_filters="joint",isolation_batch_index=1,cache_preceding_samples=model.H)
require_cuda = data.require_cuda


def compose(p,out,h,device):
    """Bind only final transfer heads to one shared, registered parent."""
    parent = data.load_filters(p,device)
    heads = load_adapters(out,h,device)
    return {k:model.RhythmContrast(parent,v).eval().requires_grad_(False) for k,v in heads.items()}


def learning_rate(step):
    if type(step) is not int or not 1<=step<=TOTAL:
        raise ValueError("Unexpected training cursor")
    if step<=RAMP:
        return PEAK*step/RAMP
    return END+.5*(PEAK-END)*(1.+math.cos(math.pi*(step-RAMP)/(TOTAL-RAMP)))


RECIPE = engine.AdapterRecipe(model.SCHEMA,ARMS,model.Transfer,model.inspect_head,data.predict,
                              TOTAL,PEAK,learning_rate,TEST_STEPS,loss.targets,loss.objective)
new = partial(engine.new,recipe=RECIPE)
checked = partial(engine.checked,recipe=RECIPE)
bundle = partial(engine.bundle,recipe=RECIPE)
restore = partial(engine.restore,recipe=RECIPE)
update = partial(engine.update,recipe=RECIPE)
load_adapters = partial(engine.load_adapters,recipe=RECIPE)


def validate(p):
    from .rhythm_contrast_metrics import RULE
    if (any(p.get(k)!=v or type(p[k]) is not type(v) for k,v in CONFIG.items()) or p["training"]!=TRAINING
            or p.get("identity_check_only") or not p.get("stop_files") or not p["source_bindings"]
            or not p["input_bindings"] or p["objective"]!=RULE or len(p["order"])!=TOTAL
            or len({t["id"] for t in p["schedule"]})!=TRAINING["songs"]):
        raise ValueError("Changed rhythm-balance experiment")
    data.validate(p)


def binding(p,path,digest):
    if p!=read(path) or sha(path)!=digest:
        raise ValueError("The registered plan changed")
    validate(p)
    for k,v in (p["source_bindings"]|p["input_bindings"]).items():
        if sha(k)!=v:
            raise ValueError("Source or input changed: "+str(k))


signature = shards.signature
fit = partial(shards.fit,recipe=RECIPE,prepare=data.prepare)


def main():
    import argparse
    from pathlib import Path
    from . import rhythm_frozen
    from .peer_readout_training import record_lock
    parser = argparse.ArgumentParser(description=__doc__)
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
            from . import rhythm_contrast_evaluation as evaluation
            evaluation.score(p,h,args.output,peers,compose(p,args.output,h,DEV))
        data.verify_parents(peers)
        require_cuda(p)


if __name__=="__main__":
    main()
