"""Learn the preferred correction along a bounded stereo segment. CUDA is required."""
import argparse
from functools import partial
from pathlib import Path

from . import rhythm_frozen, window_remix_training as parent
from . import advantage_remix as model, advantage_remix_data as data
from . import specialist_exchange_training as engine, correction_advantage as gain
from .peer_readout_training import read, record_lock, sha

ARMS, DEV = model.ARMS, data.DEVICE
TOTAL, INTERVAL = parent.TOTAL,parent.INTERVAL
TEST_STEPS = parent.TEST_STEPS
PEAK, END, RAMP = parent.PEAK,parent.END,parent.RAMP
CONTRAST = parent.CONTRAST
CONFIG = parent.CONFIG|dict(schema=model.SCHEMA,arms=list(ARMS))
TRAINING = parent.TRAINING|dict(cache_preceding_samples=data.PRE,
                                 geometry=[model.specification(k) for k in ARMS],
                                 head_weight=gain.WEIGHT,head_floor=gain.FLOOR,
                                 supervision="nearest_point_per_foreground",all_heads_supervised=True)
require_cuda = data.require_cuda
targets = parent.targets


def objective(prediction,prepared,arm):
    if arm not in ARMS or not isinstance(prediction,engine.SupervisedPrediction):
        raise ValueError("Expected audio and aligned foreground decisions")
    value,natural,intervention = parent.objective(prediction.waveform,prepared,arm)
    truth = prepared[0][0]
    auxiliary = gain.hindsight(prediction.messages,truth)
    return value+gain.WEIGHT*auxiliary,natural,intervention


learning_rate,signature = parent.learning_rate,parent.signature


RECIPE = engine.AdapterRecipe(model.SCHEMA,ARMS,model.AdvantageRemix,model.inspect_adapter,data.predict_decisions,
                              TOTAL,PEAK,learning_rate,TEST_STEPS,targets,objective)
new = partial(engine.new,recipe=RECIPE)
checked = partial(engine.checked,recipe=RECIPE)
bundle = partial(engine.bundle,recipe=RECIPE)
restore = partial(engine.restore,recipe=RECIPE)
update = partial(engine.update,recipe=RECIPE)
load_adapters = partial(engine.load_adapters,recipe=RECIPE)


def validate(p):
    from .advantage_remix_metrics import RULE
    if (any(p.get(k)!=v or type(p[k]) is not type(v) for k,v in CONFIG.items()) or p["training"]!=TRAINING
            or p.get("identity_check_only") or not p.get("stop_files") or not p["source_bindings"]
            or not p["input_bindings"] or p["objective"]!=RULE or len(p["order"])!=TOTAL
            or len({t["id"] for t in p["schedule"]})!=TRAINING["songs"]):
        raise ValueError("Changes to the file experiment are not allowed")
    data.validate(p)


def binding(p,path,digest):
    if p!=read(path) or sha(path)!=digest:
        raise ValueError("The registered plan changed")
    validate(p)
    for k,v in (p["source_bindings"]|p["input_bindings"]).items():
        if sha(k)!=v:
            raise ValueError("Source or input changed: "+str(k))


def fit(p,h,out,peers):
    require_cuda(p)
    validate(p)
    return parent.fit(p,h,out,peers,recipe=RECIPE,prepare=data.prepare)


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
            from . import advantage_remix_evaluation as evaluation
            evaluation.score(p,h,args.output,peers,load_adapters(args.output,h,DEV))
        data.verify_parents(peers)
        require_cuda(p)


if __name__=="__main__":
    main()
