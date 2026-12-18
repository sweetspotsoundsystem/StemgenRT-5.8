"""CUDA-only test of previous-hop cross-source attention between recurrent layers."""
import argparse
from pathlib import Path
from types import SimpleNamespace

from . import latent_exchange as task, recurrent_screen as core
from . import recurrent_screen_training as prior, stem_response_training as paired
from .peer_readout_training import read,record_lock,sha

ARMS, DEV = task.ARMS,prior.DEV
TOTAL, INTERVAL, REPLAYS, PAGE = prior.TOTAL,prior.INTERVAL,prior.REPLAYS,prior.PAGE
DECAY, LIVE = prior.DECAY,prior.LIVE
RECIPE = SimpleNamespace(arms=ARMS,steps=TOTAL,schema=task.SCHEMA)
RULE = {k:v for k,v in paired.RULE.items() if k!="minimum_recurrent_gain_db"}
RULE.update(control="self",minimum_response_gain_db=0.,minimum_masked_gain_db=0.)
CONFIG = paired.CONFIG|dict(schema=task.SCHEMA,arms=list(ARMS),primary="cross",control="self")
BRIDGE_RATE = .0015
TRAINING = paired.TRAINING|dict(geometry=[task.geometry(k) for k in ARMS],
                objective="joint-moving-fader-plus-response",shared_loss="response",
                bridge_peak=BRIDGE_RATE,bridge_layer=0,bridge_history=1,
                delayed_worker_features=True,extra_buffer_samples=0)
prepare,assignments,require_cuda,seal = paired.prepare,paired.assignments,paired.require_cuda,paired.seal


def rate(step,key):
    if key=="bridge":
        return prior.rate(step,"head")*(BRIDGE_RATE/prior.HEAD_RATE)
    return paired.rate(step,key)


def settings(p):
    expected = CONFIG|dict(training=TRAINING,objective=RULE,live_contract=LIVE)
    if (not isinstance(p,dict) or any(p.get(k)!=v for k,v in expected.items())
            or seal({k:p[k] for k in expected})!=seal(expected)
            or p.get("identity_check_only") or not p.get("stop_files") or not p.get("source_bindings")
            or not p.get("input_bindings") or set(p.get("seeds",{}))!=set(core.SEEDS)):
        raise ValueError("Expected the matched recurrent exchange study")


def response_parent(p):
    pin = p["response_source"]
    path = Path(pin["path"])
    if set(pin)!={"path","sha256"} or sha(path)!=pin["sha256"]:
        raise ValueError("Unverified full-worker control")
    records = path.parent/"records"
    for f in (path,records/"endpoint.json",records/"recovery.pt"):
        if p["input_bindings"].get(str(f))!=sha(f):
            raise ValueError("Changed paired response reference")
    anchor = read(path)
    paired.settings(anchor)
    return anchor,records,pin["sha256"]


def validate(p):
    settings(p)
    anchor,_,_ = response_parent(p)
    same = ("models","fit_songs","manifest","held","pairs","excluded","forbidden_artists",
            "authorization","training_runtime","gpu_uuid","warmup_samples","scored_samples",
            "visit_source","schedule","order","transfer_source","frozen_result","seeds","recurrent_source")
    if (any(p[k]!=anchor[k] for k in same) or any(p["input_bindings"].get(k)!=v
            for k,v in anchor["input_bindings"].items())):
        raise ValueError("Changed data, seed or reference")
    assignments(p)
    for key in ("source_bindings","input_bindings"):
        for name,digest in p[key].items():
            if sha(name)!=digest:
                raise ValueError("Bound source or input changed: "+name)


class ExchangeTrial(paired.WorkerTrial):
    groups = ("head","workers","bridge")

    def initialize(self,peers,seed,arm,students):
        group = task.private(peers,seed,arm)
        if students:
            # Copy only the initial projections. Nonpersistent masks keep
            # the two routing constraints distinct on every reconstruction.
            group["bridge"].load_state_dict(students[ARMS[0]]["bridge"].state_dict(),strict=True)
        return group

    def inspect(self,group,arm):
        super().inspect(group,arm)
        task.inspect_bridge(group["bridge"],arm)

    def features(self,group,audio,guard):
        return core.context(group["workers"],audio,core.WARM,guard,exchange=group["bridge"])

    def loss_arm(self,arm):
        if arm not in ARMS:
            raise ValueError("Unknown exchange arm")
        return "response"


trial = ExchangeTrial(RECIPE,TRAINING,rate)
new,verify_opt,bundle,checked = trial.new,trial.verify_opt,trial.bundle,trial.checked
restore,update,fit = trial.restore,trial.update,trial.fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fit","score"))
    parser.add_argument("--plan",type=Path,required=True)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    p,h,out = read(args.plan),args.sha256,args.output
    require_cuda(p)
    if sha(args.plan)!=h or out.resolve()!=args.plan.resolve().parent/"records":
        raise ValueError("Use the registered plan and allocated records directory")
    prior.rhythm_frozen.configure_gpu(p)
    validate(p)
    with record_lock(out/"run.lock"):
        peers = core.data.load_peers(p)
        if args.stage=="fit":
            fit(p,h,out,peers)
        else:
            from . import latent_exchange_evaluation
            latent_exchange_evaluation.score(p,h,out,peers)
        core.data.verify_parents(peers)
        require_cuda(p)


if __name__=="__main__":
    main()
