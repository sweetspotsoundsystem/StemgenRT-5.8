"""Fit the supervised rhythm targets on CUDA and verify an exact fixed-target replica."""
from functools import partial
from pathlib import Path

import torch

from . import agreed_rhythm as model, checkpoint, feasible_rhythm_data as data
from . import feasible_rhythm_training as trainer
from .peer_readout_training import read, save, sha


def check_plan(p, path, digest):
    trainer.check_plan(p, path, digest, schema=model.SCHEMA, arms=model.ARMS)
    earlier = read(p["replica_plan"])
    keys = ("models", "joint", "seed", "schedule", "order", "training_runtime", "manifest",
            "learning_rate", "decay", "ema", "batch_size", "optimizer_updates")
    rule = p["objective"]
    if (earlier["schema"] != data.SCHEMA or any(earlier[k] != p[k] for k in keys)
            or rule["primary"] != model.PRIMARY or rule["block"] != model.BLOCK
            or rule["limit"] != model.LIMIT or rule["floor"] != model.FLOOR
            or p["analytic_fits"] != 2*len(p["schedule"])*(data.SCORED//model.BLOCK)
            or {k:len(v) for k,v in p["held"].items()} != rule["counts"]
            or len({t["artist"] for rows in p["held"].values() for t in rows}) != sum(rule["counts"].values())):
        raise ValueError("Changed reference target experiment")
    for f in ("replica_plan", "replica_endpoint", "replica_checkpoint"):
        if sha(p[f]) != p["input_bindings"][p[f]]:
            raise ValueError("Replica inputs changed")


def check_solver():
    """CUDA-only examples with known diagonal, correlated and degenerate solutions."""
    if not torch.cuda.is_available():
        raise RuntimeError("Target checks require CUDA")
    def values(*xs):
        return torch.tensor(xs, device="cuda:0", dtype=torch.float64)
    args = (values(1, 1, 2, 2, 0, 0, 1), values(1, 1, 2, 2, 0, 1, 1),
            values(0, 0, 1, -1, 0, 0, 1), values(1, -1, 2, 5, 0, 0, 1),
            values(1, 3, 2.5, -1, 0, .25, 1))
    shared, x, y = model.box(*args)
    torch.testing.assert_close(shared, values(1, 1, .75, 2, 0, .25, .5), rtol=0., atol=1.e-14)
    torch.testing.assert_close(x[:5], values(1, 0, .5, 2, 0), rtol=0., atol=1.e-14)
    torch.testing.assert_close(y[:6], values(1, 2, 1, .5, 0, .25), rtol=0., atol=1.e-14)
    if (x+y)[-1].item() != 1.:
        raise ArithmeticError("Incorrect solution on a singular edge")
    # A complete stereo fixture with a known residual and exact per-source solution.
    dry = torch.zeros(1, 2, 3*model.BLOCK, device="cuda:0")
    base = torch.zeros(1, 4, *dry.shape[1:], device="cuda:0")
    move = torch.zeros_like(base[:,:2])
    move[:,0,0,model.BLOCK:] = .25
    move[:,1,1,model.BLOCK:] = -.125
    truth = base.clone()
    truth[:,0] = .5*move[:,0]
    truth[:,1] = 1.5*move[:,1]
    truth[:,3] = -(truth[:,0]+truth[:,1])
    _, a, b, errors = model.select(dry,base,truth,move)
    torch.testing.assert_close(a[0], values(0, .5, .5), rtol=0., atol=1.e-13)
    torch.testing.assert_close(b[0], values(0, 1.5, 1.5), rtol=0., atol=1.e-13)
    if not (errors[-1] < 1.e-20).all():
        raise ArithmeticError("Incorrect stereo training fixture")


def verify_replica(p, out):
    """Require every step and both final sets of weights to match the earlier joint arm."""
    previous = read(p["replica_endpoint"])
    if (previous["identity"]["plan_sha256"] != sha(p["replica_plan"])
            or previous["checkpoint_sha256"] != sha(p["replica_checkpoint"])
            or previous["updates"] != p["optimizer_updates"]):
        raise ValueError("Invalid original training receipt")
    old, new = (torch.load(f, map_location="cpu", weights_only=True)
                for f in (p["replica_checkpoint"], Path(out)/"current.pt"))
    if old["step"] != new["step"] or new["step"] != p["optimizer_updates"]:
        raise ValueError("Different update counts")
    for a,b in zip(old["history"],new["history"],strict=True):
        if (a["batch"] != b["batch"] or a["device"] != "cuda:0" or b["device"] != "cuda:0"
                or any(a[k][0] != b[k][0] for k in ("loss","norm"))):
            raise ArithmeticError("Fixed-label training trace diverged")
    hashes = {}
    for role in ("raw","ema"):
        left,right = ({k:v for k,v in state[role].items() if k.startswith("joint.")} for state in (old,new))
        if not left or set(left) != set(right) or any(not torch.equal(t,right[k]) for k,t in left.items()):
            raise ArithmeticError("Fixed-label weights changed")
        hashes[role] = checkpoint.state_sha256(left)
    for i in range(len(old["raw"])//len(model.ARMS)):
        left, right = old["adam"]["state"][i], new["adam"]["state"][i]
        if set(left) != set(right) or any(not torch.equal(v,right[k]) for k,v in left.items()):
            raise ArithmeticError("Fixed-label optimizer state changed")
    return hashes


def train(p, digest, out):
    rows = []
    schedule = partial(data.training_example, targets=partial(model.labels,audit=rows))
    trainer.train(p,digest,out,example=schedule,arms=model.ARMS,check_device=check_solver)
    if len(rows) != len(p["schedule"]) or 2*sum(r["blocks"] for r in rows) != p["analytic_fits"]:
        raise ValueError("Incomplete target inventory")
    replica = verify_replica(p,out)
    record = dict(plan_sha256=digest, replica=replica, device="cuda:0", fit=rows,
                  feature_hash=read(out/"endpoint.json")["identity"]["features_sha256"],
                  endpoint_sha256=sha(out/"endpoint.json"), exact=True)
    if (out/"targets.json").exists() and read(out/"targets.json") != record:
        raise ValueError("Target audit changed on recovery")
    save(out/"targets.json",record)


def deploy(p,digest,out,device):
    proof = read(out/"targets.json")
    if (proof["plan_sha256"] != digest or proof["endpoint_sha256"] != sha(out/"endpoint.json")
            or proof["device"] != "cuda:0" or not proof["exact"] or proof["replica"] != verify_replica(p,out)):
        raise ValueError("Missing matched training replica")
    return trainer.deploy(p,digest,out,device,arms=model.ARMS)
