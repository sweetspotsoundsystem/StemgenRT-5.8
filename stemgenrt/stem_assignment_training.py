"""Single CUDA comparison against the complete, pinned separate-blend run.

Use the same trainer, music, optimizer and source-specific rotations as the
matched control. Only the candidate is fitted here. The first update remains
unchanged so that all losses and gradient norms can be checked exactly.
"""
import argparse
from functools import partial
import math
from pathlib import Path
from types import SimpleNamespace

import torch

from . import recurrent_screen as core, stem_assignment as task
from . import stem_blends_training as control, stem_blends_trajectory as monitor
from .peer_readout_training import read, record_lock, sha

ARMS = ("assignment",)
BASE = "separate"
PREVIEW = ("release", "start", *ARMS)
DEV, LIVE, TOTAL = control.DEV, control.LIVE, control.TOTAL
REPLAYS, INTERVAL, BATCHES = control.REPLAYS, control.INTERVAL, control.BATCHES
require_cuda, seal, rate = control.require_cuda, control.seal, control.rate
data = control.data
RECIPE = SimpleNamespace(arms=ARMS, steps=TOTAL, schema=task.SCHEMA)
RULE = control.RULE | dict(control=BASE, minimum_dense_gain_db=.2,
                          minimum_dense_matched_db=.05, minimum_source_share=.01)
CONFIG = control.CONFIG | dict(schema=task.SCHEMA, arms=list(ARMS), primary=ARMS[0],
                               control=BASE, optimizer_updates=TOTAL,
                               repeated_updates=len(REPLAYS))
TRAINING = control.TRAINING | dict(
    geometry=[control.geometry(BASE) | dict(arm=ARMS[0])],
    objective="moving-fader-paired-blends-and-dominant-stem-projection",
    assignment=task.config(), unchanged_control=BASE, control_trained_here=False)


def settings(p):
    expected = CONFIG | dict(training=TRAINING, objective=RULE, live_contract=LIVE)
    if (not isinstance(p, dict) or any(p.get(k) != v for k, v in expected.items())
            or seal({k:p[k] for k in expected}) != seal(expected)
            or p.get("identity_check_only") or not p.get("stop_files") or not p.get("source_bindings")
            or not p.get("input_bindings") or set(p.get("seeds", {})) != set(core.SEEDS)):
        raise ValueError("Expected one registered assignment candidate and its fixed blend control")


def check_pin(p, path):
    if (not path.is_file() or path.resolve() != path
            or p["input_bindings"].get(str(path)) != sha(path)):
        raise ValueError("Unverified matched blend input")


def matched_parent(p, name, previous, arm):
    pin = p[name]
    path = Path(pin["path"])
    check_pin(p, path)
    if set(pin) != {"path", "sha256"} or pin["sha256"] != sha(path):
        raise ValueError("Changed blend plan")
    older = read(path)
    previous.settings(older)
    folder = path.parent / "records"
    for name in ("endpoint.json", "recovery.pt", "result.json"):
        check_pin(p, folder/name)
    endpoint = read(folder/"endpoint.json")
    if (endpoint["plan_sha256"] != pin["sha256"]
            or endpoint["recovery_sha256"] != sha(folder/"recovery.pt")
            or endpoint["optimizer_updates"] != previous.CONFIG["optimizer_updates"]
            or arm not in endpoint["ema"] or endpoint["device"] != "cuda:0"
            or endpoint["gpu_uuid"] != p["gpu_uuid"]):
        raise ValueError("Incorrect matched endpoint")
    return older, folder, pin["sha256"]


def parent(p):
    return matched_parent(p, "blend_source", control, BASE)


def validate(p):
    settings(p)
    verify_inputs(p, *parent(p))


def verify_inputs(p, previous, folder, key):
    """Bind audio, ordering, control evidence and executable sources before fitting."""
    same = ("models", "fit_songs", "manifest", "held", "pairs", "excluded", "forbidden_artists",
            "authorization", "training_runtime", "gpu_uuid", "warmup_samples", "scored_samples",
            "schedule", "order", "visits", "visit_source", "transfer_source", "frozen_result",
            "seeds", "recurrent_source", "response_source", "exchange_source")
    if (any(p[k] != previous[k] for k in same) or any(p["input_bindings"].get(k) != v
            for k, v in previous["input_bindings"].items())):
        raise ValueError("Changed matched inputs or runtime")
    data.assignments(p)
    monitor.slots(p)
    prior = read(folder/"result.json")
    if (prior["plan_sha256"] != key or prior["endpoint_sha256"] != sha(folder/"endpoint.json")
            or len(prior["files"]) != 319 or prior["physical_inputs"] != 1362):
        raise ValueError("Incomplete matched measurements")
    for path in [*(folder/f"features-{i}.json" for i in range(TRAINING["pages"])),
                 *(folder/f"trajectory-{s}.json" for s in monitor.MARKS),
                 *(folder/f for f in prior["files"])]:
        check_pin(p, path)
    for section in ("source_bindings", "input_bindings"):
        for name, digest in p[section].items():
            if sha(name) != digest:
                raise ValueError("A bound input or source changed")


def control_history(p):
    return matched_history(*parent(p), loader=control.checked)


def matched_history(previous, folder, digest, *, loader):
    endpoint = read(folder/"endpoint.json")
    state = loader(folder/"recovery.pt", endpoint["recovery_sha256"], digest)
    if (state["step"] != TOTAL or seal(state) != endpoint["logical_state"]
            or previous["order"] != [x["batch"] for x in state["history"]]):
        raise ValueError("Invalid control history")
    return state["history"]


def match_step(row, prior):
    name, = ARMS
    step = row["step"]
    if (type(step) is not int or not 1 <= step <= TOTAL
            or any(row[k] != prior[k] for k in ("step", "lr", "batch", "page", "exposure"))
            or set(row["values"]) != {name} or row["codes"] != {name:prior["codes"][BASE]}):
        raise ArithmeticError("Control and candidate used different examples or schedules")
    actual = row["values"][name]
    old = prior["values"][BASE]
    if (len(actual) != 9 or len(old) != 8 or not all(math.isfinite(v) for v in actual)
            or min(actual[-3:-1]) <= 0. or actual[-1] < 0.):
        raise ArithmeticError("Invalid assignment objective or gradient check")
    if step == 1 and (actual[:-1] != old or actual[-1] != 0.):
        raise ArithmeticError("Unweighted first update failed to reproduce the control")


def match_page(p, h, out, page, *, reference="blend_source"):
    folder = Path(p[reference]["path"]).parent / "records"
    name = f"features-{page}.json"
    check_pin(p, folder/name)
    before, after = read(folder/name), read(out/name)
    if (before["plan_sha256"] != p[reference]["sha256"]
            or after != before | dict(plan_sha256=h)):
        raise ArithmeticError("Training clip or page receipt differs from the matched blend")


def assignment_term(value, outputs, ordinary, blended, step):
    """Use both ordinary and complementary music, leaving physical controls untouched."""
    if (type(step) is not int or not 1 <= step <= TOTAL or outputs.ndim != 4
            or outputs.shape[:3] != (7, 4, 2) or ordinary.shape != outputs[:2].shape
            or blended.shape != ordinary.shape or ordinary.requires_grad or blended.requires_grad):
        raise ValueError("Invalid assignment step or music batch")
    if step == 1:
        return value, value.new_zeros(())
    estimate = torch.cat((outputs[:4:2], outputs[4:6]))
    cost = task.objective(estimate, torch.cat((ordinary, blended)))
    return value + task.WEIGHT*cost, cost


class AssignmentTrial(control.BlendTrial):
    """The baseline is an existing fit. Allocate only one set of Adam moments."""

    def __init__(self):
        self.recipe, self.training, self.rate = RECIPE, TRAINING, rate
        self.checked = partial(control.prior.engine.checked, recipe=RECIPE)

    def training_arm(self, arm):
        if arm != ARMS[0]:
            raise ValueError("Unknown assignment arm")
        return BASE

    def prepare_page(self, p, h, out, peers, page):
        cache, pin = super().prepare_page(p, h, out, peers, page)
        match_page(p, h, out, page)
        return cache, pin

    def augment(self, value, outputs, ordinary, blended, step):
        total, term = assignment_term(value, outputs, ordinary, blended, step)
        return total, [float(term.detach())]

    def update(self, p, peers, cache, systems, step):
        row = super().update(p, peers, cache, systems, step)
        if step == 1:
            match_step(row, control_history(p)[0])
        return row


trial = AssignmentTrial()
checked, fit, restore = trial.checked, trial.fit, trial.restore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    p, h, out = read(args.plan), args.sha256, args.output
    require_cuda(p)
    if sha(args.plan) != h or out.resolve() != args.plan.resolve().parent/"records":
        raise ValueError("Use the registered plan and its allocated records directory")
    control.prior.rhythm_frozen.configure_gpu(p)
    validate(p)
    with record_lock(out/"run.lock"):
        peers = core.data.load_peers(p)
        if args.stage == "fit":
            fit(p, h, out, peers)
        else:
            from . import stem_assignment_evaluation
            stem_assignment_evaluation.score(p, h, out, peers)
        core.data.verify_parents(peers)
        require_cuda(p)


if __name__ == "__main__":
    main()
