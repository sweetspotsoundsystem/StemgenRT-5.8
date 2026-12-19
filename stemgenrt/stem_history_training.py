"""Teach the live separator to recover when its stereo input changes songs.

The matched control keeps seven inputs on the whole schedule. After the
first update we also play one of the two original passages after a new
lead-in. Each view uses its own state. The loss uses isolated stems only
during training. Neither history selection nor a reset is added to playback.
"""
import argparse
from functools import partial
import math
from pathlib import Path
from types import SimpleNamespace

from . import recurrent_screen as core, stem_history as task
from . import stem_assignment_training as assignment, stem_balance_training as balance
from . import stem_blends_training as blends
from .peer_readout_training import read, record_lock, sha

ARMS = ("history",)
BASE = balance.ARMS[0]
PREVIEW = ("release", "start", *ARMS)
DEV, LIVE, TOTAL = balance.DEV, balance.LIVE, balance.TOTAL
REPLAYS, INTERVAL, BATCHES = balance.REPLAYS, balance.INTERVAL, balance.BATCHES
require_cuda, seal, rate = balance.require_cuda, balance.seal, balance.rate
data, monitor = balance.data, balance.monitor
check_pin = balance.check_pin
RECIPE = SimpleNamespace(arms=ARMS, steps=TOTAL, schema=task.SCHEMA)
RULE = balance.RULE | dict(control=BASE, minimum_assignment_gain_db=0.)
CONFIG = balance.CONFIG | dict(schema=task.SCHEMA, arms=list(ARMS), primary=ARMS[0], control=BASE)
TRAINING = balance.TRAINING | dict(
    geometry=[balance.TRAINING["geometry"][0] | dict(arm=ARMS[0])],
    objective="balanced-assignment-paired-history", history=task.config(),
    input_examples=balance.TRAINING["input_examples"] + TOTAL - 1,
    history_examples=TOTAL - 1, unchanged_control=BASE,
    page_controls=["blend_source", "assignment_source", "balance_source"])
CONTROL_WIDTH = 9 + balance.task.LOG_WIDTH


def settings(p):
    expected = CONFIG | dict(training=TRAINING, objective=RULE, live_contract=LIVE)
    if (not isinstance(p, dict) or any(p.get(k) != v for k, v in expected.items())
            or seal({k:p[k] for k in expected}) != seal(expected)
            or p.get("identity_check_only") or not p.get("stop_files") or not p.get("source_bindings")
            or not p.get("input_bindings") or set(p.get("seeds", {})) != set(core.SEEDS)):
        raise ValueError("Expected one CUDA matched-history trial and its fixed control")


def parent(p):
    return assignment.matched_parent(p, "balance_source", balance, BASE)


def validate(p):
    settings(p)
    prev, folder, key = parent(p)
    if (any(p[k] != prev[k] for k in ("assignment_source", "blend_source"))
            or read(folder / "result.json").get("matched_assignment_replays") != 1362):
        raise ValueError("Changed matched audio or controls")
    assignment.verify_inputs(p, prev, folder, key)


def control_history(p):
    return assignment.matched_history(*parent(p), loader=balance.checked)


def match_page(p, h, out, page):
    assignment.match_page(p, h, out, page, reference="balance_source")
    balance.match_page(p, h, out, page)


def history_view(step):
    selected, duration, offset = task.assignment(step)
    if step == 1:
        return None
    return dict(incoming=selected, fade=duration, offset=offset)


def matches_view(view, step):
    expected = history_view(step)
    if expected is None:
        return view is None
    return (isinstance(view, dict) and view == expected
            and all(type(v) is int for v in view.values()))


def match_step(row, prior):
    name, = ARMS
    step = row["step"]
    if (type(step) is not int or not 1 <= step <= TOTAL
            or any(row[k] != prior[k] for k in ("step", "lr", "batch", "page", "exposure"))
            or "history_view" not in row or not matches_view(row["history_view"], step)
            or set(row["values"]) != {name} or row["codes"] != {name:prior["codes"][BASE]}):
        raise ArithmeticError("Unexpected change to the batch, lead-in or rates")
    values = row["values"][name]
    old = prior["values"][BASE]
    if (len(old) != CONTROL_WIDTH or len(values) != CONTROL_WIDTH + len(task.COLUMNS)
            or min(values[6:8]) <= 0. or values[8] < 0.
            or not all(math.isfinite(v) for v in values)):
        raise ArithmeticError("Invalid objective, gradient norms or diagnostics")
    if step == 1 and values[:CONTROL_WIDTH] != old:
        raise ArithmeticError("First balance update changed")
    balance.task.check_log(step, values[9:CONTROL_WIDTH])
    task.check_log(step, values[CONTROL_WIDTH:])


class HistoryTrial(balance.BalanceTrial):
    def __init__(self):
        self.recipe, self.training, self.rate = RECIPE, TRAINING, rate
        self.checked = partial(blends.prior.engine.checked, recipe=RECIPE)

    def training_arm(self, arm):
        if arm != ARMS[0]:
            raise ValueError("Unknown history comparison")
        return assignment.BASE

    def prepare_page(self, p, h, out, peers, page):
        cache, pin = data.prepare(p, h, out, peers, page, reader=balance.training_audio)
        match_page(p, h, out, page)
        return cache, pin

    def input_views(self, audio, step):
        return task.training_batch(audio, step)

    def update(self, p, peers, cache, systems, step):
        row = blends.BlendTrial.update(self, p, peers, cache, systems, step)
        row["history_view"] = history_view(step)
        if step == 1:
            match_step(row, control_history(p)[0])
        return row

    def optimize(self, group, opt, ema, peers, guard, step, value, y, ordinary, blended, terms):
        if y.device != DEV or value.device != DEV:
            raise RuntimeError("Paired-history training requires CUDA")
        guard()
        extra, logged = task.additional(y, ordinary, step)
        cost, norms, audit = super().optimize(group, opt, ema, peers, guard, step, value,
                                             y[:7], ordinary, blended, terms, extra_music=extra)
        return cost, norms, audit + logged


trial = HistoryTrial()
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
    blends.prior.rhythm_frozen.configure_gpu(p)
    validate(p)
    with record_lock(out/"run.lock"):
        peers = core.data.load_peers(p)
        if args.stage == "fit":
            fit(p, h, out, peers)
        else:
            from . import stem_history_evaluation
            stem_history_evaluation.score(p, h, out, peers)
        core.data.verify_parents(peers)
        require_cuda(p)


if __name__ == "__main__":
    main()
