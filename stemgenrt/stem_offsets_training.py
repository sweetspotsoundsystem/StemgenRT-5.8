"""Train on different alignments of drums and bass from the same stereo mix.

Reuse the earlier supervised intervals, the complete balanced moving average
and a fresh optimizer. Keep the first update identical to the prefix control.
Then change only the bass timing in four training-only companion examples.
The exported separator still sees one unmodified stereo signal.
"""
import argparse
from functools import partial
import math
from pathlib import Path
from types import SimpleNamespace

import torch

from . import checkpoint, stem_balance_export as origin
from . import recurrent_screen as core, stem_offsets as task
from . import stem_assignment_training as assignment, stem_balance_training as balance
from . import stem_blends_training as blends
from .peer_readout_training import read, record_lock, sha

ARMS = ("offsets",)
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
    objective="balanced-assignment-and-bass-timing", offsets=task.config(),
    input_examples=balance.TRAINING["input_examples"]+4*(TOTAL-1), timing_examples=4*(TOTAL-1),
    initialization="balance-final-ema", cumulative_updates=2*TOTAL, unchanged_control=BASE,
    distinct_additional_target_samples=task.TARGET * balance.TRAINING["distinct_excerpts"],
    page_controls=["blend_source", "assignment_source", "balance_source"])
CONTROL_WIDTH = 9 + balance.task.LOG_WIDTH


def settings(p):
    expected = CONFIG | dict(training=TRAINING, objective=RULE, live_contract=LIVE)
    if (not isinstance(p, dict) or any(p.get(k) != v for k, v in expected.items())
            or seal({k:p[k] for k in expected}) != seal(expected)
            or p.get("identity_check_only") or not p.get("stop_files") or not p.get("source_bindings")
            or not p.get("input_bindings") or set(p.get("seeds", {})) != set(core.SEEDS)):
        raise ValueError("Expected one CUDA bass timing trial and its fixed control")


def parent(p):
    return assignment.matched_parent(p, "balance_source", balance, BASE)


def validate(p):
    settings(p)
    prev, folder, key = parent(p)
    if (any(p[k] != prev[k] for k in ("assignment_source", "blend_source"))
            or read(folder / "result.json").get("matched_assignment_replays") != 1362):
        raise ValueError("Changed matched audio or controls")
    assignment.verify_inputs(p, prev, folder, key)
    if task.coverage(p)["distinct_target_samples"] != TRAINING["distinct_additional_target_samples"]:
        raise ValueError("Changed number of training targets")


def control_history(p):
    previous, folder, key = parent(p)
    rows = assignment.matched_history(previous, folder, key, loader=balance.checked)
    fingerprint = read(folder/"endpoint.json")["ema"][BASE]
    return [row | dict(offsets_view=task.address(p, row["step"]),
                       origin=fingerprint if row["step"] == 1 else None) for row in rows]


def match_page(p, h, out, page):
    assignment.match_page(p, h, out, page, reference="balance_source")
    balance.match_page(p, h, out, page)


def match_step(row, prior):
    """Keep the control's songs and gains. The crop and louder instance may change."""
    name, = ARMS
    step = row["step"]
    if (type(step) is not int or not 1 <= step <= TOTAL
            or not isinstance(row.get("exposure"), tuple) or "origin" not in row
            or "offsets_view" not in row
            or any(row[k] != prior[k] for k in ("step", "lr", "batch", "page", "origin"))
            or row["exposure"][:2] != prior["exposure"][:2] or len(row["exposure"]) != 3
            or row["exposure"][:2] != blends.focus.assignment(step)
            or seal(row["offsets_view"]) != seal(prior["offsets_view"])
            or set(row["values"]) != {name} or row["codes"] != {name:prior["codes"][BASE]}):
        raise ArithmeticError("Changed training schedule, origin or prefix")
    values = row["values"][name]
    if (len(prior["values"][BASE]) != CONTROL_WIDTH
            or len(values) != CONTROL_WIDTH + len(task.COLUMNS)
            or min(values[6:8]) <= 0. or values[8] < 0. or step == 1 and values[8] != 0.
            or not all(type(v) is float and math.isfinite(v) for v in values)):
        raise ArithmeticError("Invalid gradient or objective measurements")
    balance.task.check_log(step, values[9:CONTROL_WIDTH])
    task.check_log(step, row["exposure"][2], values[CONTROL_WIDTH:])


def fingerprint(p, student, moving):
    """Prove that both full models have the same parameters as the bound parent."""
    endpoint = Path(p["balance_source"]["path"]).parent/"records/endpoint.json"
    check_pin(p, endpoint)
    expected = read(endpoint)["ema"][BASE]
    if any(checkpoint.state_sha256(net.state_dict()) != expected for net in (student, moving)):
        raise ArithmeticError("The student or the moving average differs from its parent")
    return expected


class OffsetsTrial(balance.BalanceTrial):
    def __init__(self):
        self.recipe, self.training, self.rate = RECIPE, TRAINING, rate
        self.checked = partial(blends.prior.engine.checked, recipe=RECIPE)

    def training_arm(self, arm):
        if arm != ARMS[0]:
            raise ValueError("Unknown timing arm")
        return assignment.BASE

    def prepare_page(self, p, h, out, peers, page):
        cache, pin = data.prepare(p, h, out, peers, page, reader=balance.training_audio)
        match_page(p, h, out, page)
        return cache, pin

    def new(self, p, peers):
        require_cuda(p)
        previous, folder, key = parent(p)
        weights = origin.endpoint(previous, folder, key)[BASE]
        students, ema, opts = super().new(p, peers)
        name, = ARMS
        for net in (students[name], ema[name]):
            require_cuda(p)
            net.load_state_dict(weights, strict=True)
        if opts[name].state:
            raise ArithmeticError("The new pass requires empty Adam moments")
        fingerprint(p, students[name], ema[name])
        return students, ema, opts

    def features(self, group, audio, guard):
        return core.context(group["workers"], audio, task.PRE, guard)

    def update(self, p, peers, cache, systems, step):
        """Use the same 176 hops of history and measure three timing losses."""
        require_cuda(p)
        guard = partial(require_cuda, p)
        view = task.address(p, step)
        indices = p["order"][step-1]
        pairs = [cache[k] for k in (*indices, view["donor"])]
        if any(v.device != DEV for pair in pairs for v in pair):
            raise RuntimeError("Require registered CUDA training pairs")
        x, t = task.rebuild(*pairs, view["mode"])
        target, dry = (z[..., task.PRE:] for z in (t, x))
        students, ema, opts = systems
        name, = ARMS
        group, opt = students[name], opts[name]
        if any(v.device != DEV or not v.requires_grad for v in group.parameters()):
            raise RuntimeError("Use trainable workers on the registered GPU")
        initial = fingerprint(p, group, ema[name]) if step == 1 else None
        for k, params in zip(group.keys(), opt.param_groups, strict=True):
            params["lr"] = rate(step, k)
        opt.zero_grad(set_to_none=True)

        with torch.no_grad():
            fixed = core.context(peers, x, task.PRE, guard)
            prepared = blends.prior.base.targets(core.refine(fixed, None, "release"), target, dry)
            del fixed
            exposed, labels, which = blends.focus.example(x[::2], t[::2], step, task.PRE)
            role, level = blends.focus.assignment(step)
            powers = target[::2,role].double().square().sum((1, 2)).tolist()
            chosen = int(which.item())
            task.prefix.check_log(chosen, powers)
            arm = self.training_arm(name)
            stereo, truth = blends.task.blend(x[::2], t[::2], step, arm)
            audio, timing = task.training_batch(torch.cat((x, stereo, exposed)), t[::2], step)
        rows = self.features(group, audio, guard)
        y = core.refine(rows, group["head"], "joint")
        normal, natural, control = blends.prior.base.objective(y[:4], prepared, "joint")
        blended = truth[..., task.PRE:]
        direct, identity = blends.loss.terms(y[:4:2], y[4:6], target[::2], blended,
                                             dry[::2], step, arm)
        extra = (1.-blends.loss.CONSISTENCY)*direct + blends.loss.CONSISTENCY*identity
        protection = blends.focus.objective(y[6:7], labels[..., task.PRE:], role)
        value = normal + blends.loss.WEIGHT*extra + blends.focus.WEIGHT*protection
        terms = (natural, control, direct, identity, protection)
        guard()
        original, change, measurements = task.additional(y, target[::2], timing, step)
        task.check_log(step, chosen, powers+measurements)
        value, norms, details = self.optimize(group, opt, ema[name], peers, guard, step,
                                             value, original, target[::2], blended, terms,
                                             extra_music=change)
        stats = [float(v.detach()) for v in (value, *terms)] + norms + details + powers + measurements
        row = dict(step=step, batch=indices, lr=[rate(step, k) for k in self.groups],
                   values={name:stats}, exposure=(role, level, chosen), page=(step-1)//BATCHES,
                   codes={name:blends.task.assignment(step, arm)}, origin=initial, offsets_view=view)
        if step == 1:
            match_step(row, control_history(p)[0])
        return row


trial = OffsetsTrial()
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
            from . import stem_offsets_evaluation
            stem_offsets_evaluation.score(p, h, out, peers)
        core.data.verify_parents(peers)
        require_cuda(p)


if __name__ == "__main__":
    main()
