"""Compare gradient weighting on the exact assignment training schedule.

All fit operations require the registered CUDA device. The commercial reader
may seek directly to a crop. Each complete page must reproduce the two
preceding studies before an optimizer can consume any of its waveforms.
"""
import argparse
from functools import partial
import math
from pathlib import Path
from types import SimpleNamespace

import torch

from . import recurrent_screen as core, ni_stem_crops as crops
from . import stem_assignment_training as earlier, stem_balance as task
from . import stem_blends_training as blends
from .peer_readout_training import read, record_lock, sha

ARMS = ("balance",)
BASE = earlier.ARMS[0]
PREVIEW = ("release", "start", *ARMS)
DEV, LIVE, TOTAL = earlier.DEV, earlier.LIVE, earlier.TOTAL
REPLAYS, INTERVAL, BATCHES = earlier.REPLAYS, earlier.INTERVAL, earlier.BATCHES
require_cuda, seal, rate = earlier.require_cuda, earlier.seal, earlier.rate
data, monitor = earlier.data, earlier.monitor
check_pin = earlier.check_pin
RECIPE = SimpleNamespace(arms=ARMS, steps=TOTAL, schema=task.SCHEMA)
RULE = earlier.RULE | dict(control=BASE, minimum_blend_gain_db=0.)
CONFIG = earlier.CONFIG | dict(schema=task.SCHEMA, arms=list(ARMS), primary=ARMS[0], control=BASE)
TRAINING = earlier.TRAINING | dict(
    geometry=[earlier.TRAINING["geometry"][0] | dict(arm=ARMS[0])],
    objective="balanced-assignment", balance=task.config(), unchanged_control=BASE,
    commercial_reader="aligned-native-alac-crops-v1", require_both_page_replays=True)


def settings(p):
    expected = CONFIG | dict(training=TRAINING, objective=RULE, live_contract=LIVE)
    if (not isinstance(p, dict) or any(p.get(k) != v for k, v in expected.items())
            or seal({k:p[k] for k in expected}) != seal(expected)
            or p.get("identity_check_only") or not p.get("stop_files") or not p.get("source_bindings")
            or not p.get("input_bindings") or set(p.get("seeds", {})) != set(core.SEEDS)):
        raise ValueError("Expected one CUDA gradient comparison and its fixed control")


def parent(p):
    return earlier.matched_parent(p, "assignment_source", earlier, BASE)


def validate(p):
    settings(p)
    prev, folder, key = parent(p)
    if (p["blend_source"] != prev["blend_source"]
            or read(folder / "result.json").get("matched_blend_replays") != 1362):
        raise ValueError("Changed matched audio, results or blend control")
    earlier.verify_inputs(p, prev, folder, key)


def control_history(p):
    return earlier.matched_history(*parent(p), loader=earlier.checked)


def match_page(p, h, out, page):
    earlier.match_page(p, h, out, page, reference="assignment_source")
    earlier.match_page(p, h, out, page)


def training_audio(p, tracks, item, length):
    """Retain the common full decoder for studio tracks and unsupported timelines."""
    original = blends.prior.rhythm_frozen
    if "path" in item:
        views = crops.cuts(item, length)
        if views is not None:
            return [{k:cut[k] for k in ("mixture", *original.ROLES)} for cut in views]
    return original.read_song(p, tracks, item, length)


def match_step(row, prior):
    name, = ARMS
    step = row["step"]
    if (type(step) is not int or not 1 <= step <= TOTAL
            or any(row[k] != prior[k] for k in ("step", "lr", "batch", "page", "exposure"))
            or set(row["values"]) != {name} or row["codes"] != {name:prior["codes"][BASE]}):
        raise ArithmeticError("Unexpected change of training batch or rates")
    values = row["values"][name]
    old = prior["values"][BASE]
    if (len(old) != 9 or len(values) != 9 + task.LOG_WIDTH or min(values[6:8]) <= 0.
            or not all(math.isfinite(v) for v in values) or values[8] < 0.):
        raise ArithmeticError("Invalid objective, gradient norms or diagnostics")
    if step == 1 and values[:9] != old:
        raise ArithmeticError("First assignment update changed")
    task.check_log(step, values[9:])


class BalanceTrial(blends.BlendTrial):
    def __init__(self):
        self.recipe, self.training, self.rate = RECIPE, TRAINING, rate
        self.checked = partial(blends.prior.engine.checked, recipe=RECIPE)

    def training_arm(self, arm):
        if arm != ARMS[0]:
            raise ValueError("Unknown gradient comparison")
        return earlier.BASE

    def prepare_page(self, p, h, out, peers, page):
        cache, pin = data.prepare(p, h, out, peers, page, reader=training_audio)
        match_page(p, h, out, page)
        return cache, pin

    def update(self, p, peers, cache, systems, step):
        row = super().update(p, peers, cache, systems, step)
        if step == 1:
            match_step(row, control_history(p)[0])
        return row

    def optimize(self, group, opt, ema, peers, guard, step, value, y, ordinary, blended, terms,
                 *, extra_music=None):
        """Separate the two derivatives before the existing group clipping and AdamW."""
        if (tuple(group) != task.GROUPS or y.device != DEV or value.device != DEV
                or any(t.device != DEV or not t.requires_grad or t.grad is not None for t in group.parameters())):
            raise RuntimeError("Clean CUDA gradient groups required")
        guard()
        total, dominant = earlier.assignment_term(value, y, ordinary, blended, step)
        details = [float(dominant.detach())]
        if step == 1:
            if extra_music is not None:
                raise ValueError("The first update must use only the control inputs")
            norms = self.advance(group, opt, total, ema, peers, guard)
            return total, norms, details + [0.] * task.LOG_WIDTH

        music, edits = task.objectives(*terms, dominant)
        if extra_music is not None:
            if (extra_music.device != DEV or extra_music.shape or not extra_music.requires_grad
                    or extra_music.dtype != total.dtype):
                raise ValueError("Expected a differentiable scalar on the training GPU")
            total = total + extra_music
            music = music + extra_music
        if (not torch.isfinite(total) or not torch.isclose(music + edits, total, rtol=1.e-5, atol=1.e-6)):
            raise ArithmeticError("Music and physical terms do not reproduce the original loss")
        groups = [tuple(net.parameters()) for net in group.values()]
        sizes = [sum(t.numel() for t in part) for part in groups]
        params = tuple(group.parameters())
        if [id(t) for part in groups for t in part] != [id(t) for t in params]:
            raise ArithmeticError("Inconsistent parameter ordering")

        def derivative(cost, keep):
            guard()
            tensors = torch.autograd.grad(cost, params, create_graph=False, retain_graph=keep)
            return pack(tensors).split(sizes)

        first = derivative(music, True)
        second = derivative(edits, False)
        recorded = []
        for part, a, b in zip(groups, first, second, strict=True):
            guard()
            change, info = task.direction(a, b)
            before = pack(part)
            for t, seed in zip(part, change.split([v.numel() for v in part]), strict=True):
                # Clipping mutates parameter gradients in place. The audit keeps
                # the original direction and compares it with the true step.
                t.grad = seed.reshape_as(t).clone()
            recorded.append((change, info, before))
        norms = self.apply_gradients(group, opt, ema, peers, guard)
        guard()
        for part, a, b, record in zip(groups, first, second, recorded, strict=True):
            change, info, before = record
            actual = before - pack(part)
            movement = task.movement(a, b, change, actual)
            details.extend(torch.cat((info, movement)).tolist())
        task.check_log(step, details[1:])
        return total, norms, details


def pack(tensors):
    if (not tensors or any(t.device != DEV or t.dtype != torch.float32 for t in tensors)):
        raise RuntimeError("All measured parameters and derivatives must be CUDA FP32")
    return torch.cat([x.detach().reshape(-1) for x in tensors])


trial = BalanceTrial()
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
            from . import stem_balance_evaluation
            stem_balance_evaluation.score(p, h, out, peers)
        core.data.verify_parents(peers)
        require_cuda(p)


if __name__ == "__main__":
    main()
