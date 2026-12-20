"""Compare the continued separator with its exact starting weights on the original panels."""
from functools import partial

import torch

from . import recurrent_screen as core, stem_assignment_evaluation as earlier
from . import stem_balance_evaluation as balance
from . import stem_extension_training as train, stem_extension_export as export
from .peer_readout_training import read, save, sha

base, paired = earlier.base, earlier.paired
METHODS = (*balance.METHODS, *train.ARMS)
PROGRAM = paired.PROGRAM | dict(methods=list(METHODS), trajectory_steps=list(train.monitor.MARKS),
                                matched_balance_replays=1362)
SINGLE, controls = base.SINGLE, base.controls
read_groups = partial(base.read_groups, methods=METHODS)
music = partial(base.music, methods=METHODS, controls=METHODS[1:-1])
total_error = partial(base.total_error, methods=METHODS)
removal_summary = partial(paired.removal_summary, methods=METHODS)
DEV, metrics = train.DEV, earlier.metrics
dense_music = partial(earlier.dense_music, methods=METHODS, rule=train.RULE)
screen_card = partial(earlier.screen_card, methods=METHODS, rule=train.RULE)
outcomes = partial(earlier.outcomes, methods=METHODS, rule=train.RULE)
receipt = partial(base.receipt, methods=METHODS, program=PROGRAM, decision=outcomes)
score_batch = partial(earlier.score_batch, methods=METHODS)
matched_record = partial(earlier.matched_record, methods=METHODS)
compare_matched = partial(earlier.compare_matched, methods=METHODS, trial=train)
compare_final = partial(earlier.compare_final, trial=train)


def variants(p, h, out, peers):
    train.require_cuda(p)
    weights = export.endpoint(p, out, h)
    previous, path, pin = train.parent(p)
    heads, controls = balance.variants(previous, pin, path, peers)
    fitted = {key: export.build(peers, heads["start"], weights, key) for key in train.ARMS}
    earlier.verify_workers(peers, fitted.values())
    models = controls | fitted
    if (*core.BENCHMARKS, *models) != METHODS:
        raise ValueError("Incomplete baseline replay")
    return heads, models


def calculate(p, peers, nets, items, repeat):
    return paired.calculate(p, peers, nets, items, repeat, methods=METHODS, evaluate=score_batch)


@torch.inference_mode()
def score(p, h, out, peers):
    train.require_cuda(p)
    if (out / "result.json").exists():
        raise ValueError("This screen is already complete")
    nets = variants(p, h, out, peers)
    record = receipt(p, h, out, partial(calculate, p, peers, nets))
    train.require_cuda(p)
    core.data.verify_parents(peers)
    ep = read(out / "endpoint.json")
    pins = train.monitor.verify(p, h, out, train.TOTAL, ep["logical_state"], methods=train.PREVIEW)
    if pins != ep["trajectory"]:
        raise ArithmeticError("Unexpected development previews")
    compare_final(p, out)
    record["matched_balance_replays"] = compare_matched(p, out, record)
    train.require_cuda(p)
    save(out / "result.json", record)
    print("Completed the matched comparison", sha(out / "result.json"), record["outcomes"]["screen"], flush=True)
