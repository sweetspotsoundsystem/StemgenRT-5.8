"""Exercise the suffix replay accounting with a deterministic, parameter-free signal."""
import copy

import pytest
import torch

from stemgenrt import bass_state_crossover_evaluation as job
from stemgenrt import bass_state_crossover as c


def fake_state(batch, fill):
    shapes = ((batch, 2, 3968), (2, batch*17, 80), (2, batch, 160), (batch, 1, 2, 128))
    return c.BandState(*(torch.full(shape, fill if i else 0., dtype=torch.float32)
                         for i, shape in enumerate(shapes)))


class Signal:
    """Five independent pulses. The last state affects only the first hop."""
    def __init__(self, failure=None):
        self.result = torch.zeros(2, 2, c.END)
        self.ok = torch.tensor(True)
        self.failure = failure
        self.next = c.LEFT

    def step(self):
        sl = self.result[..., self.next:self.next+c.BLOCK]
        sl.zero_()
        if self.next == c.LEFT:
            for j, v in enumerate(c.components(c.paths(self.state, 0))):
                sl[0, 0, 43+j] = v.flatten()[0]
            tail = self.state.spectral_numerator_tail[0, 0, 0, 0]
            if self.failure == "carry":
                sl[0, 0, 128] = tail
            if self.failure == "cross":
                sl[1, 0, 0] = tail
            if self.failure == "control":
                sl[0, 1, 0] = 1.
            if self.failure == "aligned":
                self.ok.fill_(False)
            if self.failure == "finite":
                sl[0, 0, 0] = torch.nan
        self.next += c.BLOCK


def simulate(problem=None):
    actor = Signal(problem)
    target = torch.zeros(2, c.RIGHT-c.LEFT)
    target[0, :5] = 1.
    return job.one_boundary(actor, {"stop_files":[]}, fake_state(2, 0.), fake_state(1, 1.),
                            target, actor.result.clone(), 0)


def test_exact_factorial_suite():
    result = simulate()
    assert result["effects"]["numerators"] == dict.fromkeys(c.ORDER, 120)
    assert result["paired_repeats"] == 32 and result["tail_pairs"] == 16 and result["hop"] == 18433
    for mask, trial in enumerate(result["trials"]):
        assert trial["mask"] == mask
        assert trial["retained"] == trial["outside"] == 5 - mask.bit_count()
        assert trial["cleared"] == mask.bit_count() and trial["introduced"] == 0
        assert trial["squared_error"] == 5 - mask.bit_count()
        assert c.unpack(trial["locations"])[0, :5].tolist() == [not mask & 1 << i for i in range(5)]


@pytest.mark.parametrize("problem", ["carry", "cross", "control", "aligned", "finite"])
def test_guard_controls(problem):
    with pytest.raises(ArithmeticError):
        simulate(problem)


@pytest.mark.parametrize("start", [1, 128, c.LEFT+128, c.END, c.END+c.BLOCK])
def test_unaligned_start(start):
    actor = Signal()
    actor.next = start
    with pytest.raises(ValueError):
        job.advance(actor, {"stop_files":[]})


@pytest.mark.parametrize("key", ["retained", "original", "cleared", "outside", "introduced", "squared_error", "peak", "locations"])
def test_independent_sample_checks(key):
    a = torch.zeros(2, 65536)
    b = a.clone()
    b[1, 15:21] = 1.
    t = a.clone()
    t[1, 19:25] = 2.
    stats = c.compare(a,b,t)
    job.check_scores(a,b,t,stats)
    if key == "locations":
        stats[key] = c.pack(c.unpack(stats[key])[:, ::-1])
    else:
        stats[key] += .25
    with pytest.raises(ArithmeticError):
        job.check_scores(a,b,t,stats)


def cases():
    result = []
    for panel in ["commercial", "studio"]:
        rows = []
        for lead in c.LEADS:
            trials = [dict(mask=m, outside=10, original=100, introduced=1) for m in c.MASKS]
            if panel == "studio":
                trials[15].update(outside=0, original=0, introduced=0)
            rows.append(dict(lead=lead, trials=trials))
        result.append(dict(panel=panel, rows=rows))
    return result


@pytest.mark.parametrize("mask", range(32))
@pytest.mark.parametrize("panel", [0,1])
def test_only_prespecified_mask_decides(panel, mask):
    records = cases()
    assert job.summarize(records)["recurrent_sufficient"]
    records[panel]["rows"][0]["trials"][mask]["outside"] = 99
    assert job.summarize(records)["recurrent_sufficient"] == (mask != 15)


@pytest.mark.parametrize("i", range(6))
def test_only_lead_zero_decides(i):
    records = cases()
    records[0]["rows"][i]["trials"][15]["introduced"] = 2
    assert job.summarize(records)["recurrent_sufficient"] == (i != 0)


@pytest.mark.parametrize("change", ["order", "case", "row", "lead", "mask", "trial", "extra"])
def test_reject_incomplete_crossover(change):
    records = cases()
    row = records[1]["rows"][1]
    if change == "order":
        records.reverse()
    elif change == "case":
        records.pop()
    elif change == "row":
        records[1]["rows"].pop()
    elif change == "lead":
        row["lead"] = 4
    elif change == "mask":
        row["trials"][0]["mask"] = 1
    elif change == "trial":
        row["trials"].pop()
    else:
        records.append(copy.deepcopy(records[-1]))
    with pytest.raises(ValueError):
        job.summarize(records)
