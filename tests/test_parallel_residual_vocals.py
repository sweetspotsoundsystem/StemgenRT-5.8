from threading import Barrier
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from stemgenrt.parallel_residual_vocals import ParallelSession
from stemgenrt.parallel_vocal_evaluation import criteria


class Delay:
    """A delayed branch with an explicit history and a rendezvous for its two workers."""
    def __init__(self, kind, rendezvous=None):
        self.kind, self.rendezvous = kind, rendezvous
        self.calls = []

    def get_inputs(self):
        return [SimpleNamespace(name=k, shape=(1, 2, 128)) for k in ("audio_chunk", "history")]

    def run(self, requested, inputs):
        if self.rendezvous:
            self.rendezvous.wait(timeout=3)
        chunk, previous = inputs["audio_chunk"], inputs["history"]
        self.calls.append(chunk.copy())
        if self.kind == "parent":
            d, b, v = previous*.125, previous*.25, previous*.5
            stems = np.stack((d, b, v, previous-((d+b)+v)), axis=1)
        else:
            factor = .25 if self.kind == "bass" else .1
            stems = (previous*factor)[:, None]
        return [stems, chunk.copy()]


def test_parallel_tasks_receive_first_pass_audio_and_flush_two_real_hops():
    join = Barrier(2)
    base, bass, donor = Delay("parent"), Delay("bass", join), Delay("vocals", join)
    knots = torch.full((3,), .75, dtype=torch.float64)
    x = np.linspace(-.5, .75, 256, dtype=np.float32).reshape(1, 2, 128)
    zero = np.zeros_like(x)
    with ParallelSession(base, bass, donor, .53, knots) as host:
        for attempt in range(2):
            host.reset()
            outputs = [host.step(x), host.step(x, 27), host.step(zero, 0), host.step(zero, 0)]
            assert host.graph_alignment_samples == 256 and host.flush_hops == 2
            assert not np.any(outputs[:2]) and np.any(outputs[2]) and np.any(outputs[3][..., :27])
            assert not np.any(outputs[3][..., 27:])
            np.testing.assert_array_equal(bass.calls[-3], x-.125*x)
            np.testing.assert_array_equal(donor.calls[-3], x-((.125*x+.25*x)+.5*x))
            for expected, out in ((x, outputs[2]), (x[..., :27], outputs[3][..., :27])):
                np.testing.assert_array_equal(out[:, 3], expected-((out[:, 0]+out[:, 1])+out[:, 2]))
            if attempt:
                for a, b in zip(first, outputs, strict=True):
                    np.testing.assert_array_equal(a, b)
            else:
                first = outputs
        with pytest.raises(ValueError):
            host.step(x, 129)


def test_transfer_requires_both_matched_lower_bounds_and_all_six_guards():
    fields = ("drums", "bass", "vocals", "other", "four_stems", "drums_solo", "drums_absent",
              "bass_solo", "bass_absent", "vocals_solo", "vocals_absent")
    tab = {k: dict(mean=(0. if k in ("drums", "bass") else .06), ci95=[.01, .09]) for k in fields}
    matched = {k: dict(mean=0., ci95=[-.004, .006]) for k in fields}
    panels = dict(transfer=dict(parallel_vs_teacher=tab, parallel_vs_serial=matched),
                  development=dict(parallel_vs_serial=matched))
    assert all(criteria(panels).values())
    matched["vocals"]["ci95"][0] = -.016
    assert not criteria(panels)["matched_vocal"]
    tab["bass_absent"]["mean"] = None
    assert not criteria(panels)["interventions"]
