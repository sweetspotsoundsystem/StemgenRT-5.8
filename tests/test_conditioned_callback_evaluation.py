import numpy as np
from stemgenrt import conditioned_callback_evaluation as callbacks


def test_block_period_and_round_guard():
    per=np.zeros((512,3),dtype=np.int64);per[:,1:]=6_000_000
    bad=per.copy();bad[-7:,1:]=15_000_000
    data=callbacks.describe([per,per,per,per,bad],4)
    assert data["completion"]["p99_ms"]==6 and data["completion"]["misses"]==7
    assert data["callbacks"]==2560 and not data["pooled_and_rounds_within_deadline"]
    assert callbacks.describe([per]*5,4)["pooled_and_rounds_within_deadline"]
    assert not callbacks.describe([per]*5,2)["pooled_and_rounds_within_deadline"]


def test_every_round_includes_every_mode_and_callback_size():
    expected={(mode,width) for mode in callbacks.MODES for width in callbacks.WIDTHS}
    assert len({tuple(callbacks.order(n)) for n in range(5)})==5
    for n in range(5):assert set(callbacks.order(n))==expected and len(callbacks.order(n))==9
