"""Short reads and writes, no skipped references and no silent corruption."""
from copy import deepcopy
from io import BytesIO
import hashlib
import math

import numpy as np
import pytest

from stemgenrt import bounded_sources as source


class SplitIO(BytesIO):
    def write(self, data):
        return super().write(data[:997])

    def readinto(self, target):
        return super().readinto(target[:773])


def fake(n, m):
    data = {key:np.zeros(shape, dtype=kind) for key, (kind, shape) in source.playback.layouts(n, m).items()}
    data["indices"][:] = np.arange(m)
    return data


@pytest.mark.parametrize("n", (1, 512, 1024, 1025, 31744, 32768, 32769))
@pytest.mark.parametrize("count", (0, 1))
@pytest.mark.parametrize("pipe", (BytesIO, SplitIO))
def test_all_bytes_consumed(n, count, pipe):
    bank = fake(n, count)
    expected = source.playback.descriptor(bank)
    stream = pipe()
    source.transfer(stream, bank, expected)
    assert stream.tell() == expected["bytes"] == 32*n + count*(11+3*4*2*1024*4)
    stream.write(b"next")
    stream.seek(0)
    fresh = source.receive(stream, expected)
    assert stream.read() == b"next"
    assert all(q.tobytes() == fresh[k].tobytes() for k, q in bank.items())
    assert all(hashlib.sha256(t.tobytes()).hexdigest() == expected["hashes"][k] for k, t in fresh.items())


@pytest.mark.parametrize("boundary", (0, 1, 4, 511, 32767, 32768, 32769, 32777, 32779, -3, -1))
def test_truncated(boundary):
    data = fake(1024, 1)
    desc = source.playback.descriptor(data)
    pipe = BytesIO()
    source.transfer(pipe, data, desc)
    with pytest.raises(EOFError):
        source.receive(BytesIO(pipe.getvalue()[:boundary]), desc)


@pytest.mark.parametrize("field", source.playback.PAYLOAD)
def test_wrong_integrity(field):
    data = fake(1536, 2)
    receipt = source.playback.descriptor(data)
    expected = deepcopy(receipt)
    expected["hashes"][field] = "0"*64
    pipe = BytesIO()
    with pytest.raises(ArithmeticError):
        source.transfer(pipe, data, expected)
    assert pipe.tell() == 0
    source.transfer(pipe, data, receipt)
    pipe.seek(0)
    with pytest.raises(ArithmeticError):
        source.receive(pipe, expected)


def test_changed_signal_after_transfer():
    data = fake(1024, 1)
    expected = source.playback.descriptor(data)
    stream = BytesIO()
    source.transfer(stream, data, expected)
    stream.seek(1)
    stream.write(b"1")
    stream.seek(0)
    with pytest.raises(ArithmeticError):
        source.receive(stream, expected)


@pytest.mark.parametrize("index", (-1, True, 1.5, 10, None))
def test_invalid_physical_recording(monkeypatch, index):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(source.torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError):
        source.prepare(None, None, index)


def test_only_hidden_reference_worker(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "visible")
    with pytest.raises(RuntimeError):
        source.prepare(None, None, 0)


def receipt(index):
    n = source.FRAMES[index]
    blocks = math.ceil(n/1024)
    hashes = {k:"0"*64 for k in ("drums","bass","vocals","other")}
    transport = dict(frames=n, rejected=5, bytes=32*n+5*(11+3*4*2*1024*4))
    reference = dict(input_sha256="1"*64, native_sha256=dict(inward=hashes))
    metadata = dict(transport=transport, blocks=blocks, index=index, input_sha256=reference["input_sha256"],
                    first_recoveries=2, respected_prior=True,
                    methods={k:dict(recovered=2, changed=1, exact_checks=16, peak_move=2.**-20)
                             for k in ("repeat","normal")}, outputs={})
    for key, total in zip(source.playback.ARMS, (19, 21, 22, 22), strict=True):
        metadata["outputs"][key] = dict(blocks=blocks, changes=total, hashes=hashes,
                                        inequalities=blocks*8, exact_residual=True)
    old = {key:dict(fallbacks=5, recovered=2, original_changes=19, final_changes=21, hashes=hashes)
           for key in ("native","cuda")} if index < 4 else None
    return metadata, reference, old


@pytest.mark.parametrize("index", range(10))
@pytest.mark.parametrize("side", ("native","cuda"))
def test_matching_control(index, side):
    record, ref, parent = receipt(index)
    source.check_receipt(record, index, side, ref, parent)
    record["outputs"]["repaired"]["inequalities"] -= 8
    with pytest.raises(ArithmeticError):
        source.check_receipt(record, index, side, ref, parent)


@pytest.mark.parametrize("key,value", (("recovered", 4), ("changed", 3), ("changed", -1),
                                       ("exact_checks", 15), ("peak_move", 1.e-5), ("peak_move", math.nan)))
@pytest.mark.parametrize("arm", ("normal", "repeat"))
def test_unauthorized_adjustment(key, value, arm):
    record, ref, parent = receipt(3)
    record["methods"][arm][key] = value
    with pytest.raises(ArithmeticError):
        source.check_receipt(record, 3, "native", ref, parent)


@pytest.mark.parametrize("key", ("original_changes", "final_changes", "recovered", "fallbacks", "hashes"))
@pytest.mark.parametrize("side", ("native", "cuda"))
def test_original_repair(key, side):
    record, ref, parent = receipt(1)
    parent[side][key] = -1
    with pytest.raises(ArithmeticError):
        source.check_receipt(record, 1, side, ref, parent)


def test_schedule():
    assert source.CASES[:4] == source.prior.CASES
    assert source.PREVIOUS == source.RULE["source"]
    assert source.RULE["original_values"] == sum(source.FRAMES)*8
    assert source.RULE["original_outside"] == sum(source.OUTSIDE)
    assert len(set(source.CASES)) == 10 and sum(x > 0 for x in source.OUTSIDE) == 8
