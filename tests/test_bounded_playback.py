"""Full and partial windows, unchanged control bytes and sparse playback integrity."""
import numpy as np
import pytest
import torch

from stemgenrt import bounded_playback as replay


def input_bank(n, main=3, level=1.e-7):
    gen = torch.Generator().manual_seed(879 + main + n)
    x = torch.randn((2, n), generator=gen) * .075
    b = torch.randn((3, 2, n), generator=gen) * level
    y = b + torch.randn((3, 2, n), generator=gen) * (.15 * level)
    if main < 3:
        b[main] += x
        y[main] += x

    def close(values):
        d, low, vocals = values
        return torch.stack((d, low, vocals, x - ((d + low) + vocals)))

    b, y = close(b), close(y)
    reference = replay.step.prior.original.protect(x, b, y)[0]
    return x.numpy(), dict(released=b.numpy(), raw=y.numpy(), inward=reference.numpy())


@pytest.mark.parametrize("n", (1, 15, 128, 1023, 1024, 1025, 4096, 12001, 32767, 32768, 32769))
@pytest.mark.parametrize("main", range(4))
def test_actual_application_and_data_round_trip(n, main):
    x, signals = input_bank(n, main, .00003 if main != 3 else 1.e-7)
    bank, record = replay.compact(x, signals, "cpu")
    assert record["transport"] == replay.descriptor(bank)
    assert record["transport"]["frames"] == n and record["blocks"] == (n+1023)//1024
    assert record["respected_prior"] and tuple(bank) == replay.PAYLOAD
    old, flags, summary = replay.prior.recover(x, signals, "cpu")
    assert record["first_recoveries"] == summary["recovered"]
    assert bank["indices"].tolist() == np.flatnonzero(flags[:, 1]).tolist()
    assert record["transport"]["rejected"] == summary["fallbacks"]
    expected = {"inward": signals["inward"], "repaired": old}
    values = [torch.from_numpy(t) for t in (x, signals["released"], signals["raw"])]
    for key in replay.step.MODES:
        expected[key] = replay.step.protect(*values, mode=key)[0].numpy()
        audit = record["methods"][key]
        assert audit["exact_checks"] == 8*audit["recovered"] and audit["changed"] <= audit["recovered"]
        assert audit["peak_move"] <= 2.**-20
    before = bank["inward"].tobytes()
    for key in replay.ARMS:
        out = replay.expand(bank, key)
        assert expected[key].tobytes() == out.tobytes()
        receipt = replay.certify(x, signals["released"], out)
        assert receipt["inequalities"] == 8*record["blocks"] and receipt["exact_residual"]
    assert bank["inward"].tobytes() == before
    if main == 3 and n == 4096:
        assert record["methods"]["normal"]["changed"] > 0 and record["first_recoveries"] == 3


def fake(n=2051):
    result = {name: np.zeros(shape, dtype=dtype) for name, (dtype, shape) in replay.layouts(n, 2).items()}
    result["indices"][:] = [0, 2]
    result["decisions"][1, 0] = 1
    return result


@pytest.mark.parametrize("name", replay.PAYLOAD)
@pytest.mark.parametrize("fault", ("remove", "type", "size"))
def test_bad_recovery_payload(name, fault):
    bank = fake()
    assert replay.descriptor(bank)["rejected"] == 2
    if fault == "remove":
        del bank[name]
    elif fault == "type":
        bank[name] = bank[name].astype(np.float64)
    else:
        bank[name] = bank[name][:-1]
    with pytest.raises(ValueError):
        replay.descriptor(bank)


@pytest.mark.parametrize("bad", ((0, 0), (1, 0), (-1, 0), (0, 3), (1, 18)))
def test_positions(bad):
    bank = fake()
    bank["indices"][:] = bad
    with pytest.raises(ValueError):
        replay.descriptor(bank)


@pytest.mark.parametrize("row,values", ((0, (2, 0, 0)), (0, (0, 9, 0)), (0, (0, 0, 10)),
                                         (1, (1, 0, 1)), (1, (1, 8, 8))))
def test_decisions(row, values):
    bank = fake()
    bank["decisions"][row] = values
    with pytest.raises(ValueError):
        replay.descriptor(bank)


@pytest.mark.parametrize("key", ("repaired", "normal", "repeat"))
@pytest.mark.parametrize("row,time", ((0, 0), (1, 3), (1, 1023)))
def test_unauthorized_byte_change(key, row, time):
    bank = fake()
    bank[key][row, 1, 1, time] = .1
    with pytest.raises(ArithmeticError):
        replay.descriptor(bank)


@pytest.mark.parametrize("frames,count", ((True, 1), (0, 0), (10, 2), (10, 1.), (10, -1), (1024, 2)))
def test_shapes(frames, count):
    with pytest.raises(ValueError):
        replay.layouts(frames, count)


@pytest.mark.parametrize("name", ("released", "inward", "raw"))
def test_missing_reference(name):
    x, signals = input_bank(1024)
    del signals[name]
    with pytest.raises(ValueError):
        replay.compact(x, signals, "cpu")


def test_reject_changed_reference_even_with_exact_residual():
    x, signals = input_bank(1100, 1, .1)
    bad = signals["inward"]
    bad[1, 1, 101] += .125
    bad[3] = x-((bad[0]+bad[1])+bad[2])
    with pytest.raises(ArithmeticError):
        replay.compact(x, signals, "cpu")


@pytest.mark.parametrize("stem", range(4))
@pytest.mark.parametrize("direction", (-1., 1.))
def test_subnormal_exact_change(stem, direction):
    x = torch.zeros((2, 1024))
    b = torch.zeros((4, 2, 1024))
    y = b.clone()
    y[stem, 1, 0] = torch.nextafter(torch.tensor(0.), torch.tensor(direction))
    assert replay.exact_energy(x, y, b) == 8
    with pytest.raises(ArithmeticError):
        replay.exact_energy(x, b, y)


def test_empty_rejections():
    x, signals = input_bank(33, 2, .05)
    signals["raw"] = signals["inward"] = signals["released"]
    bank, proof = replay.compact(x, signals, "cpu")
    assert proof["transport"]["bytes"] == 4*2*33*4 and len(bank["indices"]) == 0
    assert all(replay.expand(bank, k).tobytes() == signals["inward"].tobytes() for k in replay.ARMS)
    with pytest.raises(ValueError):
        replay.expand(bank, "missing")
