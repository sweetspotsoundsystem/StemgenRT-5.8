"""Check paired statistics with synthetic energies and independent closed-form examples."""
import math

import numpy as np
import pytest

from stemgenrt import paired_evaluation as paired


def test_artist_resampling_and_loudness_weighting_are_different():
    x = np.ones((48, 4))
    x[24:] *= 10
    y = x.copy()
    y[:24] /= 2
    y[24:] *= 2
    groups = ["low"] * 24 + ["mid"] * 24
    a = paired.artists(x, y, groups)
    assert a["wins"] == 24 and a["ties"] == 0
    assert a["strata"]["low"]["wins"] == 24 and a["strata"]["mid"]["wins"] == 0
    assert a["mean"] == pytest.approx(0, abs=1e-13)
    assert a["interval"] == pytest.approx([0, 0], abs=1e-13)
    pooled = 10 * math.log10(11 / 20.5)
    assert a["pooled"] == pytest.approx(pooled)
    assert a["pooled_interval"] == pytest.approx([pooled, pooled])
    assert a["by_stem_pooled_db"] == pytest.approx([pooled] * 4)
    assert a["omit"] == pytest.approx([-10 * math.log10(2) / 47, 10 * math.log10(2) / 47])


@pytest.mark.parametrize("error", ["count", "shape", "negative", "nan", "zero", "bad_group"])
def test_reject_bad_commercial_pairs(error):
    x = np.ones((48, 4))
    y = x.copy()
    groups = ["mid", "low"] * 24
    if error == "count":
        y = y[1:]
    elif error == "shape":
        x = x.T
    elif error == "bad_group":
        groups[0] = "other"
    else:
        y[3, :] = {"negative": -1, "nan": np.nan, "zero": 0}[error]
    with pytest.raises(ValueError):
        paired.artists(x, y, groups)


def test_continuous_regions_and_last_minute():
    x = np.ones((720, 4))
    y = x.copy()
    y[-60:] *= .5
    phases = ["ordinary"] * 632 + ["fade"] * 40 + ["cut"] * 12 + ["settle"] * 36
    active = np.arange(720) < 182
    d = paired.continuous(x * 2, x, y, phases, active)
    assert d["wins"] == 1 and d["median_minute_db"] == 0
    assert d["phases"]["dense"]["n"] == 182
    assert d["phases"]["ordinary"]["db"] == 0
    assert d["phases"]["fade"]["db"] == pytest.approx(10 * math.log10(40 / 34))
    assert d["phases"]["cut"]["db"] == pytest.approx(10 * math.log10(2))
    assert d["phases"]["all"]["db"] == pytest.approx(10 * math.log10(720 / 690))
    assert d["leave_one_out_db"] == pytest.approx([0, 10 * math.log10(660 / 630)])
    with pytest.raises(ValueError):
        paired.continuous(x, x, y, phases[1:], active)
    with pytest.raises(ValueError):
        paired.continuous(x, x, y, phases, active.astype(float))


def example(i, error):
    control = {s: 10 * math.log10((2 + 1e-7) / (error + 1e-7)) for s in paired.SOURCES}
    hashes = {s: str(i + 1).zfill(64) for s in (*paired.SOURCES, "mixture")}
    scores = dict(global_sdr_db=control, error_energy=dict.fromkeys(paired.SOURCES, error),
                  reference_energy=dict.fromkeys(paired.SOURCES, 2),
                  museval={"SDR": {s: [i - error - 1, None, i - error + 1] for s in paired.SOURCES}})
    return dict(track=str(i), input_sha256=hashes, scores=scores, frames=3 * 44100 + 7)


def test_full_songs_use_matched_inputs_and_ignore_last_partial_window():
    a = [example(i, 2) for i in range(50)]
    b = [example(i, 1) for i in reversed(range(50))]
    result = paired.songs(a, b)
    row = result["museval"]["overall"]
    assert row["change"] == 1 and row["control"] == 22.5 and row["wins"] == 50
    assert row["interval"] == [1., 1.]
    assert result["waveform"]["bass"]["change"] == pytest.approx(10 * math.log10((2+1e-7)/(1+1e-7)))
    assert result["pooled"]["db"] == pytest.approx(10 * math.log10(2))
    assert result["pooled"]["gain_pct"] == 50


@pytest.mark.parametrize("error", ["frames", "same", "renamed", "input", "time", "sdr", "reference"])
def test_full_songs_reject_unpaired_or_inconsistent_audio(error):
    a = [example(i, 2) for i in range(50)]
    b = [example(i, 1) for i in range(50)]
    row = b[0]
    if error == "frames":
        row["scores"]["museval"]["SDR"]["drums"].pop()
    elif error in ("same", "renamed"):
        row["track"] = "1" if error == "same" else "new"
    elif error == "input":
        row["input_sha256"]["mixture"] = "changed"
    elif error == "time":
        row["frames"] -= 1
    elif error == "sdr":
        row["scores"]["global_sdr_db"]["vocals"] = 0
    else:
        row["scores"]["reference_energy"]["other"] = 1
        row["scores"]["global_sdr_db"]["other"] = 0
    with pytest.raises(ValueError):
        paired.songs(a, b)
