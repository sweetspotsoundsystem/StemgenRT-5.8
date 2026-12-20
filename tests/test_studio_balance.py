"""Portable tests with invented identifiers and no music or optimizer steps."""
from collections import Counter
from pathlib import Path

import pytest

from stemgenrt import studio_balance as study
from stemgenrt import studio_schedule as schedule


def song(i):
    root = schedule.ROOTS[i % 2]
    name = f"item-{i}"
    return dict(id=root + ":" + name, root=root, name=name, artist=f"artist-{i % 38}", frames=12000000)


def synthetic():
    songs = [song(i) for i in range(143)]
    rows, order = [], []
    offsets = [[], [], [], []]
    for shard in range(4):
        first = 280 * shard
        pairs = [[first + j, first + j + 1] for j in range(0, 280, 2)]
        order.extend(pairs * 4)
    for i in range(1120):
        artist = i % 38
        pool = songs[artist::38]
        s = pool[(i // 38) % len(pool)] if i < 608 else dict(id="excluded", artist="held-out")
        view = "cut" if i % 2 else "absent"
        donor = 280 * (i // 280) + (i+1) % 280 if i % 2 else None
        start = 65536 + 4 * (i // 38) * 163840
        for visit, values in enumerate(offsets):
            values.append(start if i < 520 and visit == 3 else start + visit * 163840)
        rows.append(dict(id=s["id"], artist=s["artist"], donor=donor, view=view, offset=start))
    ref = dict(fit_songs=songs+[{"id":"excluded", "path":"forbidden"}], schedule=rows,
               visits=dict(offsets=offsets), order=order, excluded={s["id"]:[] for s in songs},
               forbidden_artists=[], held={"never":[dict(artist="held-out")]})
    return ref, dict(fit_songs=ref["fit_songs"], schedule=[])


def test_replace_is_deterministic_and_preserves_interventions():
    ref, old = synthetic()
    t = schedule.table_from_reference(ref, old)
    assert "forbidden" not in repr(t) and "excluded" not in repr(t)
    q = schedule.replace(t)
    assert q == schedule.replace(t)
    assert q["order"] == ref["order"]
    assert len(q["fit_songs"]) == 143 and q["visits"]["distinct"] == 3960
    assert all(schedule.valid_song(row) for row in q["fit_songs"])
    assert set(Counter(r["artist"] for r in q["schedule"]).values()) <= {29, 30}
    for i, row in enumerate(q["schedule"]):
        before = ref["schedule"][i]
        assert (row["view"], row["donor"]) == (before["view"], before["donor"])
        if i < 608:
            assert row == before
        else:
            assert row["id"] != before["id"]
        visits = [v[i] for v in q["visits"]["offsets"]]
        assert [visits.index(v) for v in visits] == t["template"][i]["repeat"]
    for i, j in q["order"]:
        donor = q["schedule"][j]["donor"]
        assert len({q["schedule"][index]["artist"] for index in (i, j, donor)}) == 3


def test_changed_donor_invalidates_the_reference():
    template = {"template":[{"id":"kept","donor":None}, {"id":"kept","donor":2}, {"donor":None}]}
    assert schedule.unchanged(template, 0)
    assert not schedule.unchanged(template, 1)
    assert not schedule.unchanged(template, 2)


def test_reject_held_out_artist_and_reserved_time():
    ref, before = synthetic()
    ref["forbidden_artists"].append("artist-0")
    with pytest.raises(ValueError, match="reserved artist"):
        schedule.table_from_reference(ref, before)
    item = song(3)
    intervals = {item["id"]:[[65536, 65537]]}
    with pytest.raises(ValueError, match="overlaps"):
        schedule.reserve(intervals, item, [65536])


@pytest.mark.parametrize("patch", [
    {"path":"not-a-studio-file"}, {"root":"third"}, {"id":"unregistered"},
    {"offsets":[65537]}, {"offsets":[0]}, {"offsets":[2**26]},
])
def test_reject_unapproved_audio_before_read(patch):
    x = song(0)
    with pytest.raises(ValueError):
        study.safe_audio(dict(fit_songs=[x]), {}, x | {"offsets":[65536]} | patch, schedule.L)


def test_final_only_forbids_panels_and_intermediate_selection(tmp_path):
    p = dict(study=study.STUDY, stage="balance", training=dict(preview_steps=[], select_on_preview=False))
    def verify():
        return study.FinalOnly.verify(p, "unused", tmp_path, 2240, methods=study.balance.PREVIEW)
    assert verify() == []
    p["held"] = {"panel":[1]}
    with pytest.raises(ValueError):
        verify()
    del p["held"]
    (tmp_path/"trajectory-140.json").touch()
    with pytest.raises(ValueError):
        verify()


def test_rejected_fit_cannot_fall_back_to_cpu(tmp_path, monkeypatch):
    monkeypatch.setattr(study.rhythm_frozen.torch.cuda, "is_available", lambda: False)
    f = tmp_path/"experiment-plan.json"
    f.write_text("{}")
    with pytest.raises(RuntimeError, match="GPU"):
        study.fit(f, "unregistered")
    assert not (tmp_path/"records").exists()
