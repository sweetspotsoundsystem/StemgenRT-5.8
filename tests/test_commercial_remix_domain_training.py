from collections import Counter

import pytest

from stemgenrt import commercial_remix_domain_training as study


def songs():
    return [dict(id=str(i), artist=f"artist {i}", title=f"song {i}", root="commercial_training", frames=7_000_000+i*128) for i in range(32)]


def studio_schedule():
    return [dict(root=("a","b")[i%2], guard=("vocal_solo","vocal_absent")[(i//2+i%2)%2], other_id=i) for i in range(1024)]


def test_domain_replacement_preserves_control_and_balances_inputs_and_guards():
    studio=studio_schedule()
    rows=study.schedule(songs(),studio,12,34)
    assert rows==study.schedule(songs(),studio,12,34)
    assert [{k:w for k,w in v.items() if k!="commercial"} for v in rows]==studio
    supported=[r for r in rows if r["commercial"] is not None]
    assert not rows[0]["commercial"] and len(supported)==512
    assert set(Counter((r["root"],r["guard"]) for r in supported).values())=={128}
    key=lambda v:(v["id"],v["offset"])
    physical=[r["commercial"] for r in supported]
    a=Counter(key(v) for v in physical)
    assert len(a)==256 and set(a.values())=={2} and a==Counter(key(v["partner"]) for v in physical)
    assert len({(key(v),key(v["partner"])) for v in physical})==512
    assert all(v["artist"]!=v["partner"]["artist"] and v["offset"]%128==0 for v in physical)
    for item in songs():
        at=sorted(offset for (uid,offset) in a if uid==item["id"])
        assert len(at)==8 and all(y-x>=study.CLIP for x,y in zip(at,at[1:])) and at[-1]+study.CLIP<=item["frames"]


def test_held_artists_cannot_enter_commercial_training_schedule():
    records=songs()
    records[0]["root"]="lower_vocal_level"
    with pytest.raises(ValueError,match="held artist"):
        study.schedule(records,studio_schedule(),11,22)

def test_first_64_distinct_ranked_artists_are_reserved_before_assigning_training():
    records=[dict(id=str(i),artist=str(i),source_sha256=str(i),mixture_fingerprint=str(i),reference_vocal_fraction=i/100) for i in range(96)]
    trained,held=study.split_artists(records)
    assert [v["id"] for v in trained]==[str(i) for i in range(64,96)]
    assert [v["id"] for v in held]==[str(i) for i in range(64)]
    assert Counter(v["root"] for v in held)=={"lower_vocal_level":32,"higher_vocal_level":32}
    records[-1]["mixture_fingerprint"]=records[0]["mixture_fingerprint"]
    with pytest.raises(ValueError,match="distinct"):
        study.split_artists(records)
