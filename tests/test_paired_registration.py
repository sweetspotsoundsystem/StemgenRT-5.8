"""Exercise the two matched rosters with generated identities and synthetic cache receipts."""
from pathlib import Path
import json
import runpy
import pytest

from stemgenrt import paired_registration as register, aligned_balance as aligned
from stemgenrt.peer_readout_training import sha


def example():
    data = runpy.run_path(str(Path(__file__).with_name("test_artist_breadth.py")))
    baseline, earlier, additions = data["example"]()
    # Rotate the donors within each synthetic shard. The four shards now
    # retain 151, 150, 157 and 155 full examples under the wider schedule.
    for i, row in enumerate(baseline["schedule"]):
        if row["donor"] is not None:
            shard, offset = divmod(i, 280)
            rotation = (16, 16, 14, 17)[shard]
            row["donor"] = shard * 280 + (offset - 2 + 4 * rotation) % 280
    return baseline, earlier, additions


@pytest.mark.parametrize("size", [32, 128])
def test_private_plan_inputs_and_correction_scope(size):
    baseline, earlier, additions = example()
    extra = additions[:size - 32]
    original = [row for row in baseline["fit_songs"] if register.schedule.commercial(row)]
    proof = dict.fromkeys([s["id"] for s in original + extra], {})
    evidence = dict(additional=extra, proofs=proof)
    correction = {"source": original[0]["source_sha256"]}
    table, data, key = register.treatment(baseline, earlier, evidence, correction)
    assert key == original[0]["id"] and table["additions"] == extra
    assert len(data["fit_songs"]) == size + 143
    with pytest.raises(ValueError, match="single retained"):
        register.treatment(baseline, earlier, evidence, {"source": "missing"})
    proof.pop(key)
    with pytest.raises(ValueError, match="commercial proof"):
        register.treatment(baseline, earlier, evidence, correction)


def test_retain_only_the_matching_control_entries(tmp_path):
    baseline, earlier, _ = example()
    template = aligned.table_from_reference(baseline, earlier, [])
    p = dict(stage="attention", template=template, schedule=baseline["schedule"],
             affected_id=baseline["schedule"][0]["id"],
             repair=dict(result=dict(uncertain=[0, 4096], shift=2048)))
    for page in range(4):
        rows = [dict(index=i, sha256=str(i)) for i in range(280 * page, 280 * (page+1))]
        (tmp_path / f"features-{page}.json").write_text(json.dumps(dict(clips=rows)))
    retained = register.retained_features(p, tmp_path)
    assert "0" not in retained[0] and "4" in retained[0]
    assert sum(map(len, retained)) < 1120
    file = tmp_path / "features-0.json"
    file.write_text(json.dumps(dict(clips=[])))
    with pytest.raises(ValueError):
        register.retained_features(p, tmp_path)


def test_missing_sources_wrong_location_and_stop(tmp_path):
    target = tmp_path / "attention" / "experiment-plan.json"
    flag = tmp_path / "stop"
    kw = dict(references={}, prior_attention={}, source_bindings={"file": "pin"},
              protocol={"stage": "test"}, stop_files=[str(flag)])
    with pytest.raises(ValueError, match="location"):
        register.stage(tmp_path / "bad", **kw)
    with pytest.raises(ValueError, match="safeguards"):
        register.stage(target, **(kw | dict(source_bindings={})))
    with pytest.raises(ValueError, match="study references"):
        register.stage(target, **kw)
    flag.touch()
    with pytest.raises(SystemExit):
        register.stage(target, **kw)
    assert not target.exists()


def test_changed_or_unregistered_control(tmp_path):
    path = tmp_path / "evidence.json"
    path.write_text("{}")
    entry = dict(path=str(path), sha256=sha(path))
    assert register._load(entry) == {}
    path.write_text('{"different": true}')
    with pytest.raises(ValueError, match="changed input"):
        register._load(entry)
