"""Test fixed-budget training with invented recording identities and sample values."""
from collections import Counter, defaultdict
import hashlib

import pytest
import torch

from stemgenrt import artist_balance as study, artist_catalogue as catalogue
from stemgenrt import artist_schedule as schedule, studio_balance as studio


def made_up(i):
    uid = f"recording-{i}"
    return dict(id=uid, path=uid, root=schedule.ROOT, artist=f"commercial-{i}", frames=12_000_000,
                source_sha256=hashlib.sha256(uid.encode()).hexdigest(),
                mixture_fingerprint=hashlib.sha256(str(i).encode()).hexdigest())


def example():
    studio_songs = []
    for j in range(143):
        root = schedule.studio.ROOTS[j%2]
        name = f"recording-{j}"
        studio_songs.append(dict(root=root, id=root+":"+name, name=name, artist=f"studio-{j%38}",
                                 frames=12_000_000))
    original = [made_up(j) for j in range(32)]
    songs = original + studio_songs
    schedule_rows, order = [], []
    offsets = [[] for _ in range(4)]
    for shard in range(4):
        first = shard*280
        pairs = []
        for person in range(70):
            pool = [original[person]] if person < 32 else studio_songs[person-32::38]
            role = ("drums","bass","vocals","other")[shard]
            for pos, view in enumerate((role+"_solo", role+"_absent", "cut", "fade")):
                idx = first+4*person+pos
                after = first+4*((person+1)%70)
                song = pool[(4*shard+pos)%len(pool)]
                donor = None if pos < 2 else after+pos-2
                if pos < 2:
                    pairs.append([idx,after+pos+2])
                at = 65536 + (4*shard+pos)*4*163840
                schedule_rows.append(dict(id=song["id"],artist=song["artist"],donor=donor,view=view,offset=at))
                for v,page in enumerate(offsets):
                    page.append(at if idx < 520 and v==3 else at+v*163840)
        order.extend(pairs*4)
    ref = dict(fit_songs=songs, schedule=schedule_rows, order=order, visits=dict(offsets=offsets),
               forbidden_artists=[], held=dict(validation=[dict(artist="reserved")]),
               excluded={s["id"]:[] for s in songs})
    prior = dict(fit_songs=songs,schedule=[])
    return ref, prior, [made_up(j) for j in range(32,128)]


def test_fixed_budget_and_exact_visit_matches():
    ref,prior,additions = example()
    table = schedule.table_from_reference(ref,prior,additions)
    actual = schedule.build(table)
    assert actual == schedule.build(table)
    assert actual["order"] == ref["order"]
    assert len(actual["fit_songs"]) == 271
    assert actual["visits"]["distinct"] == 3960 and actual["visits"]["fallback_count"] == 520
    visits = actual["visits"]["offsets"]
    roles,shards = defaultdict(Counter),defaultdict(Counter)
    nchanged = 0
    for i,(before,after) in enumerate(zip(ref["schedule"],actual["schedule"],strict=True)):
        if before["id"] != after["id"]:
            assert before["artist"].startswith("commercial-")
            nchanged += 1
        else:
            assert before == after
            assert all(row[i] == ref["visits"]["offsets"][j][i] for j,row in enumerate(visits))
        assert before["view"] == after["view"] and before["donor"] == after["donor"]
        for j,row in enumerate(visits):
            assert (row[i] == after["offset"]) == (j==0 or (i < 520 and j==3))
        if after["artist"].startswith("commercial-"):
            roles[after["artist"]][after["view"].split("_")[-1]] += 1
            shards[after["artist"]][i//280] += 1
    assert nchanged == 384 and len(roles) == len(shards) == 128
    assert all(v == Counter(("solo","absent","cut","fade")) for v in roles.values())
    assert all(v == Counter(range(4)) for v in shards.values())
    for i,j in actual["order"]:
        rows = actual["schedule"]
        assert len({rows[k]["artist"] for k in (i,j,rows[j]["donor"])}) == 3
    assert len(study.offsets(actual)) == 128
    for stage in study.STAGES:
        instrument = study.config(stage,actual)
        baseline = studio.config(stage,actual)
        for key in ("seed","optimizer_updates","repeated_updates","updates_per_arm","live_contract","parent_hashes"):
            assert instrument[key] == baseline[key]
        assert instrument["fit_device"] == "cuda" and instrument["live_contract"]["delay"] == 255
        assert instrument["training"]["songs"] == 271 and instrument["training"]["artists"] == 166


@pytest.mark.parametrize("field", ["source_sha256","mixture_fingerprint","id","path","artist"])
def test_reject_reused_identity(field):
    ref,prior,added = example()
    added[0][field] = ref["fit_songs"][0][field]
    with pytest.raises(ValueError):
        schedule.table_from_reference(ref,prior,added)


def test_reject_reserved_artist_and_changed_input():
    ref,prior,added = example()
    ref["forbidden_artists"].append(added[-1]["artist"])
    with pytest.raises(ValueError,match="reserved"):
        schedule.table_from_reference(ref,prior,added)
    ref["forbidden_artists"].clear()
    t = schedule.table_from_reference(ref,prior,added)
    retained = next(x for x in t["template"] if "group" in x and "id" in x)
    t["blocked"][retained["id"]].append([retained["offsets"][0],retained["offsets"][0]+1])
    with pytest.raises(ValueError,match="overlaps"):
        schedule.build(t)


def test_artist_exclusions_cover_credit_aliases_and_title_variants():
    row = dict(uid="made-up",artist_key="Example Lead",metadata=dict(
        artist="Example Lead ft. Test Player",tag_artist="The Other Alias",title="Example Song",isrc="XZ123"))
    prior = {k:set() for k in ("ids","artists","titles","isrcs")}
    assert catalogue.exclusion(row,prior) is None
    for name in ("testplayer","otheralias","examplelead"):
        assert catalogue.exclusion(row,prior | {"artists":{name}}) == "artist"
    assert catalogue.exclusion(row,prior | {"titles":{"examplesong"}}) == "known track"
    assert catalogue.exclusion(row,prior | {"isrcs":{"XZ123"}}) == "known track"
    catalogue.reserve(prior,row)
    assert catalogue.exclusion(row,prior) == "known track"


def test_cuts_cover_all_five_streams_and_fail_closed(tmp_path):
    clip = {r:torch.full((2,study.LENGTH),i*.125) for i,r in enumerate(study.ROLE_ORDER)}
    key = catalogue.digest(clip)
    raw = b"".join(clip[k].numpy().astype("<f4",copy=False).tobytes() for k in study.ROLE_ORDER)
    data = tmp_path/"samples.f32"
    data.write_bytes(raw)
    decoded = study.load_cut(data,key)
    assert all(torch.equal(decoded[r],clip[r]) for r in clip)
    data.write_bytes(raw[:-1]+bytes([raw[-1]^1]))
    with pytest.raises(ValueError,match="Changed"):
        study.load_cut(data,key)
    data.write_bytes(raw[1:])
    with pytest.raises(ValueError,match="Bad"):
        study.load_cut(data,key)


def test_unregistered_artists_fail_before_decoding():
    track = made_up(5)
    with pytest.raises(ValueError,match="Unapproved"):
        study.training_audio(dict(fit_songs=[]),{},track | dict(offsets=[65536]),study.LENGTH)


def test_final_score_only_and_no_cpu_fit(tmp_path,monkeypatch):
    p = dict(study=study.STUDY,stage="balance",training=dict(preview_steps=[],select_on_preview=False))
    assert study.FinalOnly.verify(p,"unused",tmp_path,2240,methods=studio.balance.PREVIEW) == []
    with pytest.raises(ValueError):
        studio.FinalOnly.verify(p,"unused",tmp_path,2240,methods=studio.balance.PREVIEW)
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    f = tmp_path/"experiment-plan.json"
    f.write_text("{}")
    with pytest.raises(RuntimeError, match="GPU"):
        study.fit(f,"unregistered")
    assert not (tmp_path/"records").exists()


def test_prefetch_matches_direct_read_and_refuses_corrupt_cache(tmp_path,monkeypatch):
    folder = tmp_path/"commercial-cuts"
    folder.mkdir()
    source = tmp_path/"synthetic.audio"
    source.write_bytes(b"artificial")
    song = made_up(123)
    song.update(path=str(source),stream_frames={k:song["frames"] for k in study.ROLE_ORDER})
    sample = {k:torch.full((2,study.LENGTH),i/8.) for i,k in enumerate(study.ROLE_ORDER)}
    digest = catalogue.digest(sample)
    proof = dict(bytes=source.stat().st_size,source=song["source_sha256"],
                 fingerprint=song["mixture_fingerprint"],cuts={"65536":digest})
    p = dict(fit_songs=[song],audio={song["id"]:proof},cache_dir=str(folder))
    item = song | dict(offsets=[65536])
    def decode(p,tracks,row,length):
        assert p["cache_dir"] is None and row == item and length == study.LENGTH
        return [sample]
    monkeypatch.setattr(studio.balance,"training_audio",decode)
    study.prefetch(p)
    monkeypatch.setattr(studio.balance,"training_audio",lambda *args: pytest.fail("Unexpected second decode"))
    study.prefetch(p)
    cut, = study.training_audio(p,{},item,study.LENGTH)
    assert all(torch.equal(cut[k],sample[k]) for k in study.ROLE_ORDER)
    with pytest.raises(ValueError,match="Unregistered"):
        study.training_audio(p,{},song | dict(offsets=[69632]),study.LENGTH)
    (folder/(digest+".f32")).write_bytes(b"short")
    with pytest.raises(ValueError,match="Bad"):
        study.training_audio(p,{},item,study.LENGTH)


def test_offset_intervals_are_content_independent_disjoint_and_in_bounds():
    frames = 120*44100
    cuts = catalogue.locations("synthetic",frames)
    assert len(cuts) == 16
    assert cuts == catalogue.locations("synthetic",frames)
    assert all(v%4096 == 0 and v>=65536 and v+study.LENGTH+32768<=frames for v in cuts)
    assert min(b-a for a,b in zip(sorted(cuts), sorted(cuts)[1:])) >= study.LENGTH


def test_held_metadata_rejected_before_accessing_audio_path():
    r = dict(uid="synthetic",artist_key="Example",metadata=dict(artist="Example",title="Music"))
    known = {k:set() for k in ("ids","artists","titles","isrcs")}
    known["artists"].add("example")
    with pytest.raises(ValueError,match="reserved"):
        catalogue.verify_audio(r,known)


def test_out_of_group_artist_substitution_fails():
    ref,prior,added = example()
    t = schedule.table_from_reference(ref,prior,added)
    changed = next(r for r in t["template"] if "group" in r and "id" not in r)
    changed["group"] = 32
    with pytest.raises(ValueError,match="group"):
        schedule.build(t)


def test_non_unique_artist_in_transition_fails():
    ref,prior,added = example()
    t = schedule.table_from_reference(ref,prior,added)
    # Switch two studio donors, keeping each as a donor once.
    t["template"][130]["donor"],t["template"][134]["donor"] = 136,132
    with pytest.raises(ValueError, match="artist"):
        schedule.build(t)
