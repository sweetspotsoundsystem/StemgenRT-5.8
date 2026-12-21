"""Keep reference timing fixed when comparing the two commercial rosters."""
from collections import Counter
from pathlib import Path

from . import artist_balance as breadth, artist_timing as timing
from . import artist_schedule as schedule, studio_balance as studio
from .peer_readout_training import read, sha
from .studio_balance import require

STUDY = "balanced-paired-timing-v1"
STAGES, TABLE_KEYS = studio.STAGES, studio.TABLE_KEYS
visits = schedule.visits


def table_from_reference(reference, earlier, additions):
    if additions:
        return schedule.table_from_reference(reference, earlier, additions)
    # The control uses its exact original schedule, including fallback offsets.
    keys = {r["id"] for r in reference["schedule"]}
    forbidden = set(reference["forbidden_artists"])
    forbidden.update(s["artist"] for group in reference["held"].values() for s in group)
    people = [s for s in reference["fit_songs"] if s["id"] in keys]
    roster = [{k:v for k,v in s.items() if k != "offsets"} for s in people]
    require(len(roster) == len(keys) == 175 and len({s["artist"] for s in roster}) == 70
            and {s["artist"] for s in roster}.isdisjoint(forbidden)
            and sum(schedule.commercial(r) for r in roster) == 32, "Invalid control roster")
    # Rebuild the original legal interval checks, including the preceding study.
    require(earlier["fit_songs"] == reference["fit_songs"], "Inconsistent original inventory")
    blocked = {k:list(reference["excluded"][k]) for k in keys}
    for row in earlier["schedule"]:
        if row["id"] in keys:
            blocked[row["id"]].append((row["offset"],row["offset"] + visits.LENGTH))
    songs = {s["id"]:s for s in roster}
    for i,r in enumerate(reference["schedule"]):
        item = songs[r["id"]]
        require(item["artist"] == r["artist"], "Control artist changed")
        schedule.studio.reserve(blocked, item, [v[i] for v in reference["visits"]["offsets"]])
    control = {k:reference[k] for k in ("schedule","order","visits")}
    return dict(control=control | dict(fit_songs=roster), template=reference["schedule"], additions=[])


def corpus(table):
    if table["additions"]:
        return breadth.corpus(table)
    material = table["control"]
    rows = material["schedule"]
    require(table["template"] == rows and len(material["order"]) == 2240
            and len(rows) == visits.ANCHORS and len(material["fit_songs"]) == 175
            and Counter(Counter(r["artist"] for r in rows).values()) == {16:70},
            "Unexpected control exposure")
    for page in range(visits.PAGES):
        visits.plan_for_page(material, page)
    require(len({(r["id"],v[i]) for i,r in enumerate(rows) for v in material["visits"]["offsets"]})
            == visits.EXPECTED, "Changed control passage coverage")
    return material


def config(stage, material):
    result = studio.config(stage,material)
    commercial = sum(schedule.commercial(s) for s in material["fit_songs"])
    require(commercial in (32,128), "Unknown roster size")
    result["study"] = STUDY
    result["training"].update(songs=143+commercial, artists=38+commercial, commercial_songs=commercial,
                              studio_songs=143, commercial_reader="audited-stem-time-v1")
    return result


def retained_indices(p, page):
    """An altered reference also invalidates every transition for which it is a donor."""
    if p["stage"] == "attention":
        require(type(page) is int and 0 <= page < 4, "Invalid attention shard")
        rows,shard = p["schedule"], page
    else:
        q,shard = visits.plan_for_page(p,page)
        rows = q["schedule"]
    first = visits.PER_SHARD * shard
    def unchanged(i):
        r = rows[i]
        return ("id" in p["template"]["template"][i]
                and (r["id"] != p["affected_id"] or timing.shift(p["repair"],r["offset"]) == 0))
    return {i for i in range(first,first+visits.PER_SHARD) if unchanged(i)
            and (rows[i]["donor"] is None or unchanged(rows[i]["donor"]))}


def compare_page(p, page, rows):
    keep = retained_indices(p,page)
    shard = page if p["stage"] == "attention" else page // visits.VISITS
    first = visits.PER_SHARD * shard
    require([r["index"] for r in rows] == list(range(first,first+visits.PER_SHARD)), "Changed page order")
    actual = {str(r["index"]):r["sha256"] for r in rows if r["index"] in keep}
    require(actual == p["retained"][page], "Control fingerprint mismatch")
    return len(actual)


def validate_media(p):
    paths = p["references"]
    require(set(paths) == set(AlignedTrial.extra_bindings), "Unexpected media binding")
    for entry in paths.values():
        f = Path(entry["path"])
        require(f == f.resolve(strict=True) and sha(f) == entry["sha256"], "Changed media binding")
    ref,earlier,files,repair = (read(paths[k]["path"]) for k in AlignedTrial.extra_bindings)
    require(ref["schedule_source"] == paths["earlier"] and p["repair"] == repair
            and all(ref[k] == p[k] for k in ("manifest","models","seed")), "Changed control or timing evidence")
    table = table_from_reference(ref,earlier,files["additional"])
    require(table == p["template"] and files["proofs"] == p["audio"], "Changed schedule or sample evidence")
    raw = corpus(table)
    addresses = breadth.offsets(raw)
    require(set(addresses) == set(p["audio"]) and sum(map(len,addresses.values())) == 1878,
            "Unexpected commercial coverage")
    studio.validate_media(p | {"fit_songs":[s for s in p["fit_songs"] if not schedule.commercial(s)]})
    hits = []
    for row in p["fit_songs"]:
        if not schedule.commercial(row):
            continue
        key = row["id"]
        info = p["audio"][key]
        times = sorted(addresses[key])
        breadth.recording(row | dict(offsets=times),visits.LENGTH,info)
        require(set(info["cuts"]) == set(map(str,times)), "Missing or surplus proof")
        if row["source_sha256"] == repair["source"]:
            timing.header(row, repair)
            for at in times:
                measured = repair["proofs"][str(at)]
                require(measured["original"] == info["cuts"][str(at)]
                        and bool(timing.shift(repair,at)) == (measured["original"] != measured["aligned"]),
                        "Invalid raw or corrected sample proof")
            hits.append(key)
    require(hits == [p["affected_id"]], "Time correction must apply to exactly one bound recording")
    for page,kept in enumerate(p["retained"]):
        require(set(kept) == set(map(str,retained_indices(p,page))), "Changed input comparison mask")
    if p["cache_dir"] is not None:
        folder = Path(p["cache_dir"])
        require(folder.resolve() == folder and folder.name == "commercial-cuts", "Unexpected cache path")


def training_audio(p,tracks,item,length):
    if item["id"] != p["affected_id"]:
        return breadth.training_audio(p,tracks,item,length)
    original = {k:v for k,v in item.items() if k != "offsets"}
    require(original in p["fit_songs"] and schedule.commercial(original), "Unapproved timing source")
    breadth.recording(item,length,p["audio"][item["id"]])
    return timing.corrected_recording(p,tracks,item,length,p["repair"])


class FinalOnly(studio.FinalOnly):
    study = STUDY


class AlignedTrial(studio.StudioTrial):
    monitor = FinalOnly
    extra_bindings = ("original", "earlier", "enrollment", "repair")
    common = studio.COMMON + ("references","audio","cache_dir","affected_id","repair")
    corpus = staticmethod(corpus)
    config = staticmethod(config)
    validate_media = staticmethod(validate_media)
    reader = staticmethod(training_audio)
    compare_page = staticmethod(compare_page)

    @classmethod
    def expected_count(cls,p):
        return sum(len(retained_indices(p,i)) for i in range(len(p["retained"])))


check_seed = AlignedTrial.check_seed
validate = AlignedTrial.validate
endpoint = AlignedTrial.endpoint
fit = AlignedTrial.fit_stage
assembled = AlignedTrial.assembled

if __name__ == "__main__":
    AlignedTrial.cli(__doc__)
