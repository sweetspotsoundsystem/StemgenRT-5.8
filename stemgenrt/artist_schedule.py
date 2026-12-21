"""Increase commercial artist coverage at fixed exposure, visit order and views.

A Latin square assigns each original artist's four rows per shard to four
different artists. One of the four is always the original training artist.
Studio addresses, transitions, batch order and the entire repeat mask stay fixed.
"""
from collections import Counter, defaultdict
import hashlib

from . import artist_catalogue as catalogue, live_visits as visits, studio_schedule as studio

ROOT = "commercial_training"
KINDS = ("solo", "absent", "cut", "fade")
ADDITIONS = 96


def rank(key):
    return hashlib.sha256(("artist-breadth-split-v1 " + key).encode()).digest()


def commercial(song):
    return song["root"] == ROOT


def check_identities(originals, additions, reserved):
    songs = originals + additions
    pool = [s for s in songs if commercial(s)]
    if (len(originals) != 175 or len(additions) != ADDITIONS or len(pool) != 128
            or not all(map(commercial, additions))
            or len({s["id"] for s in songs}) != len(songs)
            or len({s["artist"] for s in songs}) != 166
            or any(not s["artist"] or s["artist"] in reserved for s in songs)):
        raise ValueError("Changed coverage or a reserved artist")
    if any(len({s[k] for s in pool}) != len(pool)
           for k in ("artist", "path", "source_sha256", "mixture_fingerprint")):
        raise ValueError("Repeated commercial artist or recording")
    if not all(studio.valid_song(s) for s in songs if not commercial(s)):
        raise ValueError("Unexpected studio source")


def table_from_reference(reference, earlier, additions):
    """Discard evaluation material and keep only active training songs and legal intervals."""
    table = studio.table_from_reference(reference, earlier)
    original = [s for s in reference["fit_songs"] if commercial(s)]
    if len(original) != 32:
        raise ValueError("Expected 32 original commercial artists")
    artists = set(reference["forbidden_artists"])
    artists.update(r["artist"] for group in reference["held"].values() for r in group)
    originals = table["fit_songs"] + [{k:v for k,v in s.items() if k != "offsets"} for s in original]
    check_identities(originals, additions, artists)
    blocked = table["blocked"]
    for s in original:
        key = s["id"]
        blocked[key] = list(reference["excluded"][key])
        for r in earlier["schedule"]:
            if r["id"] == key:
                blocked[key].append([r["offset"], r["offset"] + visits.LENGTH])
    groups = sorted((s["id"] for s in original), key=rank)
    for i, row in enumerate(table["template"]):
        prior = reference["schedule"][i]
        if "id" in row:
            continue
        group = groups.index(prior["id"])
        slot = draw(i, row["view"], group)
        row["group"] = group
        if slot == 0:
            row.update(id=prior["id"], offsets=[v[i] for v in reference["visits"]["offsets"]])
    return dict(originals=originals, additions=additions, blocked=blocked,
                template=table["template"], order=table["order"])


def draw(i, view, group):
    """Every artist gets a different role in each shard and all four roles in total."""
    kind = KINDS.index(view.split("_")[-1])
    return (i // visits.PER_SHARD + kind + group) % 4


def build(table):
    original, additions = table["originals"], table["additions"]
    check_identities(original, additions, set())
    songs = {s["id"]:s for s in original + additions}
    groups = sorted((s["id"] for s in original if commercial(s)), key=rank)
    fresh = sorted((s["id"] for s in additions), key=rank)
    if len(groups) != 32 or set(table["blocked"]) != set(groups) | {k for k,s in songs.items() if not commercial(s)}:
        raise ValueError("Invalid original recording table")
    blocked = {k:list(v) for k,v in table["blocked"].items()}
    slots = {}
    for uid in fresh:
        blocked[uid] = []
        slots[uid] = iter(catalogue.locations(uid, songs[uid]["frames"]))
    rows, order = [], table["order"]
    offsets = [[] for _ in range(visits.VISITS)]
    kinds, shards = defaultdict(Counter), defaultdict(Counter)
    counts = Counter()
    for i,r in enumerate(table["template"]):
        mask = r["repeat"]
        if "group" in r:
            group = r["group"]
            if type(group) is not int or not 0 <= group < len(groups):
                raise ValueError("Invalid commercial group")
            index = draw(i, r["view"], group)
            uid = groups[group] if not index else fresh[group*3 + index-1]
            if (index == 0) != ("id" in r) or (index == 0 and r["id"] != uid):
                raise ValueError("Changed retained recording")
            kinds[uid][r["view"].split("_")[-1]] += 1
            shards[uid][i // visits.PER_SHARD] += 1
        else:
            uid = r["id"]
            if commercial(songs[uid]):
                raise ValueError("Changed a studio slot")
        song = songs[uid]
        if "id" in r:
            values = r["offsets"]
        else:
            by_visit = {j:next(slots[uid]) for j in sorted(set(mask))}
            values = [by_visit[j] for j in mask]
        if (len(values) != visits.VISITS or [values.index(t) for t in values] != mask
                or any(type(t) is not int for t in mask)):
            raise ValueError("Changed repeat pattern")
        studio.reserve(blocked, song, values)
        for row,value in zip(offsets, values, strict=True):
            row.append(value)
        rows.append(dict(id=uid, artist=song["artist"], view=r["view"], donor=r["donor"], offset=values[0]))
        counts[song["artist"]] += 1
    if (len(kinds) != 128 or any(c != Counter(KINDS) for c in kinds.values())
            or any(c != Counter(range(4)) for c in shards.values())
            or Counter(counts.values()) != {4:128, 16:38} or len(rows) != visits.ANCHORS
            or len({r["id"] for r in rows}) != len(songs) or sum("id" in r for r in table["template"]) != 736):
        raise ValueError("Incorrect role, artist or shard coverage")
    if (len(order) != visits.PAGES*visits.BATCHES
            or Counter(r["donor"] for r in rows if r["donor"] is not None)
            != Counter(i for i,r in enumerate(rows) if r["donor"] is None)):
        raise ValueError("Incorrect transition coverage")
    conflicts = studio.conflicts(order, rows)
    if any(rows[i]["artist"] == rows[j]["artist"] for i, others in enumerate(conflicts) for j in others):
        raise ValueError("Repeated artist within an update")
    n = len({(r["id"],v[i]) for i,r in enumerate(rows) for v in offsets})
    if n != visits.EXPECTED:
        raise ValueError("Changed number of distinct passages")
    ledger = dict(method="artist-breadth-latin-v1", offsets=offsets, distinct=n, warmup=88064,
                  samples=65536, grid=4096, pages=visits.PAGES, updates_per_page=visits.BATCHES,
                  fallback="original_offset", fallback_count=len(rows)*visits.VISITS-n)
    data = dict(fit_songs=list(songs.values()), schedule=rows, order=order, visits=ledger)
    for page in range(visits.PAGES):
        visits.plan_for_page(data, page)
    return data
