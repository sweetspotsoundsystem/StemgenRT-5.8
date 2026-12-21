"""Build a matched studio-only schedule from the design of a completed Balanced run.

The template exposes only the allowed studios, the old view order and integer
repeat positions. The replacement sampler cannot open excluded audio or models.
"""
from collections import Counter, defaultdict
import hashlib
from itertools import combinations

from . import live_visits as visits

ROOTS = ("musdb18hq_train", "moisesdb_train")
N = visits.ANCHORS
L = visits.LENGTH


def rank(*parts):
    return hashlib.sha256(repr(("balanced-studio-control-v1", *parts)).encode()).digest()


def valid_song(item):
    return (set(item) == {"id","root","artist","name","frames"} and item["root"] in ROOTS
            and item["id"] == item["root"] + ":" + item["name"] and bool(item["artist"])
            and type(item["frames"]) is int and item["frames"] > L)


def table_from_reference(reference, earlier):
    """Erase disallowed song identities before choosing replacement excerpts."""
    songs = {x["id"]:x for x in reference["fit_songs"] if valid_song(x)}
    rows = reference["schedule"]
    if len(rows) != N or earlier["fit_songs"] != reference["fit_songs"]:
        raise ValueError("Different reference catalogues")
    ids = {r["id"] for r in rows} & set(songs)
    held = set(reference["forbidden_artists"])
    held.update(x["artist"] for group in reference["held"].values() for x in group)
    if any(songs[k]["artist"] in held for k in ids):
        raise ValueError("A reserved artist overlaps a fitting artist")
    blocked = {k:list(reference["excluded"][k]) for k in sorted(ids)}
    for item in earlier["schedule"]:
        if item["id"] in ids:
            at = item["offset"]
            blocked[item["id"]].append([at, at + L])
    template = []
    for r, offsets in zip(rows, zip(*reference["visits"]["offsets"], strict=True), strict=True):
        if offsets[0] != r["offset"] or len(offsets) != visits.VISITS:
            raise ValueError("Incorrect first visit")
        entry = {"donor":r["donor"], "view":r["view"], "repeat":[offsets.index(u) for u in offsets]}
        if r["id"] in ids:
            if r["artist"] != songs[r["id"]]["artist"]:
                raise ValueError("Incorrect studio artist")
            entry.update(id=r["id"], offsets=list(offsets))
        template.append(entry)
    return dict(fit_songs=[songs[k] for k in sorted(ids)], blocked=blocked, template=template,
                order=reference["order"])


def conflicts(order, template):
    """An ordinary excerpt, a second one and its transition donor need three artists."""
    incompatible = [set() for _ in range(N)]
    for a,b in order:
        donor = template[b]["donor"]
        if template[a]["donor"] is not None or type(donor) is not int or len({a,b,donor}) != 3:
            raise ValueError("Malformed scheduled pair")
        for i,j in combinations((a,b,donor), 2):
            incompatible[i].add(j)
            incompatible[j].add(i)
    return incompatible


def reserve(blocked, song, offsets):
    """Prove the new cuts avoid the fixed panels and every earlier disjoint passage."""
    for at in sorted(set(offsets)):
        if (type(at) is not int or at < 65536 or at % 4096 or at + L + 32768 > song["frames"]
                or any(lo < at+L and hi > at for lo,hi in blocked[song["id"]])):
            raise ValueError("An excerpt overlaps a reserved interval or lies outside the song")
        blocked[song["id"]].append((at, at+L))


def replace(table):
    songs = {s["id"]:s for s in table["fit_songs"]}
    original, order = table["template"], table["order"]
    if (len(original) != N or len(order) != visits.PAGES * visits.BATCHES
            or len(songs) != 143 or not all(map(valid_song,table["fit_songs"]))
            or len(table["fit_songs"]) != len(songs) or set(songs) != set(table["blocked"])):
        raise ValueError("Expected the fixed studio schedule")
    blocked = {k:list(v) for k,v in table["blocked"].items()}
    incompatible = conflicts(order,original)
    rows = [None] * N
    offsets = [[None] * N for _ in range(visits.VISITS)]
    pending = []
    count, page, song_count, role = Counter(), Counter(), Counter(), Counter()

    def install(i, key, values):
        s = songs[key]
        r = original[i]
        a = s["artist"]
        if (any(rows[j] is not None and rows[j]["artist"] == a for j in incompatible[i])
            or [values.index(t) for t in values] != r["repeat"]):
            raise ValueError("Invalid donor, artist or repeated passage")
        reserve(blocked,s,values)
        rows[i] = dict(id=key,artist=a,offset=values[0],donor=r["donor"],view=r["view"])
        for visit,v in zip(offsets,values,strict=True):
            visit[i] = v
        count[a] += 1
        page[i // visits.PER_SHARD,a] += 1
        song_count[key] += 1
        role[r["view"],a] += 1

    for i,r in enumerate(original):
        if "id" in r:
            install(i,r["id"],r["offsets"])
        else:
            pending.append(i)
    if len(pending) != 512 or len(count) != 38 or set(count.values()) != {16}:
        raise ValueError("The template no longer matches the studio artists")
    available = {}
    for k,s in songs.items():
        available[k] = sorted(visits.legal(s["frames"],blocked[k]), key=lambda t:rank("sample",k,t))
    # Use scarce four-cut slots first. Spread substitutions across artists and
    # recordings, keeping all four visits to one song and the same repeat mask.
    for i in sorted(pending, key=lambda j:(-len(set(original[j]["repeat"])), -len(incompatible[j]), rank("row",j))):
        r = original[i]
        n = len(set(r["repeat"]))
        forbidden = {rows[j]["artist"] for j in incompatible[i] if rows[j] is not None}
        def priority(k):
            a = songs[k]["artist"]
            return (count[a],page[i//visits.PER_SHARD,a],role[r["view"],a],song_count[k],rank("pick",i,k))
        key = min((k for k in songs if len(available[k]) >= n and songs[k]["artist"] not in forbidden),
                  key=priority)
        changes = {j:available[key].pop() for j in sorted(set(r["repeat"]))}
        install(i,key,[changes[j] for j in r["repeat"]])
    fresh = len({(r["id"],v[i]) for i,r in enumerate(rows) for v in offsets})
    if fresh != visits.EXPECTED or set(s["id"] for s in rows) != set(songs):
        raise ArithmeticError("Wrong coverage")
    v = dict(method="same-song-studio-matched-v1",offsets=offsets,distinct=fresh,
             warmup=88064,samples=65536,grid=4096,pages=visits.PAGES,updates_per_page=visits.BATCHES,
             fallback="original_offset",fallback_count=N*visits.VISITS-fresh)
    plan = dict(fit_songs=table["fit_songs"], schedule=rows, order=order, visits=v)
    for page_id in range(visits.PAGES):
        visits.plan_for_page(plan,page_id)
    return plan


def unchanged(table, i):
    """A changed donor affects the cache even if its anchor remains fixed."""
    r = table["template"][i]
    return "id" in r and (r["donor"] is None or "id" in table["template"][r["donor"]])
