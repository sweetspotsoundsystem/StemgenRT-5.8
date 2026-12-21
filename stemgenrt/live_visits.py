"""Change only the excerpt offset on repeated visits to a training song."""
from collections import Counter,defaultdict
import hashlib

ANCHORS = 1120
SONGS = 175
ARTISTS = 70
VISITS = 4
SHARDS = 4
PER_SHARD = ANCHORS//SHARDS
BATCHES = PER_SHARD//2
PAGES = SHARDS*VISITS
LENGTH = 88064+65536
EXPECTED = 3960


def rank(tag,song,value):
    key = f"live-training-visits-v1|{tag}|{song}|{value}"
    return hashlib.sha256(key.encode("utf-8")).digest()


def legal(frames,blocked):
    """Greedy interval packing on the same grid and with the same margins as the original sampler."""
    first = 65536
    for offset in range(first,frames-LENGTH-32768+1,4096):
        if offset>=first and all(offset>=hi or offset+LENGTH<=lo for lo,hi in blocked):
            yield offset
            first = offset+LENGTH


def choose(song,indices,slots):
    """Use each fresh interval at most once. Spread scarce ones across visits."""
    places = [(visit,index) for index in indices for visit in range(1,VISITS)]
    places.sort(key=lambda pair:rank("visit",song,pair[0]*ANCHORS+pair[1]))
    candidates = sorted(slots,key=lambda start:rank("draw",song,start))
    return zip(places,candidates)


def visits(reference,earlier):
    """Build a table for each of four visits without reading waveforms or targets."""
    if (reference["warmup_samples"]!=88064 or reference["scored_samples"]!=65536
            or reference["excluded"]!=earlier["excluded"]
            or reference["fit_songs"]!=earlier["fit_songs"]):
        raise ValueError("Expected the original training catalogue and interval exclusions")
    rows = reference["schedule"]
    by_song = defaultdict(list)
    tracks = {s["id"]:s for s in reference["fit_songs"]}
    held = {r["artist"] for panel in reference["held"].values() for r in panel}
    blocked = defaultdict(list)
    for song,ranges in reference["excluded"].items():
        blocked[song].extend(ranges)
    for item in earlier["schedule"]:
        offset = item["offset"]
        blocked[item["id"]].append((offset,offset+LENGTH))
    for i,item in enumerate(rows):
        key,at = item["id"],item["offset"]
        track = tracks[key]
        if (item["artist"]!=track["artist"] or item["artist"] in held
                or item["artist"] in reference["forbidden_artists"]
                or type(at) is not int or at%4096 or at<65536 or at+LENGTH>track["frames"]-32768
                or any(at<hi and at+LENGTH>lo for lo,hi in blocked[key])):
            raise ValueError("Invalid scheduled training cut")
        by_song[key].append(i)
        blocked[key].append((at,at+LENGTH))
    artists = Counter(r["artist"] for r in rows)
    if (len(rows)!=ANCHORS or len(by_song)!=SONGS or len(artists)!=ARTISTS
            or set(artists.values())!={16}):
        raise ValueError("Unexpected schedule or artist counts")
    offsets = [[r["offset"] for r in rows] for _ in range(VISITS)]
    for key,indices in by_song.items():
        slots = legal(tracks[key]["frames"],blocked[key])
        for (visit,index),at in choose(key,indices,slots):
            offsets[visit][index] = at
    count = len({(r["id"],at) for table in offsets for r,at in zip(rows,table,strict=True)})
    if count!=EXPECTED:
        raise ValueError("Changed number of disjoint intervals")
    return dict(method="same-song-fresh-visits-v1",offsets=offsets,distinct=count,
                warmup=88064,samples=65536,grid=4096,pages=PAGES,updates_per_page=BATCHES,
                fallback="original_offset",fallback_count=VISITS*ANCHORS-count)


def plan_for_page(plan,page):
    """One device cache covers 140 consecutive updates on the same 280 song and view pairs."""
    if type(page) is not int or not 0<=page<PAGES:
        raise ValueError("Invalid training visit")
    shard,visit = divmod(page,VISITS)
    rows = plan["schedule"]
    offsets = plan["visits"]["offsets"][visit]
    indices = range(PER_SHARD*shard,PER_SHARD*(shard+1))
    batches = plan["order"][page*BATCHES:(page+1)*BATCHES]
    if (len(rows)!=ANCHORS or len(offsets)!=ANCHORS or len(batches)!=BATCHES
            or any(type(offsets[i]) is not int or offsets[i]<65536 or offsets[i]%4096 for i in indices)
            or (visit==0 and any(offsets[i]!=rows[i]["offset"] for i in indices))
            or any(type(i) is not int for b in batches for i in b)
            or any(len(b)!=2 for b in batches) or sorted(i for b in batches for i in b)!=list(indices)
            or any(rows[i]["donor"] is not None and (type(rows[i]["donor"]) is not int or rows[i]["donor"] not in indices) for i in indices)):
        raise ValueError("The view order no longer matches the cache")
    selected = list(rows)
    for i in indices:
        selected[i] = rows[i]|dict(offset=offsets[i])
    return plan|dict(schedule=selected),shard
