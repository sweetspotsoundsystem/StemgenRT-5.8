"""Build a balanced, artist-disjoint schedule for a separate residual vocal specialist."""
from collections import defaultdict
import random
import re
import unicodedata


def identity(value):
    folded = unicodedata.normalize("NFKD", value).casefold().strip()
    return "".join(c for c in re.sub(r"^the\s+", "", folded) if c.isalnum())


def make_schedule(tracks, held, seed, steps, warm, scored):
    blocked_artists, blocked_titles, blocked_hashes = set(), set(), set()
    for row in held:
        blocked_artists.add(identity(row["artist"]))
        name = row.get("name", "")
        if " - " in name:
            artist, title = name.split(" - ", 1)
            blocked_artists.add(identity(artist))
            blocked_titles.add(identity(title))
        if row.get("title"):
            blocked_titles.add(identity(row["title"]))
        mix = row.get("files", {}).get("mixture", {})
        blocked_hashes.update(x for x in (mix.get("sha256"), mix.get("pcm_sha256"),
                                          row.get("mixture_fingerprint"), row.get("source_sha256")) if x)
    corpora = defaultdict(lambda: defaultdict(list))
    seen_sha = set()
    for t in sorted(tracks, key=lambda x: x["track_id"]):
        artist, title = map(identity, t["name"].split(" - ", 1))
        digest = t["files"]["mixture"]["sha256"]
        if (artist in blocked_artists or title in blocked_titles or digest in blocked_hashes or digest in seen_sha
                or t["effective_frames"] < warm + scored or len(t["vocal_active_seconds"]) < 8):
            continue
        corpora[t["root_id"]][artist].append(t)
        seen_sha.add(digest)
    roots = sorted(corpora)
    if len(roots) != 2 or steps % 8 or min(len(corpora[r]) for r in roots) < 2:
        raise ValueError("Need two eligible recording corpora and balanced interventions")
    rng = random.Random(seed)
    artists, songs = {}, {}
    for root in roots:
        artists[root] = sorted(corpora[root])
        rng.shuffle(artists[root])
        for artist in artists[root]:
            songs[root, artist] = list(corpora[root][artist])
            rng.shuffle(songs[root, artist])
    visits = defaultdict(int)
    scheduled, used = [], set()
    for i in range(steps):
        root = roots[i % 2]
        artist = artists[root][(i // 2) % len(artists[root])]
        deck = songs[root, artist]
        visit = visits[root, artist]
        t = deck[visit % len(deck)]
        visits[root, artist] += 1
        last = (t["effective_frames"] - warm - scored) // 128
        active = [q for q in t["vocal_active_seconds"] if warm <= q*44100 <= last*128+warm]
        # Two thirds of excerpts center a vocal-active second within the scored region.
        for _ in range(128):
            if visit % 3 != 2 and active:
                seconds = rng.choice(active)
                center = seconds*44100 + rng.randrange(44100)
                hop = min(last, max(0, (center - warm - scored//2)//128))
            else:
                hop = rng.randrange(last+1)
            token = (t["track_id"], 128*hop)
            if token not in used:
                break
        else:
            raise ValueError("Exhausted distinct physical training addresses")
        used.add(token)
        # Rotate the assignment across both corpora, including every gain for each guard.
        condition = (i//2 + i%2) % 8
        scheduled.append(dict(id=t["track_id"], name=t["name"], root=root, artist=artist, offset=128*hop,
                              vocal_gain=(.25,.5,1.5,2.)[condition//2],
                              guard=("vocal_solo","vocal_absent")[condition%2]))
    return scheduled
