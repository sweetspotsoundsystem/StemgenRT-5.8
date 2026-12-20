"""Select disjoint physical training windows after excluding every assessment recording."""
from collections import defaultdict, deque
import random

from .residual_expert_schedule import identity

GUARDS = ("drums_solo","drums_absent","bass_solo","bass_absent")


def make_schedule(tracks,held,seed,steps,warm,scored):
    if steps%16 or warm%128 or scored%128 or min(warm,scored)<=0:
        raise ValueError("Expected a balanced schedule of complete audio hops")
    artists,titles,hashes=set(),set(),set()
    for r in held:
        artists.add(identity(r["artist"]))
        if " - " in r.get("name",""):
            artist,title=map(identity,r["name"].split(" - ",1))
            artists.add(artist);titles.add(title)
        if r.get("title"):
            titles.add(identity(r["title"]))
        mixture=r.get("files",{}).get("mixture",{})
        hashes.update(v for v in (mixture.get("sha256"),mixture.get("pcm_sha256"),
                                  r.get("mixture_fingerprint"),r.get("source_sha256")) if v)
    rng=random.Random(seed)
    length=(warm+scored)//128
    corpora=defaultdict(lambda:defaultdict(list))
    seen=set()
    for track in sorted(tracks,key=lambda t:t["track_id"]):
        artist,title=map(identity,track["name"].split(" - ",1))
        mixsha=track["files"]["mixture"]["sha256"]
        if artist in artists or title in titles or mixsha in hashes or mixsha in seen:
            continue
        nhops=track["effective_frames"]//128
        if nhops<length:
            continue
        seen.add(mixsha)
        start=rng.randrange(nhops%length+1)
        addresses=[128*off for off in range(start,nhops-length+1,length)]
        rng.shuffle(addresses)
        corpora[track["root_id"]][artist].append((track,deque(addresses)))
    roots=sorted(corpora)
    if len(roots)!=2:
        raise ValueError("Expected the two registered training corpora")
    artists_by_root={};songs_by_artist={}
    for root in roots:
        order=sorted(corpora[root]);rng.shuffle(order)
        artists_by_root[root]=deque(order)
        for artist in order:
            songs=corpora[root][artist];rng.shuffle(songs)
            songs_by_artist[root,artist]=deque(songs)
    schedule=[]
    for i in range(steps):
        root=roots[i%2];artists=artists_by_root[root]
        if not artists:
            raise ValueError("Exhausted nonoverlapping training windows")
        artist=artists.popleft();songs=songs_by_artist[root,artist]
        t,offsets=songs.popleft()
        offset=offsets.popleft()
        if offsets:
            songs.append((t,offsets))
        if songs:
            artists.append(artist)
        condition=(i//2+i%2)%8
        schedule.append(dict(id=t["track_id"],root=root,artist=artist,name=t["name"],offset=offset,
                             bass_gain=(.5,1.5)[condition//4],guard=GUARDS[condition%4],donor=None))
    return schedule
