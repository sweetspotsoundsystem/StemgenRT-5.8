"""Reserve training and evaluation passages from ordinary multitracks without loading model weights."""
import argparse
from pathlib import Path
import hashlib
import itertools
import json

from stemgenrt import data, sustain_match
from stemgenrt.joint_residual_training import check_track, read_audio
from stemgenrt.peer_readout_training import save, sha
from stemgenrt.stem_swap_evaluation import offsets

SEED = 20261206
STEPS = 96


def rank(*pieces):
    return hashlib.sha256(repr((SEED,*pieces)).encode()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def schedule(inventory, method):
    by_artist = {}
    for entry in inventory:
        item = {k:entry[k] for k in ("id","root","name","artist")}
        if method == "sustain":
            options = [dict(offsets=[entry["passages"][j]["offset"] for j in p["indices"]],pair=p,reverse=rev)
                       for p in entry["pairs"] for rev in (False,True)]
        elif method == "polarity":
            options = [dict(offset=x["offset"]) for x in entry["passages"] if x["joint_active_hops"] >= 128]
        else:
            raise ValueError("Unknown source transformation")
        if options:
            by_artist[item["artist"]] = [item|o for o in sorted(options,key=lambda v:rank(item["artist"],v))]
    if not by_artist: return []
    result=[]
    for round_number in itertools.count():
        artists=sorted(by_artist,key=lambda a:rank("artist",round_number,a))
        for artist in artists:
            options=by_artist[artist]
            result.append(options[round_number%len(options)] | {"guard":"bass_solo" if (len(result)%2==0) else "bass_absent"})
            if len(result)==STEPS: return result


def prepare(source,ordinary):
    """Obtain the two deterministic fitting schedules and disjoint assessment addresses from reference stems."""
    p=load(ordinary)
    discovery=load(source)
    manifests={}
    for label,key in (("train","manifest"),("valid","valid")):
        info=p[key]
        m=data.load_manifest(info["path"],expected_split=label,expected_sha256=info["sha256"],verify_audio_hashes=False)
        manifests[label]={t.track_id:t for t in m.tracks}
    seen=set()
    groups={}
    for group,items,lookup in (("fit",discovery["panel"],"train"),("development",p["development"],"valid"),("transfer",p["transfer"],"train")):
        rows=[]
        for idx,item in enumerate(items):
            t=manifests[lookup][item["id"]];check_track(t,item)
            points=item.get("passages") or offsets(t,p["warmup_samples"],p["scored_samples"])
            clips=[read_audio(t,v["offset"],p,seen) for v in points]
            pairs,candidates=sustain_match.screen(clips,p["warmup_samples"])
            rows.append(dict(**{k:item[k] for k in ("id","artist","name","root")},passages=points,pairs=pairs,candidates=candidates))
            print(group,idx+1,item["artist"],len(pairs),flush=True)
        groups[group]=rows
    artists=[r["artist"] for panel in groups.values() for r in panel]
    if len(set(artists))!=len(artists):
        raise ValueError("The fit and full-song panels require disjoint artists")
    sched={k:schedule(groups["fit"],k) for k in ("sustain","polarity")}
    return dict(seed=SEED,panels=groups,schedules=sched,plans={str(f):sha(f) for f in (source,ordinary)},model_calls=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--discovery",type=Path,required=True,help="Plan containing the fitting artist identities and passages")
    parser.add_argument("--full-song",type=Path,required=True,help="Plan containing train and validation manifests and the held-artist panels")
    parser.add_argument("--output",type=Path,required=True,help="Destination JSON for the reference-derived addresses")
    args=parser.parse_args()
    result=prepare(args.discovery.resolve(),args.full_song.resolve())
    save(args.output,result)
    print("Training artists", {k:len({r["artist"] for r in v}) for k,v in result["schedules"].items()},flush=True)


if __name__=="__main__":
    main()
