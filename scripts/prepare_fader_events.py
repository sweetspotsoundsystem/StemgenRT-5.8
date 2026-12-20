"""Select training notes on fitting artists by reference-only onset and low-drum coincidence."""
from pathlib import Path
import argparse,hashlib,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from prepare_vocal_teacher_manifest import artist_key
from stemgenrt import data,fader_null
from stemgenrt.peer_readout_training import sha,read,save
SEED=20261227

def rank(*xs):
    return hashlib.sha256(json.dumps([SEED,*xs],separators=(",",":")).encode()).hexdigest()

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base-plan",type=Path,required=True)
    cli.add_argument("--screen-plan",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    prior=read(args.base_plan);manifest=prior["manifest"];warm=prior["warmup_samples"]
    length=warm+prior["scored_samples"]
    mf=data.load_manifest(manifest["path"],expected_sha256=manifest["sha256"],expected_split="train",verify_audio_hashes=False)
    ids={t.track_id:t for t in mf.tracks}
    fit={r["artist"]:r for r in prior["fit"]}
    by_artist={a:[] for a in fit}
    for t in mf.tracks:
        a=artist_key(t.name)
        if a in fit:by_artist[a].append(t)
    excluded={}
    for r in read(args.screen_plan)["panel"]:
        for c in r["clips"]:excluded.setdefault(c["id"],[]).append(c["offset"])
    seen=set();rows=[]
    for artist in sorted(fit):
        selected=[];attempted=set()
        preferred=sorted(fit[artist]["clips"],key=lambda a:rank("initial",a["id"],a["offset"]))
        extra=[]
        for t in by_artist[artist]:
            grid=range(0,t.effective_frames-length+1,2205*128)
            extra.extend(dict(id=t.track_id,offset=o) for o in grid)
        extra.sort(key=lambda a:rank("supplement",a["id"],a["offset"]))
        for clip in preferred+extra:
            key,at=clip["id"],clip["offset"]
            if (key,at) in attempted or any(abs(at-x)<length for x in excluded.get(key,())):continue
            if any(z["id"]==key and abs(at-z["offset"])<length for z in selected):continue
            attempted.add((key,at))
            t=ids[key]
            if key not in seen:
                assert all(sha(t.files[s].path)==t.files[s].sha256 for s in ("bass","drums"))
                seen.add(key)
            b,d=(data.CounterAddressedCropDataset._read(t.files[stem],offset=at,frames=length) for stem in ("bass","drums"))
            event=fader_null.find_event(b,d,warm)
            if event:
                selected.append(dict(id=key,name=t.name,root=t.root_id,artist=artist,offset=at,event=event))
            if len(selected)==12:break
        rows.append(dict(artist=artist,root=fit[artist]["root"],events=selected,addresses_examined=len(attempted)))
        print(artist,len(selected),flush=True)
    candidates=[]
    for depth in range(12):
        group=[r["events"][depth] for r in rows if len(r["events"])>depth]
        group.sort(key=lambda row:rank("balance-order",depth,row["artist"]))
        candidates+=group
    if len(candidates)<192:raise ValueError("Fewer than 192 eligible distinct Bass-note interventions")
    schedule=sorted(candidates[:192],key=lambda a:rank("train-order",a["id"],a["offset"]))
    for i,row in enumerate(schedule):row["guard"]=("bass_solo","bass_absent","vocals_solo","vocals_absent")[i%4]
    assert len({(x["id"],x["offset"]) for x in schedule})==192
    save(args.output,dict(seed=SEED,manifest_sha256=manifest["sha256"],screen_plan_sha256=sha(args.screen_plan),
         selector_sha256=sha(ROOT/"stemgenrt/fader_null.py"),candidate_counts={r["artist"]:len(r["events"]) for r in rows},
         schedule=schedule,artists=sorted({x["artist"] for x in schedule})))
    print("192 scheduled",len({k["artist"] for k in schedule}),"artists",flush=True)

if __name__=="__main__":main()
