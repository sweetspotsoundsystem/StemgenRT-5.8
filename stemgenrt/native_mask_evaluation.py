"""Score native mask endpoints and their frozen waveform references on entire songs."""
from pathlib import Path

import torch

from . import data, drum_conditioned_bass as cascade, drum_conditioned_report as metrics, drum_conditioned_training as material
from . import fader_null, native_mask_distillation as method
from .conditioned_bass_confirmation import summarize
from .joint_residual_training import check_track
from .peer_readout_training import allowed,read,record_lock,save,sha


@torch.inference_mode()
def measure(peers,models,mix,truth,start,device):
    drums=cascade.stream(peers["drums"],mix,device)
    vocals=cascade.stream(peers["vocals"],mix,device)
    mass,signal=None,None
    scores,closure={},{}
    for role,child in [("parent",peers["bass"]),*models.items()]:
        bass=cascade.stream(child,mix,device)
        errors=torch.zeros(len(mix),4,dtype=torch.float64,device=device)
        if role=="parent":
            signal=torch.zeros_like(errors)
            mass=torch.zeros(len(mix),dtype=torch.float64,device=device)
        maximum=0.
        for left in range(start,mix.shape[-1],cascade.BLOCK):
            sl=slice(left,left+cascade.BLOCK)
            m,d,b,v=[x[...,sl].to(device) for x in (mix,drums,bass,vocals)]
            ref=torch.stack([truth[k][...,sl].to(device) for k in fader_null.SOURCES],1).double()
            out=torch.stack((d,b,v,m-((d+b)+v)),1).double()
            errors+=(out-ref).square().sum((2,3));maximum=max(maximum,float((out.sum(1)-m).abs().max()))
            if role=="parent":
                signal+=ref.square().sum((2,3));mass+=m.double().square().sum((1,2))
        if maximum>2e-6:raise ArithmeticError("Native mask stems lost mixture closure")
        scores[role]=errors.tolist();closure[role]=maximum
        del bass
    return [dict(frames=mix.shape[-1]-start,signal=signal[i].tolist(),mix_energy=float(mass[i]),
            errors={k:r[i] for k,r in scores.items()},closure=dict(closure)) for i in range(len(mix))]


def frozen_references(p,label,index,doc):
    for arm,role in (("static","distilled"),("teacher","second_pass")):
        origin=p["reference_scores"][arm];f=Path(origin["path"])/label/f"{index:03}.json"
        if sha(f)!=p["input_bindings"][str(f)]:raise ValueError("Earlier full-song score checksum changed")
        prev=read(f)
        if prev["item"]!=doc["item"] or prev["media_sha256"]!=doc["media_sha256"]:raise ValueError("Unpaired frozen comparison")
        pairs=[(doc["song"],prev["song"])]
        for saved,old in zip(doc["guards"],prev["guards"],strict=True):
            if saved["offset"]!=old["offset"]:raise ValueError("Frozen guard address differs")
            pairs.extend((saved[k],old[k]) for k in ("solo","absent"))
        for present,old in pairs:
            if present["frames"]!=old["frames"] or not torch.allclose(torch.tensor(present["errors"]["parent"],dtype=torch.float64),
                    torch.tensor(old["errors"]["parent"],dtype=torch.float64),rtol=2e-4,atol=1e-7):
                raise ArithmeticError("Original waveform comparison changed")
            present["errors"][arm]=old["errors"][role]
            present["closure"][arm]=old["closure"][role]


def assess(p,digest,out,children,label):
    peers=fader_null.peer_models(children);device=next(peers.parameters()).device
    ep=out/"endpoint.json";end=read(ep)
    if end["plan_sha256"]!=digest or end["device"]!="cuda":raise ValueError("Incomplete trained endpoint")
    models={arm:method.load_deployed(p,digest,peers,out/"paired.pt",end["checkpoint_sha256"],arm)["bass"] for arm in method.RECIPE.arms}
    tracks=children[0]
    if label=="development":
        ref=p["valid"];manifest=data.load_manifest(ref["path"],expected_split="valid",expected_sha256=ref["sha256"],verify_audio_hashes=False)
        tracks={t.track_id:t for t in manifest.tracks}
    directory=out/label;directory.mkdir(exist_ok=True)
    for i,item in enumerate(p[label]):
        allowed(p);f=directory/f"{i:03}.json";identity=dict(item=item,plan_sha256=digest,endpoint_sha256=sha(ep),device=str(device))
        with record_lock(f.with_suffix(".lock")):
            if f.is_file():
                if any(read(f)[k]!=v for k,v in identity.items()):raise ValueError("Unexpected completed native mask score")
                continue
            track=tracks[item["id"]];check_track(track,item);media=material.recording(track)
            song,=measure(peers,models,media["mixture"][None],{k:media[k][None] for k in fader_null.SOURCES},0,device)
            guards=[]
            for at in (item["offsets"][0],item["offsets"][-1]):
                allowed(p);n=p["warmup_samples"]+p["scored_samples"]
                mixes,refs=material.views({s:v[...,at:at+n] for s,v in media.items()},True)
                solo,absent=measure(peers,models,mixes[1:],{k:v[1:] for k,v in refs.items()},p["warmup_samples"],device)
                guards.append(dict(offset=at,solo=solo,absent=absent))
            doc=identity|dict(song=song,guards=guards,media_sha256={k:track.files[k].sha256 for k in media})
            frozen_references(p,label,i,doc);save(f,doc)
            del media,refs,mixes
        print(label,i+1,item["artist"],flush=True)


def report(p,digest,out):
    ep=out/"endpoint.json";end=read(ep);files,panels,intervals,coverage={},{},{},{}
    if end["plan_sha256"]!=digest or end["checkpoint_sha256"]!=sha(out/"paired.pt"):raise ValueError("Changed paired native endpoint")
    pairs=tuple((a,b) for a in method.RECIPE.arms for b in ("parent","static","teacher"))+(("distilled","supervised"),)
    for label in ("development","transfer"):
        docs=[]
        for i,item in enumerate(p[label]):
            f=out/label/f"{i:03}.json";doc=read(f)
            if doc["item"]!=item or doc["plan_sha256"]!=digest or doc["endpoint_sha256"]!=sha(ep) or doc["device"]!="cuda:0":raise ValueError("Incomplete panel")
            files[label+"/"+f.name]=sha(f);docs.append(doc)
        roots=sorted({r["item"]["root"] for r in docs})
        panels[label]=metrics.cohort(docs,p["seed"],comparisons=pairs);intervals[label]={}
        for arm in method.RECIPE.arms:
            groups={t:[v for r in docs if r["item"]["root"]==t and (v:=metrics.per_artist(r,arm,"parent")["bass"]) is not None] for t in roots}
            intervals[label][arm]=summarize(groups,p["seed"])
        coverage[label]=dict(songs=len(docs),frames=sum(r["song"]["frames"] for r in docs))
    criteria={}
    def ge(tab,key,value):return tab[key]["mean"] is not None and tab[key]["mean"]>=value
    for arm in method.RECIPE.arms:
        tab=panels["transfer"][arm+"_vs_parent"]
        criteria[arm]=dict(bass=ge(tab,"bass",.10) and intervals["transfer"][arm]["ci975"][0]>0,
            earlier_student=panels["transfer"][arm+"_vs_static"]["bass"]["ci95"][0]>0,development=ge(panels["development"][arm+"_vs_parent"],"bass",0),
            other=ge(tab,"other",0),four=ge(tab,"four_stems",0),solo=ge(tab,"solo",-.10),absent=ge(tab,"absent",-.10))
    qualified={a:all(v.values()) for a,v in criteria.items()}
    benefit=panels["transfer"]["distilled_vs_supervised"]["bass"]["ci95"][0]>0
    save(out/"result.json",dict(plan_sha256=digest,endpoint_sha256=sha(ep),files=files,panels=panels,familywise=intervals,
        coverage=coverage,qualified_arms=qualified,criteria=criteria,qualifies=any(qualified.values()),teacher_benefit=benefit,fit_device=end["device"]))
    print("Native mask results",qualified,"distillation benefit",benefit,flush=True)
