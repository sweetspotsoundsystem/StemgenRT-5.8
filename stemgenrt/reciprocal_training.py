"""Calibrate and evaluate reciprocal Drums and Bass re-separation."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch

from . import checkpoint, data, drum_conditioned_bass as cascade
from . import drum_conditioned_report as comparison, drum_conditioned_training as source, fader_null, reciprocal_stems as model
from .bandwise_drum_blend import teacher_gain
from .joint_residual_training import check_track, read_audio
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, record_lock, save, sha
from .vocal_symmetry_training import systems


def views(media, guards):
    mixtures, references = source.views(media, guards)
    if not guards:
        return mixtures, references
    drums = media["drums"]
    mixes = torch.stack((drums, media["mixture"]-drums))
    for name in fader_null.SOURCES:
        original = media[name]
        silence = torch.zeros_like(original)
        extra = (original, silence) if name == "drums" else (silence, original)
        references[name] = torch.cat((references[name], torch.stack(extra)))
    return torch.cat((mixtures, mixes)), references


@torch.inference_mode()
def measure(net, mix, truth, start, bass_gain, device, weights=None):
    drums, bass, vocals, teacher, change = model.signals(net, mix, device, bass_gain)
    zeros = lambda *size: torch.zeros(*size, device=device, dtype=torch.float64)
    count = len(mix)
    errors = {role: zeros(count, 4) for role in ("parent", "teacher", *(weights or {}))}
    closure = dict.fromkeys(errors, 0.)
    mass, signal, moments = zeros(count), zeros(count, 4), zeros(count, 4)
    for left in range(start, mix.shape[-1], cascade.BLOCK):
        sl = slice(left, left+cascade.BLOCK)
        m, dr, b, v, tb, delta = [t[...,sl].to(device) for t in (mix, drums, bass, vocals, teacher, change)]
        refs = torch.stack([truth[s][...,sl].to(device) for s in fader_null.SOURCES], 1).double()
        mass += m.double().square().sum((1,2))
        signal += refs.square().sum((2,3))
        for role in errors:
            if role in ("parent", "teacher"):
                chosen = tb if role == "teacher" else b
                pred = torch.stack((dr, chosen, v, m-((dr+chosen)+v)), 1)
            else:
                pred = model.mix_stems(m, dr, tb, v, delta, weights[role].float())
            err = pred.double() - refs
            errors[role] += err.square().sum((2,3))
            closure[role] = max(closure[role], float((pred.double().sum(1)-m).abs().max()))
            if weights is None and role == "teacher":
                direction = delta.double()
                moments += torch.stack([direction.square().sum((1,2)),
                    *[(direction*err[:,j]).sum((1,2)) for j in (0,1,3)]], 1)
    if max(closure.values()) > 2e-6:
        raise ArithmeticError("Reciprocal outputs lost mixture alignment")
    return [dict(frames=mix.shape[-1]-start, signal=signal[i].tolist(), mix_energy=float(mass[i]),
                errors={k:w[i].tolist() for k,w in errors.items()}, closure=closure,
                **({"moments":moments[i].tolist()} if weights is None else {})) for i in range(count)]


def quadratic(rows, device):
    if torch.device(device).type != "cuda":
        raise ValueError("Construct the calibration objective on CUDA")
    tensor = lambda values: torch.tensor(values, dtype=torch.float64, device=device)
    gram, rhs = tensor([[0.,0.],[0.,0.]]), tensor([0.,0.])
    for kind, probability in zip(model.KINDS, (.8,.05,.05,.05,.05), strict=True):
        examples = [r for r in rows if r["kind"] == kind]
        if len(examples) != (8 if kind == "ordinary" else 2):
            raise ValueError("Incomplete artist calibration material")
        floor = (1e-4*tensor([r["mix_energy"] for r in examples]).sum()).clamp_min(1e-12)
        errors = tensor([r["errors"]["teacher"] for r in examples]).sum(0)
        a,b,c = probability*tensor([.45,.35,.2])/errors[[0,1,3]].clamp_min(floor)
        energy, ed, eb, eo = tensor([r["moments"] for r in examples]).sum(0)
        gram += energy*torch.stack((a+c, -c, -c, b+c)).reshape(2,2)
        rhs += torch.stack((-a*ed + c*eo, b*eb - c*eo))
    return gram, rhs


def fit(p, digest, out, children, replay):
    net = fader_null.peer_models(children)
    device = next(net.parameters()).device
    if device.type != "cuda":
        raise ValueError("The reciprocal fit requires CUDA")
    gain = teacher_gain(p, device)
    gram = torch.zeros(2,2,device=device,dtype=torch.float64)
    rhs = torch.zeros(2,device=device,dtype=torch.float64)
    folder = out/"artists"
    folder.mkdir(exist_ok=True)
    seen, files = set(), {}
    for i,item in enumerate(p["fit"]):
        allowed(p)
        path = folder/f"{i:03}.json"
        track = children[0][item["id"]]
        check_track(track, item)
        if not path.is_file():
            if replay:
                raise ValueError("Missing completed calibration artist")
            rows = []
            for j, passage in enumerate(item["passages"]):
                allowed(p)
                at = passage["offset"]
                controls = j in (0,len(item["passages"])-1)
                mixes, refs = views(read_audio(track,at,p,seen), controls)
                measured = measure(net,mixes,refs,p["warmup_samples"],gain,device)
                rows.extend(dict(kind=k,offset=at,**v) for k,v in zip(model.KINDS if controls else ("ordinary",),measured,strict=True))
            save(path,dict(plan_sha256=digest,item=item,device=str(device),rows=rows))
        record = read(path)
        if record["plan_sha256"] != digest or record["device"] != str(device) or record["item"] != item:
            raise ValueError("Changed calibration artist")
        g,h = quadratic(record["rows"], device)
        gram += g/len(p["fit"])
        rhs += h/len(p["fit"])
        files[path.name] = sha(path)
        print("fit",i+1,item["artist"],flush=True)
    allowed(p)
    weights = {k:w.cpu() for k,w in model.solve(gram,rhs).items()}
    state = checkpoint.state_sha256(weights)
    dest = out/"reciprocal.pt"
    if dest.is_file() or replay:
        previous = torch.load(dest, map_location="cpu", weights_only=True)
        if previous["files"]!=files or previous["state_sha256"]!=state or previous["plan_sha256"]!=digest:
            raise ValueError("Reciprocal calibration recovery differs")
    else:
        checkpoint._atomic_save(dest,dict(schema=model.SCHEMA,plan_sha256=digest,device=str(device),peers=p["peers"],teacher=p["teacher"],
                files=files,weights=weights,state_sha256=state))
    ep = out/"endpoint.json"
    end = dict(plan_sha256=digest,checkpoint_sha256=sha(dest),device=str(device),files=files,state_sha256=state,
             global_gain=gain,weights={k:v.tolist() for k,v in weights.items()},gram=gram.tolist(),rhs=rhs.tolist())
    if replay:
        if read(ep) != end:
            raise ArithmeticError("Reciprocal endpoint changed on replay")
        save(out/"recovery-verification.json",dict(plan_sha256=digest,endpoint_sha256=sha(ep),identical_coefficients=True,device=str(device)))
    else:
        save(ep,end)
    print("CUDA calibration",end["weights"],flush=True)


def assess(p,digest,out,children,label):
    net = fader_null.peer_models(children)
    device = next(net.parameters()).device
    ep = out/"endpoint.json"
    end = read(ep)
    weights = model.load_weights(p,out/"reciprocal.pt",end["checkpoint_sha256"],digest,device)
    gain = teacher_gain(p,device)
    def evaluate(mix, truth, start):
        return measure(net, mix, truth, start, gain, device, weights)
    score_panel(p, digest, out, children, label, device, evaluate)


def score_panel(p, digest, out, children, label, device, evaluate):
    """Score the same full songs and four physical guard views for each registered arm."""
    ep = out / "endpoint.json"
    tracks = children[0]
    if label=="development":
        ref=p["valid"]
        manifest=data.load_manifest(ref["path"],expected_split="valid",expected_sha256=ref["sha256"],verify_audio_hashes=False)
        tracks={t.track_id:t for t in manifest.tracks}
    folder=out/label
    folder.mkdir(exist_ok=True)
    for i,item in enumerate(p[label]):
        allowed(p)
        path=folder/f"{i:03}.json"
        identity=dict(item=item,plan_sha256=digest,endpoint_sha256=sha(ep),device=str(device))
        with record_lock(path.with_suffix(".lock")):
            if path.exists():
                if any(read(path)[k]!=v for k,v in identity.items()):
                    raise ValueError("Changed full-song reciprocal score")
                continue
            track=tracks[item["id"]]
            check_track(track,item)
            media=source.recording(track)
            song,=evaluate(media["mixture"][None],{s:media[s][None] for s in fader_null.SOURCES},0)
            guards=[]
            for at in (item["offsets"][0],item["offsets"][-1]):
                allowed(p)
                n=p["warmup_samples"]+p["scored_samples"]
                mixes,refs=views({s:t[...,at:at+n] for s,t in media.items()},True)
                rows=evaluate(mixes[1:],{s:v[1:] for s,v in refs.items()},p["warmup_samples"])
                guards.append(dict(offset=at,**dict(zip(model.KINDS[1:],rows,strict=True))))
            save(path,identity|dict(song=song,guards=guards,media_sha256={k:track.files[k].sha256 for k in media}))
            del media, mixes, refs
        print(label,i+1,item["artist"],flush=True)


def artist_metrics(doc,arm,base):
    import math
    values=comparison.per_artist(doc,arm,base)
    for key in ("drum_solo","drum_absent"):
        rows=[g[key] for g in doc["guards"] if g[key]["mix_energy"]>2e-5*g[key]["frames"]]
        if rows:
            old,new=(max(1e-24,math.fsum(row["errors"][role][0] for row in rows)) for role in (base,arm))
            values[key]=10*math.log10(old/new)
        else:
            values[key]=None
    return values


def summarize(docs,arm,base,seed):
    values=[(r["item"]["root"],artist_metrics(r,arm,base)) for r in docs]
    roots=sorted({root for root,_ in values})
    table={}
    for metric in values[0][1]:
        groups={root:np.asarray([v[metric] for corpus,v in values if corpus==root and v[metric] is not None]) for root in roots}
        counts={root:len(group) for root,group in groups.items()}
        if min(counts.values())==0:
            table[metric]=dict(mean=None,ci95=[None,None],ci975=[None,None],artists=counts,by_corpus={})
            continue
        rng=np.random.default_rng(seed)
        boot=[v[rng.integers(len(v),size=(20000,len(v)))].mean(1) for v in groups.values()]
        q=np.quantile(np.mean(boot,axis=0),[.0125,.025,.975,.9875]).tolist()
        means={root:float(group.mean()) for root,group in groups.items()}
        table[metric]=dict(mean=float(np.mean(list(means.values()))),ci95=q[1:3],ci975=[q[0],q[3]],artists=counts,by_corpus=means)
    return table


def adjusted_artist_interval(docs, arm, base, metric, seed, comparisons):
    roots = sorted({d["item"]["root"] for d in docs})
    rng = np.random.default_rng(seed)
    samples = []
    for root in roots:
        v = np.asarray([value for d in docs if d["item"]["root"] == root and
                        (value := artist_metrics(d, arm, base)[metric]) is not None])
        if len(v) == 0:
            return [None, None]
        samples.append(v[rng.integers(len(v), size=(20000, len(v)))].mean(1))
    alpha = .05 / (2 * comparisons)
    return np.quantile(np.mean(samples, axis=0), [alpha, 1 - alpha]).tolist()


def report(p,digest,out):
    ep=out/"endpoint.json"
    end=read(ep)
    files,panels,coverage={},{},{}
    if end["plan_sha256"]!=digest or end["checkpoint_sha256"]!=sha(out/"reciprocal.pt"):
        raise ValueError("Reciprocal endpoint changed")
    pairs=tuple((arm,base) for arm in model.ARMS for base in ("teacher","parent"))+(("reciprocal","drums_only"),("teacher","parent"))
    for label in ("development","transfer"):
        docs=[]
        for i,item in enumerate(p[label]):
            f=out/label/f"{i:03}.json"
            doc=read(f)
            if doc["item"]!=item or doc["plan_sha256"]!=digest or doc["endpoint_sha256"]!=sha(ep) or doc["device"]!="cuda:0":
                raise ValueError("Mismatched completed artist score")
            files[label+"/"+f.name]=sha(f)
            docs.append(doc)
        coverage[label]=dict(songs=len(docs),frames=sum(r["song"]["frames"] for r in docs))
        panels[label]={arm+"_vs_"+base:summarize(docs,arm,base,p["seed"]) for arm,base in pairs}
    def ge(tab,key,x):
        return tab[key]["mean"] is not None and tab[key]["mean"]>=x
    criteria={}
    for arm in model.ARMS:
        tab=panels["transfer"][arm+"_vs_teacher"]
        orig=panels["transfer"][arm+"_vs_parent"]
        dev=panels["development"][arm+"_vs_teacher"]["drums"]["mean"]
        criteria[arm]=dict(drums=ge(tab,"drums",.10) and tab["drums"]["ci975"][0]>0,four=ge(tab,"four_stems",.03),
            bass=ge(tab,"bass",-.02),other=ge(tab,"other",-.03),development=dev is not None and dev>0,
            parent_bass=ge(orig,"bass",.10) and orig["bass"]["ci95"][0]>0,**{key:ge(tab,key,-.10) for key in model.KINDS[1:]})
    passed={k:all(v.values()) for k,v in criteria.items()}
    lower=panels["transfer"]["reciprocal_vs_drums_only"]["bass"]["ci95"][0]
    save(out/"result.json",dict(plan_sha256=digest,endpoint_sha256=sha(ep),panels=panels,coverage=coverage,files=files,
        criteria=criteria,qualified_arms=passed,qualifies=any(passed.values()),routing_benefit=lower is not None and lower>0,fit_device=end["device"]))
    print("Reciprocal results",passed,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fit","replay","score","report"))
    parser.add_argument("--panel",choices=("development","transfer"))
    parser.add_argument("--plan",required=True,type=Path)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    p=read(args.plan)
    if sha(args.plan)!=args.sha256 or p["schema"]!=model.SCHEMA or (args.stage=="score")!=(args.panel is not None) or any(
            sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items()):
        raise ValueError("Changed reciprocal plan, inputs or arguments")
    allowed(p)
    args.output.mkdir(parents=True,exist_ok=True)
    if args.stage=="report":
        report(p,args.sha256,args.output)
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("The registered training GPU is unavailable")
    configure(p["seed"],"cuda")
    if runtime("cuda")!=p["training_runtime"]:
        raise ValueError("Changed training runtime")
    children=systems(p,"cuda")
    if args.stage=="score":
        assess(p,args.sha256,args.output,children,args.panel)
    else:
        with record_lock(args.output/"fit.lock"):
            fit(p,args.sha256,args.output,children,args.stage=="replay")


if __name__=="__main__":
    main()
