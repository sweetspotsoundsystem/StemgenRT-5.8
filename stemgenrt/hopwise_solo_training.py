"""Fit and assess mixture-centred, hop-constrained two-pass Bass models."""
import argparse
import os
from pathlib import Path

import torch

from . import checkpoint, conditioned_bass_confirmation as confirmation, data, drum_conditioned_bass as cascade
from . import drum_conditioned_report as metrics, drum_conditioned_training as audio, fader_null, hopwise_solo_bass as model
from .bandwise_drum_blend import teacher_gain
from .joint_residual_training import check_track, read_audio
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, record_lock, save, sha
from .vocal_symmetry_training import systems


@torch.inference_mode()
def measure(peers, mix, truth, start, gain, settings, device, *, projection=model, controls=None):
    if start % cascade.HOP or start < 0 or start >= mix.shape[-1]:
        raise ValueError("Scored intervals must start at a physical hop")
    bass, drums, vocals, directions = cascade.outputs(peers,mix,device)
    def zeros(*dims):
        return torch.zeros(*dims,dtype=torch.float64,device=device)
    controls = controls or {}
    names = ("parent","teacher",*controls,*settings)
    errors = {k:zeros(len(mix),4) for k in names}
    closures = {k:zeros(len(mix)) for k in names}
    excess = {k:zeros(len(mix)) for k in settings}
    signal = zeros(len(mix),4)
    mass = zeros(len(mix))
    for left in range(start,mix.shape[-1],cascade.BLOCK):
        sl = slice(left,left+cascade.BLOCK)
        m,b,d,v,delta = [x[...,sl].to(device) for x in (mix,bass,drums,vocals,directions["second_pass"])]
        target = torch.stack([truth[k][...,sl].to(device) for k in fader_null.SOURCES],1).double()
        signal += target.square().sum((2,3))
        mass += m.double().square().sum((1,2))
        move = gain*delta
        original_power = model.energy(b.double()-m.double())
        for k in names:
            if k == "parent":
                out = b
            elif k == "teacher":
                out = b+move
            elif k in controls:
                arm,strength = controls[k]
                out = model.project(m,b,b+strength*move,model.RADII_DB[arm])
            else:
                arm,strength = settings[k]
                db = model.RADII_DB[arm]
                out = projection.project(m,b,b+strength*move,db)
                error = model.energy(out.double()-m.double()) - original_power*(10**(db/10))
                tolerance = (original_power*3e-6).clamp_min(3e-12)
                fraction = error/tolerance
                if projection.BOUNDS_MUTE:
                    original_energy = model.energy(b)
                    null_error = model.energy(out)-original_energy*(10**(db/10))
                    fraction = torch.maximum(fraction,null_error/(original_energy*3e-6).clamp_min(3e-12))
                excess[k] = torch.maximum(excess[k], fraction.amax(1))
            pred = torch.stack((d,out,v,m-((d+out)+v)),1).double()
            errors[k] += (pred-target).square().sum((2,3))
            closures[k] = torch.maximum(closures[k], (pred.sum(1)-m).abs().amax((1,2)))
    if any(x.max().item()>2e-6 for x in closures.values()) or any(x.max().item()>1 for x in excess.values()):
        raise ArithmeticError("Stem closure or a physical-hop error bound was exceeded")
    es = {k:x.tolist() for k,x in errors.items()}
    cs = {k:x.tolist() for k,x in closures.items()}
    xs = {k:x.tolist() for k,x in excess.items()}
    return [dict(frames=mix.shape[-1]-start,signal=signal[i].tolist(),mix_energy=float(mass[i]),
                 errors={k:v[i] for k,v in es.items()},closure={k:v[i] for k,v in cs.items()},
                 maximum_rounding_fraction={k:v[i] for k,v in xs.items()}) for i in range(len(mix))]


def fit(plan, digest, directory, children, replay, *, projection=model, measurement=measure):
    peers = fader_null.peer_models(children)
    device = next(peers.parameters()).device
    if device.type != "cuda":
        raise RuntimeError("Both correction strengths must be fitted on CUDA")
    gain = teacher_gain(plan,device)
    grid = {f"{arm}_{i}":(arm,x) for arm in projection.ARMS for i,x in enumerate(model.STRENGTHS)}
    def tensor(v):
        return torch.as_tensor(v,dtype=torch.float64,device=device)
    curve = {arm:tensor([0.]*len(model.STRENGTHS)) for arm in projection.ARMS}
    folder = directory/"artists"
    folder.mkdir(exist_ok=True)
    files,seen = {},set()
    for i,item in enumerate(plan["fit"]):
        allowed(plan)
        path = folder/f"{i:03}.json"
        track = children[0][item["id"]]
        check_track(track,item)
        if not path.exists():
            if replay:
                raise ValueError("Missing fitting artist")
            rows = []
            for j,point in enumerate(item["passages"]):
                allowed(plan)
                offset = point["offset"]
                guards = j in (0,len(item["passages"])-1)
                mixes,truth = audio.views(read_audio(track,offset,plan,seen),guards)
                stats = measurement(peers,mixes,truth,plan["warmup_samples"],gain,grid,device,projection=projection)
                for k,v in zip(cascade.KINDS if guards else ("ordinary",),stats,strict=True):
                    rows.append(dict(kind=k,offset=offset,**v))
            save(path,dict(item=item,plan_sha256=digest,device=str(device),rows=rows))
        doc = read(path)
        if doc["item"] != item or doc["plan_sha256"] != digest or doc["device"] != str(device):
            raise ValueError("Changed fitting artist")
        for kind,fraction in zip(cascade.KINDS,(.8,.1,.1),strict=True):
            rows = [v for v in doc["rows"] if v["kind"] == kind]
            if len(rows) != (8 if kind == "ordinary" else 2):
                raise ValueError("Incomplete registered views")
            base = tensor([v["errors"]["parent"] for v in rows]).sum(0)
            floor = (1e-4*tensor([v["mix_energy"] for v in rows]).sum()).clamp_min(1e-12)
            baseline = base.clamp_min(floor)
            for arm in curve:
                errors = tensor([[v["errors"][f"{arm}_{i}"] for v in rows] for i in range(len(model.STRENGTHS))]).sum(1)
                curve[arm] += fraction/len(plan["fit"])*(.8*errors[:,1]/baseline[1]+.2*errors[:,3]/baseline[3])
        files[path.name] = sha(path)
        print("fit",i+1,item["artist"],flush=True)
    allowed(plan)
    if any(not torch.isfinite(v).all() for v in curve.values()):
        raise ArithmeticError("Nonfinite calibration score")
    strengths = tensor(model.STRENGTHS)
    weights = {k:strengths[torch.argmin(v)].cpu() for k,v in curve.items()}
    state = checkpoint.state_sha256(weights)
    path = directory/"projection.pt"
    if replay or path.exists():
        old = torch.load(path,map_location="cpu",weights_only=True)
        if old["plan_sha256"] != digest or old["state_sha256"] != state or old["files"] != files:
            raise ValueError("Changed recovered correction strength")
    else:
        checkpoint._atomic_save(path,dict(schema=projection.SCHEMA,plan_sha256=digest,device=str(device),
            peers=plan["peers"],teacher=plan["teacher"],files=files,weights=weights,state_sha256=state))
    end = dict(plan_sha256=digest,device=str(device),global_gain=gain,checkpoint_sha256=sha(path),
               state_sha256=state,weights={k:float(v) for k,v in weights.items()},files=files,
               curves={k:v.tolist() for k,v in curve.items()})
    endpoint = directory/"endpoint.json"
    if replay:
        if end != read(endpoint):
            raise ArithmeticError("CUDA replay changed the endpoint")
        save(directory/"recovery-verification.json",dict(plan_sha256=digest,device=str(device),
             endpoint_sha256=sha(endpoint),identical_coefficients=True))
    else:
        save(endpoint,end)
    print("CUDA strengths",end["weights"],flush=True)


def assess(plan, digest, directory, children, label, *, projection=model, measurement=measure):
    peers = fader_null.peer_models(children)
    device = next(peers.parameters()).device
    end = directory/"endpoint.json"
    controls = projection.controls(plan,device) if hasattr(projection,"controls") else {}
    weights = projection.load_weights(plan,directory/"projection.pt",read(end)["checkpoint_sha256"],digest,device)
    settings = {k:(k,float(v)) for k,v in weights.items()}
    gain = teacher_gain(plan,device)
    tracks = children[0]
    if label == "development":
        ref = plan["valid"]
        manifest = data.load_manifest(ref["path"],expected_split="valid",expected_sha256=ref["sha256"],verify_audio_hashes=False)
        tracks = {t.track_id:t for t in manifest.tracks}
    folder = directory/label
    folder.mkdir(exist_ok=True)
    for i,item in enumerate(plan[label]):
        allowed(plan)
        path = folder/f"{i:03}.json"
        identity = dict(item=item,plan_sha256=digest,endpoint_sha256=sha(end),device=str(device))
        with record_lock(path.with_suffix(".lock")):
            if path.exists():
                old = read(path)
                if any(old[k] != v for k,v in identity.items()):
                    raise ValueError("Mismatched completed song")
                continue
            track = tracks[item["id"]]
            check_track(track,item)
            media = audio.recording(track)
            song, = measurement(peers,media["mixture"][None],{s:media[s][None] for s in fader_null.SOURCES},0,gain,settings,device,projection=projection,controls=controls)
            guards = []
            for offset in (item["offsets"][0],item["offsets"][-1]):
                allowed(plan)
                length = plan["warmup_samples"]+plan["scored_samples"]
                mixes,truth = audio.views({k:v[...,offset:offset+length] for k,v in media.items()},True)
                isolated,muted = measurement(peers,mixes[1:],{s:v[1:] for s,v in truth.items()},plan["warmup_samples"],gain,settings,device,projection=projection,controls=controls)
                guards.append(dict(offset=offset,solo=isolated,absent=muted))
            save(path,identity|dict(song=song,guards=guards,media_sha256={k:track.files[k].sha256 for k in media}))
            del media,mixes,truth
        print(label,i+1,item["artist"],flush=True)


def report(p, digest, out, *, projection=model):
    end = out/"endpoint.json"
    e = read(end)
    if e["plan_sha256"] != digest or sha(out/"projection.pt") != e["checkpoint_sha256"]:
        raise ValueError("Changed fitted endpoint")
    pairs = [(k,ref) for k in model.RADII_DB for ref in ("teacher","parent")] + [("teacher","parent"),("relaxed","strict")]
    if projection.BOUNDS_MUTE:
        pairs.extend((k,"single_"+k) for k in model.RADII_DB)
        pairs.extend(("single_"+k,"parent") for k in model.RADII_DB)
    tables,intervals,files,coverage = {},{},{},{}
    for label in ("development","transfer"):
        docs = []
        for i,item in enumerate(p[label]):
            f = out/label/f"{i:03}.json"
            d = read(f)
            if d["item"] != item or d["plan_sha256"] != digest or d["endpoint_sha256"] != sha(end) or d["device"] != "cuda:0":
                raise ValueError("Incomplete projection evaluation")
            docs.append(d)
            files[label+"/"+f.name] = sha(f)
        tables[label] = metrics.cohort(docs,p["seed"],comparisons=pairs)
        intervals[label] = {}
        for arm in model.RADII_DB:
            groups = {doc["item"]["root"]:[] for doc in docs}
            for doc in docs:
                value = metrics.per_artist(doc,arm,"parent")["bass"]
                if value is not None:
                    groups[doc["item"]["root"]].append(value)
            intervals[label][arm] = confirmation.summarize(groups,p["seed"])
        coverage[label] = dict(songs=len(docs),frames=sum(v["song"]["frames"] for v in docs))
    criteria = {}
    for arm in model.RADII_DB:
        base = tables["transfer"][arm+"_vs_parent"]
        diff = tables["transfer"][arm+"_vs_teacher"]["bass"]
        dev = tables["development"][arm+"_vs_parent"]["bass"]
        def ge(k,t):
            return base[k]["mean"] is not None and base[k]["mean"] >= t
        ci = intervals["transfer"][arm]["ci975"]
        criteria[arm] = dict(bass=ge("bass",.10) and ci[0] is not None and ci[0]>0,
            retention=diff["mean"] is not None and diff["mean"]>=-.04,other=ge("other",0),
            four=ge("four_stems",0),solo=ge("solo",-.055),absent=ge("absent",-.055 if projection.BOUNDS_MUTE else -.10),
            development=dev["mean"] is not None and dev["mean"]>=0)
        if projection.BOUNDS_MUTE:
            matched = tables["transfer"][arm+"_vs_single_"+arm]["bass"]["mean"]
            criteria[arm]["matched_projection"] = matched is not None and matched>=-.02
    passed = {k:all(v.values()) for k,v in criteria.items()}
    save(out/"result.json",dict(plan_sha256=digest,endpoint_sha256=sha(end),fit_device=e["device"],files=files,
        coverage=coverage,panels=tables,intervals=intervals,criteria=criteria,qualified_arms=passed,qualifies=any(passed.values())))
    print("Projected Bass",passed,flush=True)


def main(*, projection=model):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("fit","replay","score","report"))
    cli.add_argument("--panel",choices=("development","transfer"))
    cli.add_argument("--plan",type=Path,required=True)
    cli.add_argument("--sha256",required=True)
    cli.add_argument("--output",type=Path,required=True)
    args = cli.parse_args()
    p = read(args.plan)
    if (sha(args.plan) != args.sha256 or p["schema"] != projection.SCHEMA or (args.stage=="score") != (args.panel is not None)
            or any(sha(f)!=v for f,v in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Changed projected Bass training plan, source or inputs")
    allowed(p)
    args.output.mkdir(parents=True,exist_ok=True)
    if args.stage=="report":
        report(p,args.sha256,args.output,projection=projection)
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("The registered training GPU is unavailable")
    configure(p["seed"],"cuda")
    if runtime("cuda")!=p["training_runtime"]:
        raise ValueError("Changed CUDA runtime")
    children = systems(p,"cuda")
    if args.stage=="score":
        assess(p,args.sha256,args.output,children,args.panel,projection=projection)
    else:
        with record_lock(args.output/"fit.lock"):
            fit(p,args.sha256,args.output,children,args.stage=="replay",projection=projection)


if __name__=="__main__":
    main()
