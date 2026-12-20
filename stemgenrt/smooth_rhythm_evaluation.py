"""Limit the frequency range of protected Bass changes while keeping the same physical controls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from . import frozen_rhythm_evaluation as pilot, pair_protection as protection
from . import rhythm_frozen as frozen, rhythm_measurements as metrics, rhythm_sum as rule
from . import smooth_rhythm as smooth
from .pair_protection_evaluation import certify, details, identity
from .peer_readout_training import allowed, read, record_lock, save, sha

SCHEMA = "smooth-rhythm-transfers-v1"
SEED = 2026121209
LENGTH = 196608
START = 64256
END = LENGTH
DIAGNOSTIC_END = START + 3*rule.SR
ARMS = ("standard", "drums", "smooth", "unfiltered", "hybrid")
BASES = ("three", "five")
CANDIDATES = ("sum", *("safe_"+k for k in ARMS))
KEYS = (*BASES, *(p+"_"+k for p in BASES for k in CANDIDATES))


def proposals(mix, parent, joint):
    """Use the same Drums proposal in every arm, varying only the Bass target and its subspace."""
    own = parent[:,0] + parent[:,1]
    peer = joint[:,0] + joint[:,1]
    weights = rule.smooth_weights(parent)
    raw = rule.correct(mix,parent,own-peer,weights)
    broadband = rule.correct(mix,parent,own-peer,weights,filtered=False)
    hybrid = rule.pack(mix,raw[:,0],.5*(parent[:,1]+joint[:,1]),parent[:,2])
    guarded = smooth.protect(mix.repeat(3,1,1),parent.repeat(3,1,1,1),
                             torch.cat([raw,broadband,hybrid]))
    a,b,c = guarded.split(len(mix),dim=0)
    drums = smooth.protect(mix,parent,raw,mode="none")
    if not torch.equal(drums[:,1],parent[:,1]):
        raise ArithmeticError("The Drums-only control altered Bass")
    return dict(sum=raw, safe_standard=protection.protect(mix,parent,raw),safe_drums=drums,
                safe_smooth=a,safe_unfiltered=b,safe_hybrid=c)


@torch.inference_mode()
def measure(engine, media, kind):
    wave, refs = metrics.intervention(media,kind)
    mix = wave[None].cuda()
    target = refs[None,...,START:END].to("cuda",torch.float64)
    three,five,joint = engine.render(mix)
    record = dict(input_sha256=pilot.signature(wave),vocal_bypass=True,exact_residual=True,
                  mix_energy=metrics.power(mix[...,START:END]).item(),
                  target_energy=metrics.power(target)[0].tolist(),certificates={},errors={})
    if kind=="natural":
        power = metrics.power(metrics.one_second(target[...,:DIAGNOSTIC_END-START]))
        record.update(active=(power>2*rule.SR*1.e-5).sum(-1)[0].tolist(),total_windows=3,details={})
    for parent, base in zip(BASES,(three,five),strict=True):
        outputs = {parent:base}
        outputs.update({parent+"_"+k:v for k,v in proposals(mix,base,joint).items()})
        for name, signals in outputs.items():
            d,b,v,o = signals.unbind(1)
            if (not torch.isfinite(signals).all() or not torch.equal(v,base[:,2])
                    or not torch.equal(o,mix-((d+b)+v))):
                raise ArithmeticError("Broken residual, Vocal bypass or finite-signal invariant")
            if "_safe_" in name:
                record["certificates"][name] = certify(mix,base,signals)
            errors = signals[...,START:END].double()-target
            record["errors"][name] = metrics.power(errors)[0].tolist()
            if kind=="natural":
                record["details"][name] = details(errors,power)[0].tolist()
    if set(record["errors"])!=set(KEYS):
        raise ValueError("Incomplete proposal set")
    return record


def check(cuts):
    if len(cuts)!=2 or any(set(c)!=set(metrics.KINDS) for c in cuts):
        raise ValueError("Missing one or more physical measurements")
    for cut in cuts:
        for sample in cut.values():
            if sample["certificates"]!={k:8*(LENGTH//128) for k in KEYS if "_safe_" in k}:
                raise ValueError("Incomplete per-hop proof")
    return pilot.pool(cuts)


def replay_stopped_case(engine,p,digest,out):
    """Replay two original passages with identical natural and isolated drum signals."""
    prior = p["stress"]
    path = out/"drum-replay.json"
    if path.exists():
        if read(path)["plan_sha256"] != digest:
            raise ValueError("Changed replay")
        return
    item = prior["item"]
    material = frozen.read_song(p,engine.tracks,item,metrics.LENGTH)
    clips = []
    for cut,control in zip(material,prior["signals"],strict=True):
        allowed(p)
        if not torch.equal(cut["mixture"],cut["drums"]) or pilot.signature(cut["mixture"])!=control["input_sha256"]:
            raise ValueError("Original natural input does not match its drum stem")
        wave = cut["mixture"][None].cuda()
        three,five,joint = engine.render(wave)
        if {k:pilot.signature(z) for k,z in zip((*BASES,"joint"),(three,five,joint))}!=control["controls_sha256"]:
            raise ArithmeticError("A parent waveform changed on the historical replay")
        ref = torch.stack([cut[k] for k in metrics.ROLES])[None].to("cuda",torch.float64)
        record = dict(input_sha256=control["input_sha256"],errors={},certificates={},energy=metrics.sum_energy(wave).item())
        for name,base in zip(BASES,(three,five),strict=True):
            values = proposals(wave,base,joint)
            for key,y in [(name,base),*((name+"_"+k,v) for k,v in values.items())]:
                error = metrics.sum_energy(y.double()-ref)[0,0].item()
                record["errors"][key] = error
                if "_safe_" in key:
                    record["certificates"][key] = certify(wave,base,y)
                if key in control["error"] and error != control["error"][key]:
                    raise ArithmeticError("The historical stress case did not reproduce")
        clips.append(record)
    save(path,dict(plan_sha256=digest,device="cuda:0",clips=clips))


def score(p, digest, out):
    frozen.configure_gpu(p)
    engine = frozen.Frozen(p)
    replay_stopped_case(engine,p,digest,out)
    tasks = []
    for label, artists in p["held"].items():
        folder = out/label
        folder.mkdir(exist_ok=True)
        for i,item in enumerate(artists):
            path = folder/f"{i:03}.json"
            key = identity(item,digest,label)
            if path.exists():
                check(pilot.recover(path,key))
            else:
                tasks.append((path,key))
    if not tasks:
        return
    def load(i):
        allowed(p)
        return frozen.read_song(p,engine.tracks,tasks[i][1]["item"],LENGTH)
    with ThreadPoolExecutor(max_workers=1) as decoder:
        waiting = decoder.submit(load,0)
        for i,(path,key) in enumerate(tasks):
            allowed(p)
            material = waiting.result()
            if i+1<len(tasks):
                waiting = decoder.submit(load,i+1)
            temp = path.with_suffix(".partial")
            cuts = pilot.recover(temp,key) if temp.exists() else [{},{}]
            for clip,row in zip(material,cuts,strict=True):
                for view in metrics.KINDS:
                    allowed(p)
                    if view in row:
                        if row[view]["input_sha256"]!=pilot.signature(metrics.intervention(clip,view)[0]):
                            raise ValueError("Changed recovered recording")
                        continue
                    row[view] = measure(engine,clip,view)
                    save(temp,key | dict(cuts=cuts))
            check(cuts)
            temp.replace(path)
            print(key["panel"],int(path.stem)+1,flush=True)


def diagnostics(artists, name, parent):
    """Separate pooled high-band error from the mean of the artist-level ratios."""
    reference = parent+"_safe_standard"
    groups = [r["item"]["root"] for r in artists]
    effects = [metrics.gains(a,name,reference) for a in artists]
    contrast = {k:metrics.stats([e[k] for e in effects],groups) for k in ("bass_high","four_stems")}
    sums = [sum(a["views"]["natural"]["details"][k][18] for a in artists) for k in (parent,name)]
    import math
    return dict(against_standard=contrast,pooled_high=10*math.log10(sums[0]/sums[1]) if min(sums)>0 else None)


def qualifies(table, extra, name, parent):
    row = table[name]
    baseline = table[parent+"_safe_standard"]["four_stems"]["mean"]
    band = extra[name]["against_standard"]["bass_high"]
    return (metrics.screen(row) and baseline is not None and row["four_stems"]["mean"]>=.75*baseline
            and all(row[view]["mean"] is not None and row[view]["worst"]>=-1.e-9 for view in metrics.KINDS[1:])
            and all(row[k]["mean"] is not None and row[k]["mean"]>=floor
                    for k,floor in (("bass_high",-.10),("bass_interior",-.10),("bass_low",0.)))
            and band["n"]>=16 and band["lower"] is not None and band["lower"]>0)


def report(p,digest,out):
    tables,files,extra = {},{},{}
    total = 0
    for domain, panel in p["held"].items():
        artists = []
        for i,item in enumerate(panel):
            path = out/domain/f"{i:03}.json"
            cuts = pilot.recover(path,identity(item,digest,domain))
            artists.append(dict(item=item,views=check(cuts)))
            total += sum(sum(sample["certificates"].values()) for cut in cuts for sample in cut.values())
            files[domain+"/"+path.name] = sha(path)
        tables[domain] = {b+"_"+k:metrics.compare(artists,b+"_"+k,b)
                          for b in BASES for k in CANDIDATES}
        extra[domain] = {b+"_"+k:diagnostics(artists,b+"_"+k,b) for b in BASES for k in CANDIDATES}
    if len(files)!=101 or set(tables)!={"studio","commercial"}:
        raise ValueError("Incomplete panel")
    stress = read(out/"drum-replay.json")
    if stress["plan_sha256"]!=digest or len(stress["clips"])!=2:
        raise ValueError("Missing original drum stress case")
    leads = {}
    replay = {}
    for b in BASES:
        for arm in ARMS:
            name = b+"_safe_"+arm
            old,new = (sum(row["errors"][k] for row in stress["clips"]) for k in (b,name))
            replay[name] = new<=old
            if arm not in ("standard","drums"):
                leads[name] = replay[name] and all(qualifies(tables[d],extra[d],name,b) for d in tables)
    save(out/"result.json",dict(plan_sha256=digest,files=files,panels=tables,diagnostics=extra,leads=leads,certificates=total,
                               replay_pass=replay,stress_sha256=sha(out/"drum-replay.json"),
                               optimizer_updates=0,deployment_qualified=False))
    print("Protected comparisons",leads,flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("score","report"))
    cli.add_argument("--plan",type=Path,required=True)
    cli.add_argument("--sha256",required=True)
    cli.add_argument("--output",type=Path,required=True)
    args = cli.parse_args()
    p = read(args.plan)
    cfg = p["objective"]
    if (sha(args.plan)!=args.sha256 or p["schema"]!=SCHEMA or p["seed"]!=SEED or p["fit_device"] is not None
            or p["score_device"]!="cuda" or p["optimizer_updates"] or p["batch_size"]!=1
            or cfg["basis_columns"]!=smooth.BANDS or [LENGTH,START,END]!=cfg["samples"] or tuple(cfg["proposals"])!=ARMS
            or [protection.HOP,protection.FADE,protection.RETREAT,protection.INWARD]!=cfg["protection"]
            or any(sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Unregistered protection settings")
    allowed(p)
    with record_lock(args.output/"projection.lock"):
        (score if args.stage=="score" else report)(p,args.sha256,args.output)


if __name__=="__main__":main()
