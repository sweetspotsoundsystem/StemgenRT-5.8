"""Compare a smooth hop adjustment with low-frequency transfers on longer offline blocks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from . import frozen_rhythm_evaluation as pilot, pair_protection as protection
from . import rhythm_frozen as frozen, rhythm_measurements as metrics, rhythm_sum as rule
from . import smooth_rhythm as smooth
from .pair_protection_evaluation import identity
from . import offline_rhythm as wide
from .peer_readout_training import allowed, read, record_lock, save, sha

SCHEMA = "offline-rhythm-bands-v1"
SEED = 2026121211
LENGTH = 262144
START = 65536
END = LENGTH
DIAGNOSTIC_END = START + 4*rule.SR
ARMS = ("short", "filtered", "linear", "stronger", "hybrid")
BASES = ("three", "five")
CANDIDATES = ("sum", *("safe_"+k for k in ARMS))
KEYS = (*BASES, *(p+"_"+k for p in BASES for k in CANDIDATES))


def details(error, power):
    """Four common seconds for the separate active-window and artifact measurements."""
    cut = error[..., :DIAGNOSTIC_END-START]
    windows = metrics.one_second(cut)
    energy = metrics.power(windows)
    active = power > 2*rule.SR*1.e-5
    sdr = (10.*torch.log10((power+1.e-12)/(energy+1.e-12))).clamp(-60,60)
    dx = cut.diff(dim=-1)
    edge = metrics.power(dx[..., rule.HOP-1::rule.HOP])
    interior = metrics.power(dx) - edge
    window = torch.hann_window(rule.SR,device=error.device,dtype=torch.float64)
    spectrum = torch.fft.rfft(windows[:,1] * window)
    sq = spectrum.abs().square().sum((1,2))
    bands = torch.stack([sq[...,a:b].sum(-1) for a,b in metrics.BANDS], 1)/(rule.SR*window.square().sum())
    return torch.cat(((sdr*active).sum(-1), (energy*~active).sum(-1), edge, interior, bands),1)


def certify(mix, before, after, key):
    """Recalculate the returned bounds independently with channels reduced separately."""
    width = 128 if key.endswith("_short") else wide.BLOCK
    if mix.size(-1)%width:
        raise ValueError("Comparison must contain complete blocks")
    def energy(x):
        frames = x.unflatten(-1,(-1,width))
        return frames.square().sum(-1).sum(-2)
    x = mix[:,None].double()
    a,b = before.double(),after.double()
    changed = (a != b).unflatten(-1, (-1,width)).any(-1).any(-2)
    # Independent reduction along samples, then channels, with a second,
    # strictly positive inset for each modified vector.
    for new, old in ((b,a),(b-x,a-x)):
        current, prior = energy(new), energy(old)
        if not ((current<=prior) & (~changed | (current<=prior*(1.-2.**-38)))).all():
            raise ArithmeticError("A returned hop exceeded a bound")
    if (not torch.equal(before[..., ::width],after[..., ::width])
            or not torch.equal(before[..., width-1::width],after[..., width-1::width])):
        raise ArithmeticError("A physical hop endpoint changed")
    return 8*(mix.size(-1)//width)


def proposals(mix, parent, joint):
    raw = wide.proposals(mix,parent,joint)
    short = smooth.protect(mix,parent,raw["linear"])
    signals = wide.protect(mix.repeat(4,1,1),parent.repeat(4,1,1,1),torch.cat(list(raw.values())))
    result = dict(sum=raw["filtered"],safe_short=short)
    result.update({"safe_"+k:s for k,s in zip(raw,signals.split(len(mix)),strict=True)})
    return result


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
        record.update(active=(power>2*rule.SR*1.e-5).sum(-1)[0].tolist(),total_windows=4,details={})
    for parent, base in zip(BASES,(three,five),strict=True):
        outputs = {parent:base}
        outputs.update({parent+"_"+k:v for k,v in proposals(mix,base,joint).items()})
        for name, signals in outputs.items():
            d,b,v,o = signals.unbind(1)
            if (not torch.isfinite(signals).all() or not torch.equal(v,base[:,2])
                    or not torch.equal(o,mix-((d+b)+v))):
                raise ArithmeticError("Broken residual, Vocal bypass or finite-signal invariant")
            if "_safe_" in name:
                record["certificates"][name] = certify(mix,base,signals,name)
            errors = signals[...,START:END].double()-target
            record["errors"][name] = metrics.power(errors)[0].tolist()
            if kind=="natural":
                record["details"][name] = details(errors,power)[0].tolist()
    if set(record["errors"])!=set(KEYS):
        raise ValueError("Incomplete proposal set")
    return record


def check(cuts):
    if len(cuts)!=1 or any(set(c)!=set(metrics.KINDS) for c in cuts):
        raise ValueError("Missing one or more physical measurements")
    for cut in cuts:
        for sample in cut.values():
            if sample["certificates"]!={k:8*(LENGTH//(128 if k.endswith("_short") else wide.BLOCK)) for k in KEYS if "_safe_" in k}:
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
                    record["certificates"][key] = certify(wave,base,y,key)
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
            cuts = pilot.recover(temp,key) if temp.exists() else [{}]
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
    reference = parent+"_safe_short"
    groups = [r["item"]["root"] for r in artists]
    effects = [metrics.gains(a,name,reference) for a in artists]
    contrast = {k:metrics.stats([e[k] for e in effects],groups) for k in ("bass_high","four_stems")}
    sums = [sum(a["views"]["natural"]["details"][k][18] for a in artists) for k in (parent,name)]
    import math
    return dict(against_short=contrast,pooled_high=10*math.log10(sums[0]/sums[1]) if min(sums)>0 else None)


def qualifies(table, extra, name, parent):
    row = table[name]
    gain = extra[name]["against_short"]["four_stems"]
    return (metrics.screen(row) and gain["n"]>=16 and gain["lower"] is not None and gain["lower"]>0
            and all(row[view]["mean"] is not None and row[view]["worst"]>=-1.e-9 for view in metrics.KINDS[1:])
            and all(row[k]["mean"] is not None and row[k]["mean"]>=floor
                    for k,floor in (("bass_high",-.10),("bass_mid",-.10),("bass_interior",-.10),("bass_low",0.))))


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
    if len(files)!=100 or set(tables)!={"studio","commercial"}:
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
            if arm!="short":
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
            or cfg["basis"]!=[wide.BLOCK,wide.BANDS,wide.HIGHEST] or [LENGTH,START,END]!=cfg["samples"] or tuple(cfg["proposals"])!=ARMS
            or [protection.HOP,protection.FADE,protection.RETREAT,protection.INWARD]!=cfg["protection"]
            or any(sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Unregistered protection settings")
    allowed(p)
    with record_lock(args.output/"projection.lock"):
        (score if args.stage=="score" else report)(p,args.sha256,args.output)


if __name__=="__main__":main()
