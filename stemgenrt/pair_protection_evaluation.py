"""Score protected rhythm changes on aligned mixtures, isolated stems and missing stems."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from . import frozen_rhythm_evaluation as pilot, pair_protection as protection
from . import rhythm_frozen as frozen, rhythm_measurements as metrics, rhythm_sum as rule
from .peer_readout_training import allowed, read, record_lock, save, sha

SCHEMA = "paired-hop-protection-v2"
SEED = 2026121206
LENGTH = 220544
START = 88064
END = 220416
DIAGNOSTIC_END = START + 3*rule.SR
ARMS = ("sum", "average", "level")
BASES = ("three", "five")
CANDIDATES = (*ARMS, *("safe_"+k for k in ARMS))
KEYS = (*BASES, *(p+"_"+k for p in BASES for k in CANDIDATES))


def details(error, power):
    """Three common seconds for the separate active-window and artifact measurements."""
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


def certify(mix, before, after):
    """Recalculate the returned bounds independently with channels reduced separately."""
    def energy(x):
        frames = x.unflatten(-1,(-1,128))
        return frames.square().sum(-1).sum(-2)
    x = mix[:,None].double()
    a,b = before.double(),after.double()
    changed = (a != b).unflatten(-1, (-1,128)).any(-1).any(-2)
    # Independent reduction along samples, then channels, with a second,
    # strictly positive inset for each modified vector.
    for new, old in ((b,a),(b-x,a-x)):
        current, prior = energy(new), energy(old)
        if not ((current<=prior) & (~changed | (current<=prior*(1.-2.**-38)))).all():
            raise ArithmeticError("A returned hop exceeded a bound")
    if (not torch.equal(before[..., ::128],after[..., ::128])
            or not torch.equal(before[..., 127::128],after[..., 127::128])):
        raise ArithmeticError("A physical hop endpoint changed")
    return 8*(mix.size(-1)//128)


def proposals(mix, parent, joint):
    """Apply the same intersection projection to each frozen proposal independently."""
    own = parent[:,0] + parent[:,1]
    peer = joint[:,0] + joint[:,1]
    weights = rule.smooth_weights(parent)
    level = rule.match_level(own,peer,per_hop=True)
    direct = .5*(parent[:,:2] + joint[:,:2])
    raw = {
        "sum":rule.correct(mix,parent,own-peer,weights),
        "average":rule.pack(mix,direct[:,0],direct[:,1],parent[:,2]),
        "level":rule.correct(mix,parent,own-level,weights),
    }
    batch = len(mix)
    guarded = protection.protect(mix.repeat(3,1,1),parent.repeat(3,1,1,1),
                                 torch.cat([raw[k] for k in ARMS]),mode="intersection")
    result = dict(raw)
    for arm, candidate in zip(ARMS,guarded.split(batch,dim=0),strict=True):
        result["safe_"+arm] = candidate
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


def identity(item,digest,label):
    return dict(item=item,panel=label,plan_sha256=digest,device="cuda:0")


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
                elif error != control["error"][key]:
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


def report(p,digest,out):
    tables,files = {},{}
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
            leads[name] = replay[name] and all(metrics.screen(t[name]) and all(t[name][view]["mean"] is not None and
                              t[name][view]["worst"]>=-1.e-9 for view in metrics.KINDS[1:]) for t in tables.values())
    save(out/"result.json",dict(plan_sha256=digest,files=files,panels=tables,leads=leads,certificates=total,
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
            or [LENGTH,START,END]!=cfg["samples"] or tuple(cfg["proposals"])!=ARMS
            or [protection.HOP,protection.FADE,protection.RETREAT,protection.INWARD]!=cfg["protection"]
            or any(sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Unregistered protection settings")
    allowed(p)
    with record_lock(args.output/"projection.lock"):
        (score if args.stage=="score" else report)(p,args.sha256,args.output)


if __name__=="__main__":main()
