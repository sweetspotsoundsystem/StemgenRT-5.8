"""Score every fixed, final CUDA guide on disjoint passages and physical interventions."""
import argparse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch

from . import feasible_rhythm as net, feasible_rhythm_data as data, feasible_rhythm_training as fitting
from . import frozen_rhythm_evaluation as pilot, rhythm_measurements as score, rhythm_sum, rhythm_frozen
from . import pair_protection as protection, pair_protection_evaluation as proof
from .peer_readout_training import allowed, read, record_lock, save, sha

LENGTH = 153600
START, END = 65152, 153352


@dataclass(frozen=True)
class Study:
    heads: tuple[str, ...]
    protect: Callable
    deploy: Callable
    artists: int

    @property
    def arms(self):
        return (*self.heads, "teacher")

    @property
    def protected(self):
        return tuple("safe_"+k for k in self.arms)

    @property
    def predictions(self):
        return ("three", *("raw_"+k for k in self.arms), *self.protected)


DEFAULT = Study(net.ARMS, protection.protect, fitting.deploy, 104)
ARMS, PROTECTED, PREDICTIONS = DEFAULT.arms, DEFAULT.protected, DEFAULT.predictions
PADDING = -END % net.HOP
CERTIFICATES = 8*((END+PADDING)//net.HOP)


def details(err, reference):
    windows = score.one_second(err)
    active = reference > 2*rhythm_sum.SR*1.e-5
    energies = score.power(windows)
    sdr = (10.*torch.log10((reference+1.e-12)/(energies+1.e-12))).clamp(-60, 60)
    dx = err.diff(dim=-1)
    seam = score.power(dx[..., net.HOP-1::net.HOP])
    interior = score.power(dx) - seam
    win = torch.hann_window(rhythm_sum.SR, device=err.device, dtype=torch.float64)
    fft = torch.fft.rfft(windows[:, 1]*win)
    power = fft.abs().square().sum((1,2))
    bands = torch.stack([power[..., a:b].sum(1) for a,b in score.BANDS], 1) / (rhythm_sum.SR*win.square().sum())
    return torch.cat(((sdr*active).sum(-1), (energies*~active).sum(-1), seam, interior, bands), 1)


def candidates(mix, base, memory, heads, joint, *, study=DEFAULT):
    """Project only through the end of the scored passage, including its partial final hop."""
    x, basis = net.features(mix, base, memory), net.carriers(base)
    raw = {k:net.propose(mix,base,heads[k](x,basis)) for k in study.heads}
    raw["teacher"] = data.teacher_change(mix,base,joint)
    dry, anchor = mix[..., :END], base[..., :END]
    proposed = torch.cat([raw[k][..., :END] for k in study.arms])
    fixed = study.protect(dry.repeat(len(study.arms),1,1),anchor.repeat(len(study.arms),1,1,1),proposed)
    yield "three", anchor
    for key in study.arms:
        yield "raw_"+key, raw[key][..., :END]
    yield from zip(study.protected, fixed.split(len(mix),0), strict=True)


def certify(dry, before, after):
    # Zero padding only in the independent proof. It contributes zero energy to both bounds.
    if any(v.shape[-1]!=END for v in (dry,before,after)) or not torch.equal(before[..., -1],after[..., -1]):
        raise ArithmeticError("Incorrect terminal hop")
    return proof.certify(*(torch.nn.functional.pad(v,(0,PADDING)) for v in (dry,before,after)))


@torch.inference_mode()
def measure(peers, heads, cut, kind, *, study=DEFAULT):
    x, truth = score.intervention(cut, kind)
    wave = x[None].cuda()
    target = truth[None, ..., START:END].to("cuda", torch.float64)
    base, memory = data.features(peers, wave)
    joint = rhythm_frozen.stream_joint(peers["joint"],wave)
    record = dict(certificates={},input_sha256=pilot.signature(x), vocal_bypass=True, exact_residual=True, errors={},
                  mix_energy=score.power(wave[..., START:END]).item(),
                  target_energy=score.power(target)[0].tolist())
    if kind=="natural":
        reference = score.power(score.one_second(target))
        record.update(details={}, total_windows=2, active=(reference>2*rhythm_sum.SR*1.e-5).sum(-1)[0].tolist(),
                      parent_sha256=pilot.signature(base))
    for key, y in candidates(wave, base, memory, heads, joint, study=study):
        if key in study.protected:
            record["certificates"][key] = certify(wave[..., :END],base[..., :END],y)
        d, b, v, o = y.unbind(1)
        if (not torch.equal(v, base[:, 2, :, :END]) or not torch.isfinite(y).all()
                or not torch.equal(o, wave[..., :END]-((d+b)+v))):
            raise ArithmeticError("Broken intervention invariants")
        err = y[..., START:END].double()-target
        record["errors"][key] = score.power(err)[0].tolist()
        if kind=="natural":
            record["details"][key] = details(err, reference)[0].tolist()
    if set(record["errors"]) != set(study.predictions):
        raise ValueError("Incomplete model comparison")
    return record


def evaluate(p, digest, out, *, study=DEFAULT):
    rhythm_frozen.configure_gpu(p)
    peers = data.parent_models(p,include_joint=True)
    db = data.tracks(p)
    heads = study.deploy(p, digest, out, "cuda")
    for label, songs in p["held"].items():
        folder = out/label
        folder.mkdir(exist_ok=True)
        for i, item in enumerate(songs):
            allowed(p)
            path = folder/f"{i:03}.json"
            identity = dict(plan_sha256=digest, endpoint_sha256=sha(out/"endpoint.json"),
                            item=item, panel=label, device="cuda:0")
            if path.exists():
                check(pilot.recover(path, identity), study=study)
                continue
            cuts = rhythm_frozen.read_song(p, db, item, LENGTH)
            partial = path.with_suffix(".partial")
            records = pilot.recover(partial, identity) if partial.exists() else [{} for _ in cuts]
            for clip, row in zip(cuts, records, strict=True):
                for name in score.KINDS:
                    allowed(p)
                    if name in row:
                        x, _ = score.intervention(clip, name)
                        if pilot.signature(x) != row[name]["input_sha256"]:
                            raise ValueError("Changed recovered input")
                        continue
                    row[name] = measure(peers, heads, clip, name, study=study)
                    save(partial, identity | dict(cuts=records))
            check(records, study=study)
            partial.replace(path)
            print(label, i+1, flush=True)


def check(cuts, *, study=DEFAULT):
    if len(cuts)!=1 or set(cuts[0])!=set(score.KINDS):
        raise ValueError("Incomplete controls")
    for view in cuts[0].values():
        if (view["certificates"]!={k:CERTIFICATES for k in study.protected}
                or set(view["errors"])!=set(study.predictions)):
            raise ValueError("Incomplete per-hop proof or measurements")
    return pilot.pool(cuts)


def decision(tables, *, study=DEFAULT):
    ordinary = {k:all(score.screen(t[k]) for t in tables.values()) for k in study.predictions[1:]}
    guards = {k:all(t[k][v]["mean"] is not None and t[k][v]["worst"] >= -1.e-9
                    for t in tables.values() for v in score.KINDS[1:]) for k in study.predictions[1:]}
    leads = {}
    for name in study.heads:
        k = "safe_"+name
        leads[k] = ordinary[k] and guards[k] and all(
            t["safe_teacher"]["four_stems"]["mean"] is not None
            and t["safe_teacher"]["four_stems"]["mean"] > 0
            and t[k]["four_stems"]["mean"] >= .5*t["safe_teacher"]["four_stems"]["mean"]
            for t in tables.values())
    return ordinary,guards,leads


def collect(p, digest, out, *, study=DEFAULT):
    tables, files, panels = {}, {}, {}
    for label, songs in p["held"].items():
        observations = []
        for i, item in enumerate(songs):
            path = out/label/f"{i:03}.json"
            cuts = pilot.recover(path, dict(plan_sha256=digest, endpoint_sha256=sha(out/"endpoint.json"),
                                            item=item, panel=label, device="cuda:0"))
            observations.append(dict(item=item, views=check(cuts, study=study)))
            files[label+"/"+path.name] = sha(path)
        panels[label] = observations
        tables[label] = {k:score.compare(observations, k, "three") for k in study.predictions[1:]}
    if set(tables)!={"studio","commercial"} or len(files)!=study.artists:
        raise ValueError("Incomplete artist coverage")
    return tables, files, panels


def report(p, digest, out):
    tables, files, _ = collect(p,digest,out)
    ordinary,guards,leads = decision(tables)
    count = len(files)*len(PROTECTED)*len(score.KINDS)*CERTIFICATES
    save(out/"result.json", dict(plan_sha256=digest, endpoint_sha256=sha(out/"endpoint.json"), panels=tables,
                                files=files, ordinary_screen=ordinary, guards=guards, leads=leads,
                                certificates=count, optimizer_updates=p["optimizer_updates"], deployment_qualified=False))
    print("Protected guide screens", leads, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "score", "report"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    p = read(a.plan)
    fitting.check_plan(p, a.plan, a.sha256)
    with record_lock(a.output/"student.lock"):
        {"train":fitting.train, "score":evaluate, "report":report}[a.stage](p,a.sha256,a.output)


if __name__=="__main__":
    main()
