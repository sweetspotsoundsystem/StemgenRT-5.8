"""Train the native residual Vocals caller through its deployed per-hop projection."""
import argparse
from functools import partial
import os
from pathlib import Path
import sys

import torch

from . import bass_mask_pilot as paired, bounded_residual_vocals as bounds, checkpoint
from . import drum_conditioned_bass as cascade, fader_null, fader_training
from . import instrument_vocal_training as scoring, residual_vocal, residual_vocal_expert as expert
from . import source_consistency, stereo_wiener_training as study
from .bandwise_drum_blend import teacher_gain
from .joint_residual_training import check_track, read_audio
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, record_lock, save, sha
from .vocal_projection_gradient import NearestVocal
from .hopwise_solo_bass import _hops
from .vocal_symmetry_training import systems

RECIPE = paired.PairedHeadRecipe("projected-vocal-expert-v1", ("raw_objective", "projected_objective"),
                                 ("bounded_missing_vocals",))
CONTROL = "frozen_bounded_vocal"
STEPS, LR = expert.STEPS, expert.LR
parameters = expert.parameters
deploy = partial(expert.deploy, recipe=RECIPE, origin_key="projected_vocal_expert")
load_donor = partial(expert.load_donor, recipe=RECIPE, origin_key="projected_vocal_expert")


def strength(plan, device):
    ref = plan["bounded_control"]
    if sha(ref["plan"]) != ref["plan_sha256"]:
        raise ValueError("Changed bounded vocal calibration plan")
    earlier = read(ref["plan"])
    if any(earlier[k] != plan[k] for k in ("teacher", "peers")):
        raise ValueError("Frozen bounded donor uses different native specialists")
    weights = bounds.load_weights(earlier, ref["checkpoint"], ref["checkpoint_sha256"], ref["plan_sha256"], device)
    value = weights["nearest_waveform"].item()
    if value != plan["correction_gain"] or value != .7:
        raise ValueError("Changed frozen nearest-waveform strength")
    return value


def objective(wave, instruments, anchor, residual, vocal_target, other_target, predicted):
    def power(x):
        return x.double().square().mean((-2, -1))
    floor = (.001 * power(wave)).clamp_min(1e-10)
    other = wave - (instruments + predicted)
    vocal_ratio = power(predicted-vocal_target) / power(anchor-vocal_target).maximum(floor)
    other_ratio = power(other-other_target) / power(residual-other_target).maximum(floor)
    weights = floor.new_tensor([.4, .3, .3])
    return torch.dot(weights, vocal_ratio), torch.dot(weights, other_ratio)


def training_inputs(p, tracks, base, address, seen):
    allowed(p)
    device = next(base.parameters()).device
    if p["fit_device"] != "cuda" or device.type != "cuda" or torch.cuda.device_count() != 1:
        raise RuntimeError("Projected vocal fitting requires the registered CUDA device")
    track = tracks[address["id"]]
    check_track(track, address)
    media = read_audio(track, address["offset"], p | {"scored_samples": p["train_scored_samples"]}, seen)
    waves, target, background = expert.views(media, address["vocal_gain"], address["guard"])
    warm = p["warmup_samples"]
    drums, _, bass, vocal, residual = residual_vocal.base_signals(base, waves, device, p["teacher_gain"])
    audio_hash = checkpoint.state_sha256({"mixture": waves, "vocal_target": target, "other_target": background})
    anchor_hash = checkpoint.state_sha256({"vocal": vocal, "residual": residual})
    donor = residual.to(device)
    scored = [x[..., warm:].to(device) for x in (waves, drums+bass, vocal, residual, target, background)]
    return device, donor, scored, audio_hash, anchor_hash


def step(p, tracks, base, students, optimizers, address, seen):
    device, donor, scored, audio_hash, anchor_hash = training_inputs(p, tracks, base, address, seen)
    warm = p["warmup_samples"]
    mix, _, anchor = scored[:3]
    reports = {}
    for arm, student in students.items():
        opt = optimizers[arm]
        opt.zero_grad(set_to_none=True)
        extra = source_consistency.render_bass(student["vocals"], donor, warm)
        proposal = anchor+p["correction_gain"]*extra
        projected = NearestVocal.apply(mix, anchor, proposal)
        raw_v, raw_o = objective(*scored, proposal)
        proj_v, proj_o = objective(*scored, projected)
        raw, bounded = .5*(raw_v+raw_o), .5*(proj_v+proj_o)
        loss = bounded if arm == "projected_objective" else raw
        if loss.device != device or not torch.isfinite(loss):
            raise ArithmeticError("Invalid native vocal loss")
        loss.backward()
        trainable = tuple(parameters(student).values())
        if not trainable or any(w.device != device or w.grad is None or w.grad.device != device for w in trainable):
            raise RuntimeError("Missing CUDA vocal mask gradients")
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
        opt.step()
        if any(t.device != device for state in opt.state.values() for t in state.values()):
            raise RuntimeError("Native vocal optimizer left CUDA")
        with torch.no_grad():
            changed = (_hops(proposal) != _hops(projected)).any((1,3))
            maxima = bounds.bound_ratios(mix, anchor, projected).amax(0).tolist()
        reports[arm] = dict(supervised=raw.item(), null=bounded.item(), raw_vocal=raw_v.item(), raw_other=raw_o.item(),
                            projected_vocal=proj_v.item(), projected_other=proj_o.item(), loss=loss.item(),
                            gradient_norm=norm.item(), projected_hops=int(changed.sum()), total_hops=changed.numel(),
                            worst_vocal_ratios=maxima)
    return dict(address=address, training_device=str(device), audio_sha256=audio_hash,
                base_waveforms_sha256=anchor_hash, arms=reports)


@torch.inference_mode()
def waveforms(peers, donors, mix, device, bass_gain, gain):
    drums, first, bass, vocal, residual = residual_vocal.base_signals(peers, mix, device, bass_gain)
    results, certificates = {}, {}
    for arm, donor in donors.items():
        move = cascade.stream(donor, residual, device)
        output = torch.empty_like(vocal)
        maxima = torch.zeros((len(mix), 3, 2), dtype=torch.float64, device=device)
        for left in range(0, mix.shape[-1], cascade.BLOCK):
            sl = slice(left, left+cascade.BLOCK)
            m, v, x = (t[..., sl].to(device) for t in (mix, vocal, move))
            out = bounds.project(m, v, x, "nearest_waveform", gain)
            # The shared drum and bass waveforms contribute their actual zero-or-one energy ratios.
            if not certificates:
                d, b = (t[..., sl].to(device) for t in (drums, bass))
                maxima[:, 0] = torch.maximum(maxima[:, 0], bounds.bound_ratios(m, d, d))
                maxima[:, 1] = torch.maximum(maxima[:, 1], bounds.bound_ratios(m, b, b))
            maxima[:, 2] = torch.maximum(maxima[:, 2], bounds.bound_ratios(m, v, out))
            output[..., sl] = out.cpu()
        if certificates:
            maxima[:, :2] = next(iter(certificates.values()))[:, :2]
        results[arm], certificates[arm] = output, maxima
        del move
    return (drums, first, bass, vocal, {}), results, certificates


@torch.inference_mode()
def render(peers, donor, mix, device, bass_gain, gain):
    (d, _, b, _, _), outputs, _ = waveforms(peers, {"donor": donor}, mix, device, bass_gain, gain)
    v = outputs["donor"]
    return torch.stack((d, b, v, mix-((d+b)+v)), 1)


class ProjectedExpertSession(expert.ResidualExpertSession):
    origin_key = "projected_vocal_expert"
    arms = RECIPE.arms

    def __init__(self, base, base_info, donor, donor_info, plan_sha, checkpoint_sha, arm, weight):
        if weight != .7:
            raise ValueError("Unknown projected native vocal strength")
        self.strength = weight
        super().__init__(base, base_info, donor, donor_info, plan_sha, checkpoint_sha, arm, weight)

    def combine(self, base, delta, wave, valid):
        result = base.copy()
        if valid:
            mix = torch.from_numpy(wave[..., :valid])
            voice = torch.from_numpy(base[:, 2, ..., :valid])
            extra = torch.from_numpy(delta[:, 0, ..., :valid])
            prediction = bounds.project(mix, voice, extra, "nearest_waveform", self.strength)
            bounds.bound_ratios(mix, voice, prediction)
            result[:, 2, ..., :valid] = prediction.numpy()
        return result


def measure(peers, donors, m, truth, start, device, bass_gain, gain):
    leaves, output, cert = waveforms(peers, donors, m, device, bass_gain, gain)
    records = scoring.score_signals(leaves, m, truth, start, device, vocal_outputs=output)
    for i, row in enumerate(records):
        row.update(verified_hops=(m.shape[-1]+127)//128, bounds={a: v[i].tolist() for a, v in cert.items()})
    return records


def assess(p, digest, out, children, label, *, recipe=RECIPE, loader=load_donor, controls=None):
    peers = fader_null.peer_models(children)
    device = next(peers.parameters()).device
    end = read(out/"endpoint.json")
    donors = {a: loader(p, digest, peers, out/"paired.pt", end["checkpoint_sha256"], a) for a in recipe.arms}
    donors[CONTROL] = peers["vocals"]
    if controls is not None:
        donors.update(controls(p, peers))
    def evaluate(m, truth, start):
        return measure(peers, donors, m, truth, start, device, p["teacher_gain"], p["correction_gain"])
    scoring.score_panel(p, digest, out, children, label, device, evaluate, interventions=study.views, kinds=study.KINDS)


def report(p, digest, out):
    ep = out/"endpoint.json"
    end = read(ep)
    if end["plan_sha256"] != digest or sha(out/"paired.pt") != end["checkpoint_sha256"] or end["steps"] != STEPS:
        raise ValueError("Changed projected vocal endpoint")
    arms = (*RECIPE.arms, CONTROL)
    pairs = [(a,b) for a in arms for b in ("parent","teacher")]
    pairs += [(a, CONTROL) for a in RECIPE.arms] + [("projected_objective","raw_objective"),("teacher","parent")]
    panels, files, coverage, certificates = study.summarize_results(p, digest, out, arms, pairs)
    criteria = {}
    for a in RECIPE.arms:
        tab = panels["transfer"][a+"_vs_teacher"]
        frozen = panels["transfer"][a+"_vs_"+CONTROL]["vocals"]["mean"]
        dev = panels["development"][a+"_vs_teacher"]["vocals"]["mean"]
        def reaches(key, value):
            return tab[key]["mean"] is not None and tab[key]["mean"] >= value
        criteria[a] = dict(vocals=reaches("vocals", .030) and tab["vocals"]["ci975"][0] > 0, other=reaches("other", .025),
                           four=reaches("four_stems", .014), frozen_donor=frozen is not None and frozen >= .010,
                           development=dev is not None and dev >= 0, interventions=all(reaches(k,-.05) for k in study.KINDS[1:]),
                           drums_bass_exact=all(tab[k]["mean"] == 0 for k in ("drums","bass")), vocal_bounds=True)
    passed = {a: all(v.values()) for a,v in criteria.items()}
    save(out/"result.json", dict(plan_sha256=digest, endpoint_sha256=sha(ep), fit_device="cuda:0", files=files,
                                 panels=panels, coverage=coverage, certificates=certificates, criteria=criteria,
                                 qualified_arms=passed, qualifies=any(passed.values())))
    print("Held projected vocal comparison", passed, flush=True)


def main(protocol=None):
    protocol = sys.modules[__name__] if protocol is None else protocol
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("fit","replay","score","report","export"))
    ap.add_argument("--panel", choices=("development","transfer"))
    ap.add_argument("--arm", choices=protocol.RECIPE.arms)
    ap.add_argument("--onnx", type=Path)
    for key in ("plan", "output"):
        ap.add_argument("--"+key, required=True, type=Path)
    ap.add_argument("--sha256", required=True)
    a = ap.parse_args()
    p = read(a.plan)
    if (sha(a.plan)!=a.sha256 or p["schema"]!=protocol.RECIPE.schema or p["fit_device"]!="cuda" or p["lr"]!=LR
            or p["steps"]!=STEPS or len(p["schedule"])!=STEPS or p["schedule"]!=read(p["addresses"]["path"])["schedule"]
            or (p["warmup_samples"],p["train_scored_samples"])!=(88064,65536)
            or (a.panel is not None)!=(a.stage=="score") or (a.arm is not None)!=(a.stage=="export")
            or (a.onnx is not None)!=(a.stage=="export")
            or any(sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Changed projected vocal expert plan, inputs or stage")
    allowed(p)
    a.output.mkdir(exist_ok=True, parents=True)
    if a.stage=="report":
        protocol.report(p,a.sha256,a.output)
        return
    if a.stage=="export":
        from .band_export import export_fp32
        end=read(a.output/"endpoint.json")
        base=fader_null.peer_models(systems(p,"cpu"))
        child=protocol.load_donor(p,a.sha256,base,a.output/"paired.pt",end["checkpoint_sha256"],a.arm)
        meta=export_fp32(child,a.onnx)
        save(a.onnx.with_suffix(".json"),meta)
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("Registered vocal expert training GPU unavailable")
    configure(p["seed"],"cuda")
    if (runtime("cuda")!=p["training_runtime"] or p["teacher_gain"]!=teacher_gain(p,"cuda")
            or p["correction_gain"]!=strength(p,"cuda")):
        raise RuntimeError("Changed projected expert training runtime or frozen model")
    children=systems(p,"cuda")
    if a.stage=="score":
        protocol.assess(p,a.sha256,a.output,children,a.panel)
    else:
        with record_lock(a.output/"fit.lock"):
            fader_training.fit(p,a.sha256,a.output,children,STEPS,replay=a.stage=="replay",protocol=protocol)


if __name__=="__main__":
    main()
