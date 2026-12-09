"""Adapt a separate native vocal specialist to the vocal error left in residual Other."""
import argparse
import copy
import os
from pathlib import Path
import sys

import torch

from . import bass_mask_pilot as paired, checkpoint, drum_conditioned_bass as cascade, fader_null
from . import fader_training, instrument_vocal_training as scoring, residual_mining, residual_vocal
from . import residual_vocal_training as prior, source_consistency
from .bandwise_drum_blend import teacher_gain
from .joint_residual_training import check_track, read_audio
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, record_lock, save, sha
from .vocal_symmetry_training import systems

RECIPE = paired.PairedHeadRecipe("residual-vocal-expert-v1", ("reference", "fader_difference"), ("missing_vocals",))
STEPS, LR = 1024, 1e-4


def parameters(peers):
    selected = fader_training.parameters(peers)
    return {k: v for k, v in selected.items() if k.startswith("vocals.backbone.mask_heads.")}


def views(media, gain, guard):
    if gain not in (.25, .5, 1.5, 2.) or guard not in ("vocal_solo", "vocal_absent"):
        raise ValueError("Unknown vocal fader or intervention")
    mix, voice, other = (media[k] for k in ("mixture", "vocals", "other"))
    solo = guard == "vocal_solo"
    waves = torch.stack((mix, mix+(gain-1)*voice, voice if solo else mix-voice))
    scale = (.95 / waves.abs().amax().clamp_min(1e-12)).clamp_max(1.)
    target = torch.stack((voice, gain*voice, voice if solo else torch.zeros_like(voice)))
    background = torch.stack((other, other, torch.zeros_like(other) if solo else other))
    return scale*waves, scale*target, scale*background


def losses(wave, instruments, base_vocal, residual, target, other, extra, gain):
    power = lambda x: x.double().square().mean((-2, -1))
    floor = (.001*power(wave)).clamp_min(1e-10)
    predicted = base_vocal + gain*extra
    background = wave - (instruments + predicted)
    vocal_ratio = power(predicted-target) / power(base_vocal-target).maximum(floor)
    other_ratio = power(background-other) / power(residual-other).maximum(floor)
    fractions = floor.new_tensor([.4, .3, .3])
    vocal_loss, other_loss = (torch.dot(fractions, x) for x in (vocal_ratio, other_ratio))
    target_change = target[1]-target[0]
    original_error = (base_vocal[1]-base_vocal[0])-target_change
    error = (predicted[1]-predicted[0])-target_change
    difference = power(error) / power(original_error).maximum(torch.maximum(floor[0], floor[1]))
    return vocal_loss, other_loss, difference


def step(p, tracks, base, students, optimizers, address, seen):
    allowed(p)
    device = next(base.parameters()).device
    if p["fit_device"] != "cuda" or device.type != "cuda" or torch.cuda.device_count() != 1:
        raise RuntimeError("Residual vocal expert updates require the registered CUDA GPU")
    track = tracks[address["id"]]
    check_track(track, address)
    crop = p | {"scored_samples": p["train_scored_samples"]}
    media = read_audio(track, address["offset"], crop, seen)
    waves, target, background = views(media, address["vocal_gain"], address["guard"])
    warm = p["warmup_samples"]
    drums, _, bass, vocal, residual = residual_vocal.base_signals(base, waves, device, p["teacher_gain"])
    audio_sha = checkpoint.state_sha256({"mixture": waves, "vocal_target": target, "other_target": background})
    parent_sha = checkpoint.state_sha256({"vocal": vocal, "residual": residual})
    donor = residual.to(device)
    scored = [x[..., warm:].to(device) for x in (waves, drums + bass, vocal, residual, target, background)]
    reports = {}
    for arm, student in students.items():
        opt = optimizers[arm]
        opt.zero_grad(set_to_none=True)
        extra = source_consistency.render_bass(student["vocals"], donor, warm)
        vocal_loss, other_loss, difference = losses(*scored, extra, p["correction_gain"])
        supervised = .5*(vocal_loss + other_loss)
        loss = .75*supervised + .25*difference if arm == "fader_difference" else supervised
        if loss.device != device or not torch.isfinite(loss):
            raise ArithmeticError("Invalid CUDA vocal residual objective")
        loss.backward()
        trainable = tuple(parameters(student).values())
        if not trainable or any(v.grad is None or v.grad.device != device for v in trainable):
            raise RuntimeError("Missing CUDA vocal mask gradients")
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
        opt.step()
        if any(t.device != device for state in opt.state.values() for t in state.values()):
            raise RuntimeError("Residual expert Adam state left CUDA")
        reports[arm] = dict(supervised=supervised.item(), null=difference.item(), vocal=vocal_loss.item(),
                            other=other_loss.item(), loss=loss.item(), gradient_norm=float(norm))
    return dict(address=address, training_device=str(device), audio_sha256=audio_sha,
                base_waveforms_sha256=parent_sha, arms=reports)


def deploy(peers, path, digest, arm, *, recipe=RECIPE, origin_key="residual_vocal_expert", learning_rate=LR, parameter_selector=parameters, expected_steps=STEPS):
    if arm not in recipe.arms or sha(path) != digest:
        raise ValueError("Changed trained vocal expert checkpoint or arm")
    payload = paired.validated_payload(torch.load(path, map_location="cpu", weights_only=True),
                                       recipe=recipe, learning_rate=learning_rate)
    hashes = {k: checkpoint.state_sha256(m.state_dict()) for k, m in peers.items()}
    if (payload["step"] != expected_steps or payload["steps"] != expected_steps or len(payload["rng"]["cuda"]) != 1
            or any(x["training_device"] != "cuda:0" for x in payload["history"])
            or payload["base_state_sha256"] != checkpoint.state_sha256(peers.state_dict()) or payload["parents"] != hashes):
        raise ValueError("Incomplete vocal expert fit or different native parents")
    adapted = copy.deepcopy(peers).eval().requires_grad_(False)
    paired.apply_heads(adapted, payload["arms"][arm]["parameters"], parameters=parameter_selector)
    vocal = adapted["vocals"]
    previous = vocal.provenance["training_updates"]
    vocal.provenance.update(parent_training_updates=previous, training_updates=previous+expected_steps)
    vocal.provenance[origin_key] = dict(arm=arm, checkpoint_sha256=digest, plan_sha256=payload["plan_sha256"],
                                        parents=hashes, steps=expected_steps)
    return adapted


def load_donor(p, plan_sha, peers, path, digest, arm, *, recipe=RECIPE, origin_key="residual_vocal_expert"):
    if p["schema"] != recipe.schema or sha(path) != digest:
        raise ValueError("Changed vocal expert deployment plan or checkpoint")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["plan_sha256"] != plan_sha or payload["parents"] != p["peers"] or [v["address"] for v in payload["history"]] != p["schedule"]:
        raise ValueError("Vocal expert checkpoint differs from its registered training")
    return deploy(peers, path, digest, arm, recipe=recipe, origin_key=origin_key)["vocals"]


@torch.inference_mode()
def signals(peers, donors, mix, device, bass_gain):
    drums, first, bass, vocals, residual = residual_vocal.base_signals(peers, mix, device, bass_gain)
    moves = {a: cascade.stream(child, residual, device) for a, child in donors.items()}
    return drums, first, bass, vocals, moves


@torch.inference_mode()
def render(peers, donor, mix, device, bass_gain, correction_gain):
    d, _, b, v, moves = signals(peers, {"expert": donor}, mix, device, bass_gain)
    vocal = v + correction_gain*moves["expert"]
    return torch.stack((d, b, vocal, mix-((d+b)+vocal)), 1)


class ResidualExpertSession(residual_mining.ResidualMiningSession):
    """Use the original two-pass cascade with a separately trained four-state vocal graph."""
    origin_key = "residual_vocal_expert"
    arms = RECIPE.arms
    count_key = "steps"
    expected_count = STEPS

    def __init__(self, base, base_info, expert, expert_info, plan_sha, checkpoint_sha, arm, weight):
        origin = expert_info.get("provenance", {}).get(self.origin_key, {})
        architecture = expert_info.get("architecture", {})
        interface = expert_info["interface"]
        if (arm not in self.arms or origin.get("arm") != arm or origin.get("plan_sha256") != plan_sha
                or origin.get("checkpoint_sha256") != checkpoint_sha or origin.get(self.count_key) != self.expected_count
                or origin.get("parents") != base_info.get("child_weight_sha256")
                or architecture.get("source_order") != ["vocals"] or architecture.get("graph_alignment_samples") != 128
                or interface["input_names"] != [v.name for v in expert.get_inputs()]
                or interface["output_names"] != [v.name for v in expert.get_outputs()]
                or len(interface["input_names"]) != 5 or interface["output_shapes"][0] != [1,1,2,128]):
            raise ValueError("Mismatched residual vocal expert, recorded training or graph interface")
        contract = dict(graph_alignment_samples=128, sample_rate=architecture["sample_rate"],
                        hop_samples=architecture["hop_samples"], child_weight_sha256=origin["parents"], interface=interface)
        super().__init__(base, base_info, expert, contract, "raw", [0, 0, weight])

    def combine(self, base, delta, wave, valid):
        result = base.copy()
        result[:, 2] += self.weights[2]*delta[:, 0]
        return result


def assess(p, digest, out, children, label):
    base = fader_null.peer_models(children)
    device = next(base.parameters()).device
    end = read(out/"endpoint.json")
    donors = {a: load_donor(p, digest, base, out/"paired.pt", end["checkpoint_sha256"], a) for a in RECIPE.arms}
    donors[residual_vocal.CONTROL] = base["vocals"]
    weights = {a: torch.tensor(p["correction_gain"], dtype=torch.float64, device=device) for a in donors}
    def evaluate(m, r, s):
        leaves = signals(base, donors, m, device, p["teacher_gain"])
        return scoring.score_signals(leaves, m, r, s, device, weights)
    scoring.score_panel(p, digest, out, children, label, device, evaluate)


def report(p, digest, out):
    end = read(out/"endpoint.json")
    if end["plan_sha256"] != digest or end["checkpoint_sha256"] != sha(out/"paired.pt") or end["steps"] != STEPS:
        raise ValueError("Changed trained expert endpoint")
    arms = (*RECIPE.arms, residual_vocal.CONTROL)
    pairs = [(a,b) for a in arms for b in ("parent","teacher")]
    pairs += [(a,residual_vocal.CONTROL) for a in RECIPE.arms] + [("fader_difference","reference"),("teacher","parent")]
    files, panels, coverage = prior.summarize_results(p, digest, out, arms, pairs)
    criteria = {}
    for arm in RECIPE.arms:
        tab = panels["transfer"][arm+"_vs_teacher"]
        def meets(key, value):
            return tab[key]["mean"] is not None and tab[key]["mean"] >= value
        dev = panels["development"][arm+"_vs_teacher"]["vocals"]["mean"]
        frozen = panels["transfer"][arm+"_vs_"+residual_vocal.CONTROL]["vocals"]["mean"]
        criteria[arm] = dict(vocals=meets("vocals",.060) and tab["vocals"]["ci975"][0] > 0, other=meets("other",.035),
                             four=meets("four_stems",.020), solo=meets("vocal_solo",-.10), muted=meets("vocal_absent",-.10),
                             versus_frozen=frozen is not None and frozen>=.020, development=dev is not None and dev>=-.01,
                             frozen_drums_and_bass=True)
    passed = {a: all(v.values()) for a,v in criteria.items()}
    save(out/"result.json", dict(plan_sha256=digest, endpoint_sha256=sha(out/"endpoint.json"), fit_device="cuda:0",
                                 files=files, panels=panels, coverage=coverage, criteria=criteria, qualified_arms=passed,
                                 qualifies=any(passed.values())))
    print("Held residual vocal expert comparison", passed, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("fit","replay","score","report","export"))
    ap.add_argument("--panel", choices=("development","transfer"))
    ap.add_argument("--arm", choices=RECIPE.arms)
    ap.add_argument("--onnx", type=Path)
    for key in ("plan", "output"):
        ap.add_argument("--"+key, required=True, type=Path)
    ap.add_argument("--sha256", required=True)
    a = ap.parse_args()
    p = read(a.plan)
    if (sha(a.plan)!=a.sha256 or p["schema"]!=RECIPE.schema or p["fit_device"]!="cuda" or p["lr"]!=LR
            or p["steps"]!=STEPS or len(p["schedule"])!=STEPS or p["schedule"]!=read(p["addresses"]["path"])["schedule"]
            or (p["warmup_samples"],p["train_scored_samples"])!=(88064,65536)
            or (a.panel is not None)!=(a.stage=="score") or (a.arm is not None)!=(a.stage=="export")
            or (a.onnx is not None)!=(a.stage=="export")
            or any(sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Changed residual vocal expert plan, inputs or stage")
    allowed(p)
    a.output.mkdir(exist_ok=True, parents=True)
    if a.stage=="report":
        report(p,a.sha256,a.output)
        return
    if a.stage=="export":
        from .band_export import export_fp32
        end=read(a.output/"endpoint.json")
        base=fader_null.peer_models(systems(p,"cpu"))
        child=load_donor(p,a.sha256,base,a.output/"paired.pt",end["checkpoint_sha256"],a.arm)
        meta=export_fp32(child,a.onnx)
        save(a.onnx.with_suffix(".json"),meta)
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("Registered vocal expert training GPU unavailable")
    configure(p["seed"],"cuda")
    if (runtime("cuda")!=p["training_runtime"] or p["teacher_gain"]!=teacher_gain(p,"cuda")
            or p["correction_gain"]!=residual_vocal.frozen_gain(p,"cuda").item()):
        raise RuntimeError("Changed expert training runtime or frozen model")
    children=systems(p,"cuda")
    if a.stage=="score":
        assess(p,a.sha256,a.output,children,a.panel)
    else:
        with record_lock(a.output/"fit.lock"):
            fader_training.fit(p,a.sha256,a.output,children,STEPS,replay=a.stage=="replay",protocol=sys.modules[__name__])


if __name__=="__main__":
    main()
