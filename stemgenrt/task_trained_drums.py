"""Fit native Drums output heads through the frozen second Bass pass."""
import argparse
import copy
from contextlib import contextmanager
from pathlib import Path
import os
import sys

import torch
from torch.nn import functional as F

from . import bass_mask_pilot as paired, bass_vocal_training as recovery, checkpoint
from . import drum_conditioned_bass as cascade, fader_null, fader_training, source_consistency
from .bandwise_drum_blend import teacher_gain
from .joint_residual_training import check_track, read_audio
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, record_lock, sha
from .vocal_symmetry_training import systems

RECIPE = paired.PairedHeadRecipe("task-trained-drum-conditioning-v1", ("reference", "cascade"), ("drum_conditioning",))
STEPS, LR = 256, 3e-5
GUARDS = ("bass_solo", "bass_absent", "drum_solo", "drum_absent")
PREFIXES = ("drums.backbone.mask_heads.", "drums.waveform_decode.")


def parameters(peers):
    validated = fader_training.parameters(peers)
    return {name: value for name, value in validated.items() if name.startswith(PREFIXES)}


def schedule(addresses):
    return [row | {"guard": GUARDS[i % len(GUARDS)]} for i, row in enumerate(addresses)]


def views(media, guard, warm, count):
    """Use one real mix and one labelled solo or mute from the same source files."""
    if guard not in GUARDS or count <= 0 or count % cascade.HOP or warm <= 0 or warm % cascade.HOP:
        raise ValueError("Invalid conditioning view or physical crop")
    source = "bass" if guard.startswith("bass") else "drums"
    cut = slice(0, warm + count)
    mix = media["mixture"][..., cut]
    target = media[source][..., cut]
    if mix.shape[-1] != warm + count:
        raise ValueError("Incomplete physical conditioning crop")
    solo = guard.endswith("solo")
    waves = torch.stack((mix, target if solo else mix - target))
    refs = {}
    for name in ("drums", "bass", "other"):
        original = media[name][..., warm:warm + count]
        aux = original if (name == source) == solo else torch.zeros_like(original)
        refs[name] = torch.stack((original, aux))
    return waves, refs


def aligned_output(child, waves, warm):
    """Detach warm-up state and retain the full, physically aligned conditioning signal."""
    with torch.no_grad():
        prefix = child.render(waves[..., :warm])
    tail = child.render(F.pad(waves[..., warm:], (0, cascade.HOP)), prefix.state)
    join = lambda a, b: torch.cat((a[..., cascade.HOP:], b), -1)
    if not torch.equal(join(prefix.delayed_mixture, tail.delayed_mixture), waves):
        raise ArithmeticError("The donor and mixture lost physical alignment")
    return join(prefix.deployed[:, 0], tail.deployed[:, 0])


@contextmanager
def input_gradient(child):
    """Reserve cuDNN backward state in the frozen, dropout-free Bass recurrent layers."""
    layers = [(module, module.training) for module in child.modules() if isinstance(module, torch.nn.GRU)]
    if not layers or any(module.dropout != 0 for module, _ in layers):
        raise ValueError("Downstream supervision requires the dropout-free native GRUs")
    try:
        for module, _ in layers:
            module.train(True)
        yield
    finally:
        for module, original in layers:
            module.train(original)


def power(wave):
    return wave.double().square().mean((-2, -1))


def weighted(views_):
    ordinary, guard = views_.unbind()
    return .8 * ordinary + .2 * guard


def loss_terms(prediction, original, truth, mixture):
    floor = (.001 * power(mixture)).clamp_min(1e-10)
    def error(name):
        baseline = power(original[name].double() - truth[name].double()).maximum(floor)
        return weighted(power(prediction[name].double() - truth[name].double()) / baseline)
    drift_scale = (.01 * power(mixture)).clamp_min(1e-10)
    drift = weighted(power(prediction["drums"].double() - original["drums"].double()) / drift_scale)
    return error("drums"), error("bass"), error("other"), drift


def scored_outputs(donor, waves, bass, vocals, gate, child, gain, warm):
    conditioned = source_consistency.render_bass(child, waves - donor, warm)
    refined = bass + gain * (gate * (conditioned - bass))
    drums = donor[..., warm:]
    return dict(drums=drums, bass=refined, other=waves[..., warm:] - ((drums + refined) + vocals))


def step(p, tracks, base, students, optimizers, address, seen):
    allowed(p)
    device = next(base.parameters()).device
    if device.type != "cuda" or p["fit_device"] != "cuda" or torch.cuda.device_count() != 1:
        raise RuntimeError("Drums conditioning updates require the registered GPU")
    track = tracks[address["id"]]
    check_track(track, address)
    warm = p["warmup_samples"]
    media = read_audio(track, address["offset"], p, seen)
    waves, refs = views(media, address["guard"], warm, p["train_scored_samples"])
    audio_sha = checkpoint.state_sha256(dict(waves=waves, **refs))
    waves = waves.to(device)
    truth = {k: value.to(device) for k, value in refs.items()}
    child = base["bass"]
    with torch.no_grad():
        first = aligned_output(child, waves, warm)
        bass = first[..., warm:]
        vocals = source_consistency.render_bass(base["vocals"], waves, warm)
        gate = cascade.activity(waves, first, device)[:, None, warm:].to(device)
        old = aligned_output(base["drums"], waves, warm)
        original = scored_outputs(old, waves, bass, vocals, gate, child, p["teacher_gain"], warm)
    reports = {}
    for arm, model in students.items():
        optimizer = optimizers[arm]
        optimizer.zero_grad(set_to_none=True)
        donor = aligned_output(model["drums"], waves, warm)
        with input_gradient(child):
            prediction = scored_outputs(donor, waves, bass, vocals, gate, child, p["teacher_gain"], warm)
        direct, bass_loss, other_loss, drift = loss_terms(prediction, original, truth, waves[..., warm:])
        downstream = .75 * bass_loss + .25 * other_loss
        loss = (direct if arm == "reference" else .35 * direct + .65 * downstream) + .05 * drift
        if loss.device != device or not torch.isfinite(loss):
            raise ArithmeticError("Invalid GPU conditioning objective")
        extra = {}
        if arm == "cascade" and address == p["schedule"][0]:
            derivative, = torch.autograd.grad(bass_loss, donor, retain_graph=True)
            size = derivative.double().norm()
            if not torch.isfinite(size) or size <= 0:
                raise ArithmeticError("Bass loss did not reach the Drums estimate")
            extra["bass_to_drums_gradient_norm"] = float(size)
        loss.backward()
        weights = tuple(parameters(model).values())
        if any(w.device != device or w.grad is None or w.grad.device != device for w in weights):
            raise RuntimeError("Missing native Drums decoder gradients on CUDA")
        norm = torch.nn.utils.clip_grad_norm_(weights, 1., error_if_nonfinite=True)
        optimizer.step()
        if any(t.device != device for slot in optimizer.state.values() for t in slot.values()):
            raise RuntimeError("Drums optimizer state left CUDA")
        reports[arm] = dict(supervised=float(direct.detach()), null=float(downstream.detach()),
                            bass=float(bass_loss.detach()), other=float(other_loss.detach()), drift=float(drift.detach()),
                            loss=float(loss.detach()), gradient_norm=float(norm), **extra)
        del prediction, donor, loss, direct, downstream, bass_loss, other_loss, drift
    return dict(address=address, training_device=str(device), audio_sha256=audio_sha, arms=reports)


def deploy(peers, path, digest, arm):
    if arm not in RECIPE.arms or sha(path) != digest:
        raise ValueError("Unexpected native Drums arm or checkpoint")
    payload = paired.validated_payload(torch.load(path, map_location="cpu", weights_only=True), recipe=RECIPE, learning_rate=LR)
    hashes = {k: checkpoint.state_sha256(v.state_dict()) for k, v in peers.items()}
    if (payload["step"] != STEPS or payload["steps"] != STEPS or len(payload["rng"]["cuda"]) != 1
            or any(row["training_device"] != "cuda:0" for row in payload["history"])
            or payload["base_state_sha256"] != checkpoint.state_sha256(peers.state_dict()) or payload["parents"] != hashes):
        raise ValueError("Require the original specialists and two completed CUDA fits")
    model = copy.deepcopy(peers).eval().requires_grad_(False)
    paired.apply_heads(model, payload["arms"][arm]["parameters"], parameters=parameters)
    drum = model["drums"]
    previous = drum.provenance["training_updates"]
    drum.provenance.update(parent_training_updates=previous, training_updates=previous + STEPS,
                           task_trained_drums=dict(arm=arm, plan_sha256=payload["plan_sha256"], checkpoint_sha256=digest))
    return model


def load_deployed(p, plan_sha, peers, path, digest, arm):
    if sha(path) != digest:
        raise ValueError("Changed native Drums checkpoint")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["plan_sha256"] != plan_sha or payload["parents"] != p["peers"]:
        raise ValueError("Drums checkpoint differs from its training plan")
    return deploy(peers, path, digest, arm)


def main():
    from . import task_trained_drum_evaluation as evaluation
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("fit", "replay", "score", "report", "export"))
    for name in ("plan", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--panel", choices=("development", "transfer"))
    cli.add_argument("--arm", choices=RECIPE.arms)
    cli.add_argument("--onnx", type=Path)
    a = cli.parse_args()
    p = read(a.plan)
    if (sha(a.plan) != a.sha256 or p["schema"] != RECIPE.schema or p["fit_device"] != "cuda"
            or p["lr"] != LR or p["steps"] != STEPS or p["train_scored_samples"] != 65536
            or p["schedule"] != schedule(read(p["addresses"]["path"])["schedule"]) or len(p["schedule"]) != STEPS
            or (a.panel is not None) != (a.stage == "score") or (a.arm is not None) != (a.stage == "export")
            or (a.onnx is not None) != (a.stage == "export")
            or any(sha(f) != h for f, h in (p["source_bindings"] | p["input_bindings"]).items())):
        raise ValueError("Changed native Drums training plan or stage")
    allowed(p)
    a.output.mkdir(parents=True, exist_ok=True)
    if a.stage == "report":
        evaluation.report(p, a.sha256, a.output)
        return
    if a.stage == "export":
        from .conditioned_streaming_export import export_fp32
        end = read(a.output / "endpoint.json")
        if end["plan_sha256"] != a.sha256:
            raise ValueError("Mismatched streaming export endpoint")
        net = fader_null.peer_models(systems(p, "cpu"))
        net = load_deployed(p, a.sha256, net, a.output / "paired.pt", end["checkpoint_sha256"], a.arm)
        export_fp32(net, "second_pass", p["teacher_gain"], a.onnx,
                    dict(arm=a.arm, plan_sha256=a.sha256, checkpoint_sha256=end["checkpoint_sha256"]))
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") != p["gpu_uuid"]:
        raise RuntimeError("The registered CUDA device is unavailable")
    device = recovery.training_device(p)
    configure(p["seed"], device)
    if runtime(device) != p["training_runtime"] or teacher_gain(p, device) != p["teacher_gain"]:
        raise ValueError("The CUDA runtime or fitted two-pass readout changed")
    children = systems(p, device)
    if a.stage == "score":
        evaluation.assess(p, a.sha256, a.output, children, a.panel)
    else:
        with record_lock(a.output / "fit.lock"):
            fader_training.fit(p, a.sha256, a.output, children, STEPS, replay=a.stage == "replay", protocol=sys.modules[__name__])


if __name__ == "__main__":
    main()
