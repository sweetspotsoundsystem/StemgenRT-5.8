"""Train three causal output heads together against aligned reference and offline stem estimates."""
import argparse
import copy
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn

from . import bass_mask_pilot as paired
from . import checkpoint, joint_residual_heads as joint, teacher
from .bass_coherence_training import load_streams
from .joint_residual_training import check_track, read_audio, render_heads
from .peer_readout_training import allowed, read, record_lock, save, sha

RECIPE = paired.PairedHeadRecipe("joint-physical-teacher-v1", ("reference", "distilled"), ("three_teacher_stems",))
TARGET = RECIPE.targets[0]
OPTIONS = {"recipe": RECIPE, "parameters": joint.head_parameters}


def ordinary_targets(native, mixture):
    """Use the model's physical mixture convention for all four teacher labels."""
    if native.shape != (4, *mixture.shape) or mixture.ndim != 2 or mixture.size(0) != 2:
        raise ValueError("Require four aligned stereo teacher outputs and their mixture")
    drums, bass, vocals = native[:3]
    return torch.stack((drums, bass, vocals, paired.physical_other(mixture, drums, bass, vocals)))


def loss_for_arm(outputs, references, labels, scales, arm):
    if arm not in RECIPE.arms or outputs.shape != references.shape or labels.shape != outputs[:4].shape:
        raise ValueError("Invalid training arm or label geometry")
    reference = paired.errors(outputs, references)
    ordinary = reference[:4]
    if arm == "distilled":
        ordinary = .5 * (ordinary + paired.errors(outputs[:4], labels.detach()))
    return torch.cat((ordinary, reference[4:])).div(scales.detach()).mean()


def update(models, optimizers, parents, offline, wave, warm, auxiliary, device):
    mix = wave["mixture"]
    if auxiliary not in ("solo", "absent"):
        raise ValueError("Unknown isolated Bass condition")
    bass = wave["bass"]
    source = bass if auxiliary == "solo" else mix - bass
    target = bass if auxiliary == "solo" else torch.zeros_like(bass)
    audio = torch.stack((mix, source)).to(device)
    truth = torch.stack((wave["drums"], bass, wave["vocals"], wave["other"], target))[..., warm:].to(device)
    scored_mix = audio[0, :, warm:]
    with torch.no_grad():
        native = torch.from_numpy(teacher._predict(*offline, mix.numpy())).to(device)[..., warm:]
        labels = ordinary_targets(native, scored_mix)
        base = joint.predictions(*render_heads(parents, audio, warm), scored_mix, "all_stems")
        scales = paired.training_scales(base, truth, audio[[0, 0, 0, 0, 1], :, warm:])
    row = {"teacher_state_sha256": teacher.MODEL_SHA256,
           "native_targets_sha256": checkpoint.state_sha256({"physical_targets": labels}),
           "teacher_and_parent_true_mse": [paired.errors(x, truth[:4]).tolist() for x in (labels, base[:4])]}
    for arm, model in models.items():
        opt = optimizers[arm]
        opt.zero_grad(set_to_none=True)
        outputs = joint.predictions(*render_heads(model, audio, warm), scored_mix, "all_stems")
        loss = loss_for_arm(outputs, truth, labels, scales, arm)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite joint teacher objective")
        loss.backward()
        norms = {s: float(nn.utils.clip_grad_norm_(model[s].backbone.mask_heads.parameters(), 1., error_if_nonfinite=True))
                 for s in joint.STEMS}
        opt.step()
        row[arm] = {"loss": float(loss.detach()), "gradient_norm": norms}
    return row


def load_endpoint(parents, path, digest, arm):
    if arm not in RECIPE.arms or sha(path) != digest:
        raise ValueError("Incorrect trained head digest or role")
    saved = paired.validated_payload(torch.load(path, map_location="cpu", weights_only=True), recipe=RECIPE)
    identities = {s: checkpoint.state_sha256(parents[s].state_dict()) for s in joint.STEMS}
    if (saved["step"] != saved["steps"] or saved["parents"] != identities
            or saved["base_state_sha256"] != checkpoint.state_sha256(parents.state_dict())):
        raise ValueError("Require both completed arms and all original parent models")
    model = copy.deepcopy(parents).eval().requires_grad_(False)
    paired.apply_heads(model, saved["arms"][arm]["parameters"], parameters=joint.head_parameters)
    for s in joint.STEMS:
        count = parents[s].provenance["training_updates"]
        model[s].provenance = {**checkpoint._raw_provenance(parents[s].provenance),
            "parent_training_updates": count, "training_updates": count + saved["step"],
            "joint_teacher_heads": {"arm": arm, "updates": saved["step"], "plan_sha256": saved["plan_sha256"],
                                    "parents": identities, "paired_sha256": digest,
                                    "teacher_state_sha256": teacher.MODEL_SHA256 if arm == "distilled" else None}}
    return model


def configure(seed, device):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if device == "cuda" and torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly the registered training GPU")


def runtime(device):
    import os
    return {"device": device, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
            "capability": list(torch.cuda.get_device_capability(0)) if device == "cuda" else None,
            "workspace": os.environ.get("CUBLAS_WORKSPACE_CONFIG") if device == "cuda" else None,
            "torch": str(torch.__version__), "cuda_version": torch.version.cuda if device == "cuda" else None,
            "cudnn_version": torch.backends.cudnn.version() if device == "cuda" else None,
            "numpy": np.__version__, "backend": checkpoint._backend_state(), "threads": torch.get_num_threads()}


def restore(path, models, optimizers, parents, p, digest):
    state = paired.validated_payload(torch.load(path, map_location="cpu", weights_only=True),
                                     plan_sha256=digest, recipe=RECIPE)
    if (state["parents"] != p["child_state_sha256"] or state["base_state_sha256"] != checkpoint.state_sha256(parents.state_dict())
            or state["steps"] != len(p["schedule"]) or [r["address"] for r in state["history"]] != p["schedule"][:state["step"]]
            or state["backend"] != checkpoint._backend_state() or state["torch_version"] != str(torch.__version__)
            or state["numpy_version"] != np.__version__ or bool(state["rng"]["cuda"]) != (p["fit_device"] == "cuda")):
        raise ValueError("Paired recovery needs the original schedule, parents and numerical runtime")
    for arm in RECIPE.arms:
        paired.apply_heads(models[arm], state["arms"][arm]["parameters"], parameters=joint.head_parameters)
        optimizers[arm].load_state_dict(state["arms"][arm]["adam"])
    checkpoint._restore_rng(state["rng"], state["backend"])
    return state["history"]


def fit(p, digest, out, parents, tracks):
    identity = {"plan_sha256": digest, "runtime": runtime(p["fit_device"]), "parents": p["child_state_sha256"]}
    receipt, path = out / "fit-identity.json", out / "paired.pt"
    if receipt.exists() and read(receipt) != identity:
        raise ValueError("Training runtime differs from the registered run")
    if not receipt.exists():
        if path.exists():
            raise ValueError("A paired checkpoint requires its original runtime receipt")
        save(receipt, identity)
    models, optimizers = paired.new_students(parents, **OPTIONS)
    history = restore(path, models, optimizers, parents, p, digest) if path.exists() else []
    teacher_file = Path(p["teacher"]["path"])
    if sha(teacher_file) != teacher.CHECKPOINT_SHA256 or teacher_file.stat().st_size != teacher.CHECKPOINT_BYTES:
        raise ValueError("Incorrect supervised teacher checkpoint")
    with torch.random.fork_rng(devices=[]):
        offline = teacher._load_model(teacher_file)
    items = {item["id"]: item for item in p["fit"]}
    initial = checkpoint.state_sha256(parents.state_dict())
    seen = set()
    for address in p["schedule"][len(history):]:
        allowed(p)
        track = tracks[address["id"]]
        check_track(track, items[address["id"]])
        wave = read_audio(track, address["offset"], p, seen)
        def apply_step(students, opts):
            return update(students, opts, parents, offline, wave, p["warmup_samples"], address["auxiliary"], p["fit_device"])

        if len(history) == 1:
            replay, replay_opts = paired.new_students(parents, **OPTIONS)
            if restore(path, replay, replay_opts, parents, p, digest) != history:
                raise ValueError("Recovery history changed before the second update")
            stats = apply_step(models, optimizers)
            if stats != apply_step(replay, replay_opts):
                raise ValueError("The restored optimizer produced a different second update")
            states = {}
            for arm in RECIPE.arms:
                states[arm] = checkpoint.state_sha256(models[arm].state_dict())
                if states[arm] != checkpoint.state_sha256(replay[arm].state_dict()):
                    raise ValueError("Model mismatch after a restored training update")
                current, resumed = optimizers[arm].state_dict(), replay_opts[arm].state_dict()
                if current["param_groups"] != resumed["param_groups"] or list(current["state"]) != list(resumed["state"]):
                    raise ValueError("Resumed Adam parameter groups changed")
                for key, slot in current["state"].items():
                    if set(slot) != set(resumed["state"][key]) or any(not torch.equal(val, resumed["state"][key][n]) for n, val in slot.items()):
                        raise ValueError("Resumed Adam moments differ")
            save(out / "recovery-verification.json", {"plan_sha256": digest, "device": p["fit_device"],
                 "step_one_checkpoint_sha256": sha(path), "step_two_states": states, "adam_exact": True})
            del replay, replay_opts
        else:
            stats = apply_step(models, optimizers)
        history.append({"address": address, **stats})
        paired.save_step(path, models, optimizers, p["child_state_sha256"], initial, digest, TARGET,
                         len(p["schedule"]), history, **OPTIONS)
        print("Paired update", len(history), track.name, flush=True)
    seal = {"plan_sha256": digest, "paired_sha256": sha(path), "steps": len(history),
            "states": {arm: {s: checkpoint.state_sha256(model[s].state_dict()) for s in joint.STEMS} for arm, model in models.items()}}
    destination = out / "endpoint.json"
    if destination.exists() and read(destination) != seal:
        raise ValueError("Sealed student endpoints changed")
    save(destination, seal)


def validate(p):
    items = p["fit"] + p["transfer"]
    schedule = [(a["id"], a["offset"]) for a in p["schedule"]]
    addresses = [(a["id"], off) for a in p["fit"] for off in a["offsets"]]
    if (p["schema"] != RECIPE.schema or p["lr"] != paired.LR or p["fit_device"] not in ("cuda", "cpu")
            or (p["warmup_samples"], p["scored_samples"]) != (88064, 176512)
            or p["teacher"]["sha256"] != teacher.CHECKPOINT_SHA256 or len(schedule) != p["steps"]
            or not schedule or sorted(schedule) != sorted(addresses) or len(set(schedule)) != len(schedule)
            or len({x["artist"] for x in items}) != len(items) or len({x["id"] for x in items}) != len(items)
            or any(a["auxiliary"] not in ("solo", "absent") for a in p["schedule"])):
        raise ValueError("Invalid joint distillation protocol")
    if any(sha(f) != h for f, h in (p["input_bindings"] | p["source_bindings"]).items()):
        raise ValueError("A frozen research input changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score", "report"))
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if sha(args.plan) != args.sha256:
        raise ValueError("Unknown plan checksum")
    p = read(args.plan)
    allowed(p)
    validate(p)
    args.output.mkdir(exist_ok=True, parents=True)
    if args.stage == "fit" and args.device != p["fit_device"]:
        raise ValueError("Use the registered optimizer backend")
    from . import joint_teacher_evaluation as evaluation
    with record_lock(args.output / "run.lock"):
        if args.stage == "report":
            evaluation.report(p, args.sha256, args.output, args.device)
            return
        configure(p["seed"], args.device)
        release, bass, tracks = load_streams(p, args.device)
        parents = nn.ModuleDict({s: bass if s == "bass" else release[s] for s in joint.STEMS}).eval().requires_grad_(False)
        if args.stage == "fit":
            fit(p, args.sha256, args.output, parents, tracks)
        else:
            evaluation.score(p, args.sha256, args.output, args.device, tracks, release, parents)
