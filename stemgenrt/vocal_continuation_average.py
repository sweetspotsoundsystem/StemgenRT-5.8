"""Fit and deploy mixtures of compatible, fully trained vocal continuation parameters."""
import copy
import re

import torch

from . import checkpoint
from .banded import BandSeparator
from .peer_readout_training import read, sha

SCHEMA = "vocal-continuation-average-v1"
ARMS = ("default", "four_recipe")
STRENGTHS = (0., .125, .25, .5, 1.)
RECIPES = {"default": (3e-5, 3e-6, None), "high_rate": (3e-4, 3e-5, None),
           "strong_aux": (3e-4, 3e-5, 1.), "zero_aux": (3e-4, 3e-5, 0.)}


def load_continuations(parent, files):
    if type(parent) is not BandSeparator or parent.sources != ("vocals",) or set(files) != set(RECIPES):
        raise ValueError("Supply the released vocal separator and four distinct training recipes")
    base = checkpoint.state_sha256(parent.state_dict())
    models, signatures = {}, {}
    common = None
    for role, recipe in RECIPES.items():
        ref = files[role]
        if not isinstance(ref["sha256"], str) or not re.fullmatch("[a-f0-9]{64}", ref["sha256"]):
            raise ValueError("Each vocal continuation requires its checkpoint checksum")
        state = checkpoint.load_training_checkpoint(ref["path"], sha256=ref["sha256"], device="cpu", restore_rng=False)
        cfg = state.config
        fixed = {k:v for k,v in cfg.items() if k not in ("lr", "min_lr", "auxiliary_weight")}
        identity = (fixed, state.data_identity, state.ema.decay)
        if common is not None and common != identity:
            raise ValueError("Training data or the common continuation recipe differs")
        common = identity
        if ((cfg["lr"], cfg["min_lr"], cfg.get("auxiliary_weight")) != recipe or cfg["precision"] != "fp32"
                or cfg["steps"] != state.step or state.step != 8000 or state.ema.updates != state.step
                or state.model.provenance["parent_training_updates"] != parent.provenance["training_updates"]
                or state.next_sample_index != cfg["data_start"] + state.step*cfg["batch_size"]
                or state.ema.base_state_sha256 != base or state.model.architecture_metadata != parent.architecture_metadata):
            raise ValueError("Vocal endpoint has the wrong training origin, cursor or recipe")
        model = state.ema.inference_copy(state.model).eval().requires_grad_(False)
        buffers = dict(model.named_buffers())
        if buffers.keys() != dict(parent.named_buffers()).keys() or any(not torch.equal(buffers[n].cpu(),b.cpu()) for n,b in parent.named_buffers()):
            raise ValueError("Fixed vocal buffers changed across continuation training")
        models[role] = model
        signatures[role] = {"checkpoint_sha256": ref["sha256"], "ema_state_sha256": checkpoint.state_sha256(model.state_dict()),
                            "updates": state.step, "data_range": [cfg["data_start"], state.next_sample_index]}
    if len({r["checkpoint_sha256"] for r in signatures.values()}) != 4:
        raise ValueError("Expected four distinct completed checkpoints")
    return models, signatures


def blend(parent, candidates, arm, strength):
    if arm not in ARMS or strength not in STRENGTHS or set(candidates) != set(RECIPES):
        raise ValueError("Unknown vocal blend or unregistered strength")
    keys = ("default",) if arm == "default" else tuple(RECIPES)
    result = copy.deepcopy(parent).eval().requires_grad_(False)
    sources = [dict(candidates[k].named_parameters()) for k in keys]
    with torch.no_grad():
        for n, p in result.named_parameters():
            if any(n not in weights or weights[n].shape != p.shape for weights in sources):
                raise ValueError("Incompatible vocal parameter geometry")
            mean = torch.stack([m[n].to(device=p.device, dtype=torch.float64) for m in sources]).mean(0)
            p.copy_(p.double()*(1-strength) + strength*mean)
    return result


def deploy(parent, files, weights, digest, arm):
    if arm not in ARMS or sha(weights) != digest:
        raise ValueError("Require an authenticated fitted vocal blend")
    payload = read(weights)
    models, ids = load_continuations(parent, files)
    if (payload["schema"] != SCHEMA or payload["base_state_sha256"] != checkpoint.state_sha256(parent.state_dict())
            or payload["continuations"] != ids or set(payload["arms"]) != set(ARMS)):
        raise ValueError("Blend parameters belong to other vocal models")
    selected = payload["arms"][arm]
    result = blend(parent, models, arm, selected["strength"])
    if checkpoint.state_sha256(result.state_dict()) != selected["state_sha256"]:
        raise ValueError("Assembled vocal weights differ from the sealed fit")
    result.provenance = {**checkpoint._raw_provenance(result.provenance), "checkpoint_weight_role":"vocal_continuation_average",
        "vocal_continuation_average":{"arm":arm,"strength":selected["strength"],"fit_sha256":digest,
        "plan_sha256":payload["plan_sha256"],"continuations":ids,"base_state_sha256":payload["base_state_sha256"],
        "state_sha256":selected["state_sha256"],"additional_optimizer_updates":0}}
    return result
