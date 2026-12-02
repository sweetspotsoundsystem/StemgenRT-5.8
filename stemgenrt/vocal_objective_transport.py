"""Apply a matched training-objective weight difference to the common vocal midpoint."""
import copy
import hashlib
import json
from pathlib import Path

import torch

from . import checkpoint, vocal_residual_training as training
from .vocal_mask_calibration import check_model

SCHEMA = "matched-vocal-objective-transport-v1"
SCALES = {"forward": 1., "half": .5, "reverse": -1.}
MATCHED_FIELDS = ("step", "first_sample_index", "next_sample_index", "lr", "pitch_tempo_recipes",
                  "before_remix_audio_sha256", "after_remix_audio_sha256")


def matched_journals(a, b, steps=training.STEPS):
    """Authenticate the data and the learning rate of every update in both trainer trajectories."""
    from .recovery import scientific_row

    def rows(paths):
        result = {}
        for f in paths:
            with Path(f).open("rb") as stream:
                for line in stream:
                    if not line.endswith(b"\n"):
                        break
                    r = json.loads(line)
                    step = r["step"]
                    if step in result and scientific_row(result[step]) != scientific_row(r):
                        raise ValueError("Conflicting optimizer history in a resumed training arm")
                    result[step] = r
        if set(result) != set(range(1, steps+1)):
            raise ValueError("Incomplete vocal optimizer journal")
        return result

    left, right = rows(a), rows(b)
    digest = hashlib.sha256()
    for step in range(1, steps+1):
        physical, reference = left[step], right[step]
        values = [physical[k] for k in MATCHED_FIELDS]
        if (values != [reference[k] for k in MATCHED_FIELDS] or physical["ema_updates"] != step
                or reference["ema_updates"] != step or physical["first_sample_index"] != training.START+(step-1)*training.BATCH
                or physical["next_sample_index"] != training.START+step*training.BATCH):
            raise ValueError("The trained objectives saw different samples, remixes or learning rates")
        digest.update(json.dumps(values, sort_keys=True, separators=(",", ":")).encode()+b"\n")
    return digest.hexdigest()


def load_pair(parent, endpoints, peers, refs):
    if set(refs) != set(training.ARMS):
        raise ValueError("Supply the two matched training checkpoints")
    models, identities, recipes = {}, {}, {}
    objective_keys = {"extra_ordinary_primary_sdr_weight", "residual_other_weight", "residual_other_sdr_weight", "residual_peer_sha256"}
    for arm in training.ARMS:
        ref = refs[arm]
        models[arm], identities[arm], cfg = training.restore_endpoint_with_config(parent, endpoints, peers, ref["path"], ref["sha256"], arm)
        recipes[arm] = {k:v for k,v in cfg.items() if k not in objective_keys}
    if recipes["physical"] != recipes["reference"]:
        raise ValueError("The matched training arms differ outside the registered objective")
    fields = ("matched_parents", "data_identity", "data_range", "midpoint_state_sha256", "peers", "updates", "parent_updates")
    if any(identities["physical"][k] != identities["reference"][k] for k in fields):
        raise ValueError("Vocal endpoints differ in starting state, sample stream, or frozen peers")
    return models, identities


@torch.no_grad()
def compose(parent, models, identities, arm):
    """Copy fixed buffers and round the FP64 parameter expression once to the original dtype."""
    if arm not in SCALES or set(models) != set(training.ARMS) or set(identities) != set(models):
        raise ValueError("Choose a supported contrast of matched vocal networks")
    check_model(parent)
    base = checkpoint.state_sha256(parent.state_dict())
    fixed = dict(parent.named_buffers())
    for k,model in models.items():
        check_model(model)
        buffers = dict(model.named_buffers())
        if (model.architecture_metadata != parent.architecture_metadata or buffers.keys() != fixed.keys()
                or any(not torch.equal(v.cpu(), buffers[name].cpu()) for name,v in fixed.items())
                or identities[k]["midpoint_state_sha256"] != base or identities[k]["arm"] != k
                or identities[k]["state_sha256"] != checkpoint.state_sha256(model.state_dict())):
            raise ValueError("The source state, vocal geometry, or a fixed buffer differs")
    result = copy.deepcopy(parent).eval().requires_grad_(False)
    physical, reference = (dict(models[k].named_parameters()) for k in training.ARMS)
    for name, param in result.named_parameters():
        direction = physical[name].detach().to(param.device, torch.float64) - reference[name].detach().to(param.device, torch.float64)
        param.copy_(param.double() + SCALES[arm]*direction)
    result.provenance = {**checkpoint._raw_provenance(result.provenance),
                         "checkpoint_weight_role": "matched_vocal_objective_transport",
                         "vocal_objective_transport": {"schema":SCHEMA, "scale":SCALES[arm], "arm":arm,
                             "midpoint_state_sha256":base, "training_endpoints":identities}}
    return result


def direction_statistics(parent, models):
    """Compare the matched objective contrast with the common optimizer motion in parameter space."""
    initial = dict(parent.named_parameters())
    physical, reference = (dict(models[k].named_parameters()) for k in training.ARMS)
    sums = torch.zeros(3, dtype=torch.float64)
    maximum = 0.
    for name, param in initial.items():
        a, b = physical[name].detach().cpu().double(), reference[name].detach().cpu().double()
        specific, common = a-b, (a+b)*.5-param.detach().cpu().double()
        sums += torch.stack([specific.square().sum(), common.square().sum(), (specific*common).sum()])
        maximum = max(maximum, float(specific.abs().max()))
    return {"objective_difference_l2":float(sums[0].sqrt()), "common_displacement_l2":float(sums[1].sqrt()),
            "cosine":float(sums[2]/(sums[0]*sums[1]).sqrt().clamp_min(1e-30)), "maximum_parameter_change":maximum}
