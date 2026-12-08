"""Train the final vocal recurrence and mask readout separately on matched cross-artist remixes."""
from functools import partial
import sys
from types import SimpleNamespace

import torch

from . import accompaniment_invariant_vocals as remix, bass_mask_pilot as paired
from . import continued_accompaniment_vocals as continued, fader_null, fader_training
from . import parallel_vocal_regret as joint, stereo_wiener_training as study, vocal_correction_shrinkage as shrink
from .peer_readout_training import read, sha

RECIPE = paired.PairedHeadRecipe("remix-vocal-layer-training-v1", ("recurrent_only", "mask_only"), ("matched_cross_artist_remix",))
STEPS, LR = remix.STEPS, remix.LR
ORIGIN = "remix_vocal_layer_training"
INCUMBENT = continued.INCUMBENT
parameters = remix.parameters


def previous(p):
    old = continued.previous(p, schema=RECIPE.schema)
    source = read(p["continued_source"]["plan"])
    if any(p[k] != source[k] for k in ("schedule", "addresses", "lr", "steps", "seed", "development", "transfer")):
        raise ValueError("Layer attribution requires the same joint-training schedule and seed")
    return old


def active_names(arm, names):
    if arm not in RECIPE.arms:
        raise ValueError("Unknown layer-training arm")
    names = tuple(names)
    mask = {k for k in names if k.startswith("vocals.backbone.mask_heads.")}
    recurrent = {k for k in names if k.startswith(("vocals.backbone.local.", "vocals.backbone.global_memory."))}
    if not mask or not recurrent or len(mask) + len(recurrent) != len(names):
        raise ValueError("Expected complementary vocal recurrence and mask groups")
    return recurrent if arm == RECIPE.arms[0] else mask


def restrict_gradients(arm, named):
    active = active_names(arm, named)
    for name, parameter in named.items():
        if name not in active:
            parameter.grad.zero_()


def check_partition(arm, saved, initial):
    weights = saved["parameters"]
    if tuple(weights) != tuple(initial):
        raise ValueError("Layer-training checkpoint contains a different parameter group")
    active = active_names(arm, weights)
    changed = False
    for i, (k, value) in enumerate(weights.items()):
        same = torch.equal(initial[k].detach().to(value.device), value)
        if k in active:
            changed |= not same
        else:
            moments = saved["adam"]["state"][i]
            if not same or any(torch.count_nonzero(moments[m]).item() for m in ("exp_avg", "exp_avg_sq")):
                raise ValueError("A frozen vocal weight or Adam moment changed")
    if not changed:
        raise ValueError("No enabled vocal weight changed")
    return sum(weights[k].numel() for k in active)


def deploy(p, peers, path, digest, arm):
    models = joint.deploy(p, peers, path, digest, arm, method=sys.modules[__name__])
    original = shrink.source(previous(p), peers)
    names = parameters(peers)
    initial = {"vocals." + k: w for k, w in original.named_parameters() if "vocals." + k in names}
    payload = torch.load(path, map_location="cpu", weights_only=True)
    check_partition(arm, payload["arms"][arm], initial)
    return models


def train(p, digest, out, children, *, replay):
    peers = fader_null.peer_models(children)
    original = shrink.source(previous(p), peers)
    names = parameters(peers)
    initial = {"vocals." + k: w.detach() for k, w in original.named_parameters() if "vocals." + k in names}
    step = partial(remix.step, incumbent=original, supervised_only=True, gradient_filter=restrict_gradients)
    protocol = SimpleNamespace(RECIPE=RECIPE, LR=LR, STEPS=STEPS, parameters=parameters, step=step,
                               deploy=partial(deploy, p | {"active_digest": digest}))
    fader_training.fit(p, digest, out, children, STEPS, replay=replay, protocol=protocol, initial_heads=initial)


def criteria(panels, arm):
    transfer = panels["transfer"][arm + "_vs_" + INCUMBENT]
    original = panels["transfer"][arm + "_vs_parallel"]
    development = panels["development"][arm + "_vs_" + INCUMBENT]
    def at_least(table, key, floor):
        value = table[key]["mean"]
        return value is not None and value >= floor
    return dict(
        vocals=at_least(transfer, "vocals", .004) and transfer["vocals"]["ci975"][0] > 0,
        other=at_least(transfer, "other", -.006),
        four=at_least(transfer, "four_stems", 0) and transfer["four_stems"]["ci95"][0] >= -.002,
        original_other=at_least(original, "other", .020) and original["other"]["ci95"][0] > 0,
        original_four=at_least(original, "four_stems", .005) and original["four_stems"]["ci95"][0] > 0,
        original_vocals=at_least(original, "vocals", 0),
        development=at_least(development, "four_stems", -.005),
        guards=all(at_least(transfer, k, -.05) for k in study.KINDS[1:]),
        stems=transfer["drums"]["mean"] == transfer["bass"]["mean"] == 0., per_hop_bounds=True,
    )


def verify_joint_controls(p, path):
    ref = p["continued_source"]
    if sha(ref["checkpoint"]) != ref["checkpoint_sha256"]:
        raise ValueError("Changed joint-training control checkpoint")
    old = torch.load(ref["checkpoint"], map_location="cpu", weights_only=True)["history"]
    new = torch.load(path, map_location="cpu", weights_only=True)["history"]
    keys = ("address", "audio_sha256", "incumbent_sha256", "accompaniment_scale", "common_output_scale", "source_checkpoint_sha256")
    if len(old) != STEPS or len(new) != STEPS or any(a[k] != b[k] for a, b in zip(old, new, strict=True) for k in keys):
        raise ValueError("A physical view or original-donor activation differs from joint training")
    for arm in RECIPE.arms:
        first = new[0]["arms"][arm]
        if any(first[k] != old[0]["arms"][ref["arm"]][k] for k in ("supervised", "null", "incumbent_peak_difference")):
            raise ValueError("A pre-update loss differs from the joint donor")


def report(p, digest, out):
    verify_joint_controls(p, out / "paired.pt")
    continued.report(p, digest, out, method=sys.modules[__name__])


donors = partial(continued.donors, method=sys.modules[__name__])
assess = partial(continued.assess, method=sys.modules[__name__])
streaming_session = partial(joint.streaming_session, method=sys.modules[__name__])


if __name__ == "__main__":
    joint.main(sys.modules[__name__])
