"""Two easier stereo inputs teach the ordinary one-input separator during training.

Both additional inputs are made from the same annotated recording. The
network never sees labels or group membership. Keep the deployment graph
unchanged. A student output is nudged only toward a midpoint which lowers
the joint waveform error in that section and preserves the original sum.
"""
import math

import torch


SCHEMA = "matched-stem-parts-v1"
STEPS = 2240
WARM = 88064
LENGTH = 65536
SECTION = 4096
INTERLEAVE = (0, 1, 1, 0)
FLOOR = .01
EPS = 1.e-10
DIRECT = .5
TRANSFER = 1.
COLUMNS = ("partial_loss", "transfer_loss", "accepted", "confidence",
           "original_error", "midpoint_error", "accepted_error", "movement")


def config():
    return dict(method=SCHEMA, first_augmented_update=2, warmup=WARM, samples=LENGTH,
                frame=SECTION, frame_floor=FLOOR, minimum_power=EPS, step_fraction=.5,
                examples_per_batch=11, input_rows=[0, 2], view_rows=[[7, 8], [9, 10]],
                members=[["drums", "other"], ["bass", "vocals"]], membership=list(INTERLEAVE),
                direct_weight=DIRECT, transfer_weight=TRANSFER, direct_scale=4.,
                transfer_scale=16., preserve_sum=True, labelled_groups=True,
                direction="detached-midpoint-to-live-estimate",
                acceptance="lower-joint-error-in-section", logs=list(COLUMNS))


def layout(step):
    if type(step) is not int or not 1 <= step <= STEPS:
        raise ValueError("Expected an update on the full training schedule")
    if step == 1:
        return None
    return dict(update=step, first=7, second=9, views=4)


def split(target):
    """Use the same grouping for all samples including warmup and both channels."""
    if (target.ndim != 4 or target.shape[:3] != (2, 4, 2)
            or target.size(-1) not in (LENGTH, WARM+LENGTH) or target.requires_grad
            or target.dtype not in (torch.float32, torch.float64)):
        raise ValueError("Expected two fixed sets of four stereo references")
    d, b, v, o = target.unbind(1)
    return torch.stack((d+o, b+v), dim=1).flatten(0, 1)


def training_batch(audio, target, step):
    view = layout(step)
    if (audio.shape != (7, 2, WARM+LENGTH) or audio.dtype != torch.float32
            or audio.requires_grad or target.shape != (2, 4, 2, WARM+LENGTH)
            or audio.device != target.device or target.dtype != audio.dtype or target.requires_grad):
        raise ValueError("Expected seven ordinary training rows and their two full labels")
    if view is None:
        return audio
    return torch.cat((audio, split(target)), dim=0)


def power(x):
    """Per section energy. Preserve arbitrary leading batch dimensions."""
    if x.shape[-3:] != (4, 2, LENGTH):
        raise ValueError("Expected 65,536 samples, stereo and four stems")
    return x.unflatten(-1, (LENGTH//SECTION, SECTION)).square().mean(dim=(-4, -3, -1))


def terms(full, partial, target):
    """Score every output of each partial view, then teach only the full view.

    For full prediction f and label t, define d as half of the difference
    between the matched estimates and f after removing the source mean.
    If ||f+d-t||² < ||f-t||², then 2(f-t)·d < -||d||². The transfer loss
    has negative gradient parallel to d on that section. Its gradient is
    zero on the partial views. Shared parameter updates can still trade
    one section against another. Direct supervision trains all views.
    """
    if (full.shape != (2, 4, 2, LENGTH) or partial.shape != (2, 2, 4, 2, LENGTH)
            or target.shape != full.shape or target.requires_grad
            or full.dtype not in (torch.float32, torch.float64)
            or any(x.device != full.device or x.dtype != full.dtype for x in (target, partial))):
        raise ValueError("Expected complete paired outputs and fixed labelled targets")
    membership = torch.tensor(INTERLEAVE, device=full.device, dtype=torch.bool)
    pick = membership.view(1, 4, 1, 1)
    with torch.no_grad():
        labels = torch.stack((target.masked_fill(pick, 0.), target.masked_fill(~pick, 0.)), dim=1)
        levels = power(target)
        base = FLOOR*levels.mean(-1, keepdim=True)
        scale = (levels+base).clamp_min(EPS)
        # An empty group still receives a finite silence target.
        part_scale = (power(labels)+FLOOR*scale[:, None]).clamp_min(EPS)
        matched = torch.where(pick, partial[:, 1], partial[:, 0])
        shift = matched-full
        delta = .5*(shift-shift.mean(1, keepdim=True))
        before = power(full-target)
        proposed = power(full-target+delta)
        helpful = proposed < before
        weight = (before-proposed).clamp_min(0.)/(before+FLOOR*scale)
        after = torch.minimum(before, proposed)
    direct = torch.log1p(4.*power(partial-labels)/part_scale).mean()
    # Subtract the detached value to avoid cancellation in a second midpoint addition.
    movement = power((full-full.detach())-delta)
    transfer = (weight*torch.log1p(16.*movement/scale)).mean()
    with torch.no_grad():
        log = torch.stack((direct, transfer, helpful.to(full.dtype).mean(), weight.mean(),
                           before.mean(), proposed.mean(), after.mean(), movement.mean()))
    return direct, transfer, log


def additional(y, ordinary, step):
    view = layout(step)
    if (y.shape != (7 if view is None else 11, 4, 2, LENGTH)
            or ordinary.shape != (2, 4, 2, LENGTH) or ordinary.requires_grad
            or y.dtype not in (torch.float32, torch.float64)
            or y.dtype != ordinary.dtype or y.device != ordinary.device):
        raise ValueError("Incorrect complementary views or labels")
    if view is None:
        return None, [0.]*len(COLUMNS)
    direct, transfer, stats = terms(y[:4:2], y[7:].unflatten(0, (2, 2)), ordinary)
    values = stats.tolist()
    check_log(step, values)
    return DIRECT*direct+TRANSFER*transfer, values


def check_log(step, values):
    view = layout(step)
    if (len(values) != len(COLUMNS)
            or any(type(v) not in (float, int) or not math.isfinite(v) or v < 0. for v in values)
            or values[2] > 1. or values[3] > values[2]+1.e-6
            or values[6] > min(values[4], values[5]) + 1.e-6*max(EPS, values[4], values[5])
            or (view is None and any(values))):
        raise ValueError("Invalid complementary training measurements")
