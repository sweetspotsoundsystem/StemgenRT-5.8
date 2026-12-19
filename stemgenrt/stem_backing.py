"""Use opposite backing moves to train a separator for one stereo input.

An anchor instrument is identical in two remixes of a labelled recording.
The three remaining stems follow complementary gains. The two remixes
sum to the original mixture plus the anchor. Each copy has an independent
causal playback history. The inference graph is unchanged.
"""
import math

import torch

SCHEMA = "opposite-stem-backing-v1"
STEPS = 2240
WARM = 88064
LENGTH = 65536
FRAME = 4096
FADE = 8192
ORDER = (1, 2, 3, 0)
FLOOR = .01
MIN_POWER = 1.e-10
DIRECT = .5
IDENTITY = .5
TRANSFER = 1.
COLUMNS = ("pair_loss", "identity_loss", "teaching_loss", "initial_error",
           "remix_error", "identity_error", "proposed_error", "accepted_error",
           "accepted_sections", "effective_weight", "anchor_movement", "substituted")


def config():
    return dict(method=SCHEMA, first_augmented_update=2, warmup=WARM, samples=LENGTH,
                frame=FRAME, fade=FADE, locations=[LENGTH//4, 3*LENGTH//4],
                fade_shape="raised-cosine-inclusive", history="single-stem-and-full",
                order=list(ORDER), separation=2, reverse_every=4, minimum_fraction=FLOOR,
                fallback="largest-reference-energy", minimum_power=MIN_POWER,
                examples_per_batch=11, input_rows=[0, 2], view_rows=[[7, 8], [9, 10]],
                complementary=True, preserve_target=True, preserve_sum=True,
                pair_weight=DIRECT, pair_scale=4., identity_weight=IDENTITY,
                identity_scale=8., identity_normalization=3., partial_floor=.1,
                teaching_weight=TRANSFER, teaching_scale=16., step_fraction=.5,
                acceptance="lower-joint-error-in-section", logs=list(COLUMNS))


def layout(step):
    if type(step) is not int or not 1 <= step <= STEPS:
        raise ValueError("Expected an update in the registered schedule")
    if step == 1:
        return None
    def positions(i):
        cut, fade = LENGTH//4, 3*LENGTH//4
        if i%8 >= 4:
            cut, fade = fade, cut
        return ORDER[i%4], cut, fade
    first, left, left_fade = positions(step-2)
    second, right, right_fade = positions(step)
    return dict(first=first, second=second, left_cut=left, left_fade=left_fade,
                right_cut=right, right_fade=right_fade, views=4)


def geometry(t, step):
    """Choose an active target on the scored samples and one gain for both channels."""
    plan = layout(step)
    if (plan is None or t.ndim != 4 or t.shape[:3] != (2, 4, 2) or t.requires_grad
            or t.size(-1) not in (LENGTH, WARM+LENGTH) or t.dtype not in (torch.float32, torch.float64)):
        raise ValueError("Need the complete reference labels for both recordings")
    # Use identical reduction inputs when preparing the full and scored views.
    power = t[..., -LENGTH:].contiguous().double().square().sum((-1, -2))
    scheduled = torch.tensor([plan["first"], plan["second"]], device=t.device)
    picked = power.gather(1, scheduled[:, None])[:, 0]
    substitute = picked < FLOOR*power.sum(1)
    roles = torch.where(substitute, power.argmax(1), scheduled)
    mask = (roles[:, None] == torch.arange(4, device=t.device)).reshape(2, 4, 1, 1)
    # Both changes occur after the lead-in. Use the same timeline when only
    # the labelled interval is needed to compute the objective.
    grid = torch.arange(LENGTH-t.size(-1), LENGTH, device=t.device)
    levels = []
    for key in ("left", "right"):
        cut, center = plan[key+"_cut"], plan[key+"_fade"]
        phase = ((grid-center+FADE//2).double() / (FADE-1)).clamp(0., 1.)
        ramp = .5 - .5*torch.cos(math.pi*phase)
        jump = (grid >= cut).double()
        levels.append((1. - jump + ramp if cut < center else 1. - ramp + jump).to(t.dtype))
    gain = torch.stack(levels).reshape(2, 1, 1, -1)
    return mask, gain, substitute


def training_batch(audio, target, step):
    """Keep all seven original examples and append four independent stereo rows."""
    view = layout(step)
    if (audio.shape != (7, 2, WARM+LENGTH) or audio.dtype != torch.float32 or audio.requires_grad
            or target.shape != (2, 4, 2, WARM+LENGTH) or target.dtype != audio.dtype
            or target.device != audio.device or target.requires_grad):
        raise ValueError("Expected seven fixed inputs and two sets of labels")
    if view is None:
        return audio
    mask, g, _ = geometry(target, step)
    source = torch.where(mask, target, 0.).sum(1)
    backing = audio[:4:2]-source
    weights = torch.cat((g, 1.-g), 1)
    pair = source[:, None]+weights*backing[:, None]
    return torch.cat((audio, pair.flatten(0, 1)), 0)


def references(t, mask, g):
    """The anchor is unchanged even through the hard switch."""
    weights = torch.stack((g, 1.-g), dim=1)
    return torch.where(mask[:, None], t[:, None], weights*t[:, None])


def decode(pair, mask, g):
    """Complementary gains have squared sum in [1/2, 1]."""
    a, b = pair.unbind(1)
    r = 1.-g
    anchor = r*a + g*b
    background = (g*a + r*b)/(g.square()+r.square())
    return torch.where(mask, anchor, background)


def energy(x):
    if x.shape[-3:] != (4, 2, LENGTH):
        raise ValueError("Expected complete stereo outputs")
    return x.unflatten(-1, (LENGTH//FRAME, FRAME)).square().mean(dim=(-4, -3, -1))


def terms(full, pair, t, step):
    """Measure the backing identity and per-section errors on independent histories.

    A and B are the companion predictions. Their sum minus the ordinary
    prediction should be the target instrument alone. Dividing the
    squared discrepancy by three normalizes the vector (-1, 1, 1).
    The midpoint contribution uses a detached direction. The identity
    contribution retains derivatives through all three predictions.
    """
    if (full.shape != (2, 4, 2, LENGTH) or pair.shape != (2, 2, 4, 2, LENGTH)
            or t.shape != full.shape or t.requires_grad or t.dtype not in (torch.float32, torch.float64)
            or any(x.dtype != t.dtype or x.device != t.device for x in (full, pair))):
        raise ValueError("Expect two ordinary predictions and four aligned companion estimates")
    with torch.no_grad():
        mask, g, fallback = geometry(t, step)
        labels = references(t, mask, g)
        isolated = torch.where(mask, t, 0.)
        power = energy(t)
        scale = (power + FLOOR*power.mean(-1, keepdim=True)).clamp_min(MIN_POWER)
        pair_scale = (energy(labels)+FLOOR*scale[:, None]).clamp_min(MIN_POWER)
        exposed = (.1*scale+energy(isolated)).clamp_min(MIN_POWER)
        before = energy(full-t)
        change = decode(pair, mask, g)-full
        delta = .5*(change-change.mean(1, keepdim=True))
        proposed = energy((full-t)+delta)
        weight = (before-proposed).clamp_min(0.)/(before+FLOOR*scale)
        retained = torch.minimum(before, proposed)
        motion = energy(torch.where(mask, pair[:, 0]-pair[:, 1], 0.))
    err = energy(pair-labels)
    data = torch.log1p(4.*err/pair_scale).mean()
    mismatch = energy(pair[:, 0]+pair[:, 1]-full-isolated)
    identity = torch.log1p(8.*mismatch/(3.*exposed)).mean()
    dist = energy((full-full.detach())-delta)
    transfer = (weight*torch.log1p(16.*dist/scale)).mean()
    with torch.no_grad():
        logged = torch.stack((data, identity, transfer, before.mean(), err.mean(),
                              mismatch.mean(), proposed.mean(), retained.mean(),
                              (proposed<before).to(t.dtype).mean(), weight.mean(),
                              motion.mean(), fallback.to(t.dtype).sum()))
    return data, identity, transfer, logged


def additional(y, ordinary, step):
    view = layout(step)
    if (y.shape != (7 if view is None else 11, 4, 2, LENGTH)
            or ordinary.shape != (2, 4, 2, LENGTH) or ordinary.requires_grad
            or y.dtype not in (torch.float32, torch.float64)
            or y.dtype != ordinary.dtype or y.device != ordinary.device):
        raise ValueError("Incorrect companion rows or original labels")
    if view is None:
        return None, [0.]*len(COLUMNS)
    costs = terms(y[:4:2], y[7:].unflatten(0, (2, 2)), ordinary, step)
    a, b, c, measurements = costs
    values = measurements.tolist()
    check_log(step, values)
    return DIRECT*a+IDENTITY*b+TRANSFER*c, values


def check_log(step, values):
    view = layout(step)
    if (not isinstance(values, list) or len(values) != len(COLUMNS)
            or not all(type(z) is float and math.isfinite(z) and z >= 0. for z in values)):
        raise ArithmeticError("Invalid complementary backing measurements")
    if view is None:
        if any(values):
            raise ArithmeticError("The first update must match the control")
        return
    _, _, _, before, _, _, proposal, best, rate, weight, _, switches = values
    if (best > min(before, proposal)*(1.+1.e-5)+1.e-16 or not 0. <= weight <= rate+1.e-6
            or rate > 1. or switches not in (0., 1., 2.) or not (rate*32.).is_integer()):
        raise ArithmeticError("Invalid selection or reference accounting")
