"""Play full physical inputs and keep separate evidence for each backing polarity."""
import hashlib
import math

import torch

from . import whole_file_bass as method

SCHEMA = "whole-file-bass-gate-development-v1"
ROLES = ("drums", "bass", "vocals", "other")
PHYSICAL = ("natural",) + tuple(k + "_" + v for k in ROLES for v in ("solo", "absent"))
PAIRS = {f"{role}_{-db}_{'positive' if sign > 0 else 'negative'}": (role, db, sign)
         for role in ("drums", "vocals") for db in (-20, -30, -40) for sign in (1, -1)}
KINDS = (*PHYSICAL, *PAIRS)
REPEAT = ("bass_solo", "vocals_30_positive", "vocals_30_negative")
RATE = method.RATE
MIN_POWER = 2 * RATE * 1.e-6
RULE = dict(schema=SCHEMA, primary=method.PRIMARY, threshold_ratios=method.THRESHOLDS,
            other_minimum_exclusive=.1, min_energy_fraction_under_250=.5, minimum_rms_dbfs=-50,
            drums_and_vocals_gain=method.GAIN, expected_inputs=294, expected_artists=14)
OBJECTIVE = dict(**RULE, origins=[0, 43, 85], physical=list(KINDS), repeats=list(REPEAT),
                 minimum_large=3, minimum_cleared_fraction=.5, minimum_reduction_db=1.,
                 file_limit_db=.05, second_limit_db=.25, second_rms_dbfs=-60,
                 score_device="cuda", fit_device=None, optimizer_updates=0, analytic_fits=0,
                 deployment_qualified=False)


def _hash(x):
    return hashlib.sha256(x.contiguous().numpy()).hexdigest()


def _images(x):
    return [_hash(image) for image in x]


def _reference(refs, left, right, like):
    return torch.stack([torch.zeros_like(like) if r is None else r[:, left:right].to(like.device)
                        for r in refs])


def measure(kind, mix, refs, stems, scale, device):
    """Use a fixed decision for all samples. Store every full backing second and the tail."""
    if (kind not in KINDS or len(refs) != 4 or mix.device.type != "cpu"
            or any(x is not None and (x.shape != mix.shape or x.dtype != mix.dtype) for x in refs)):
        raise ValueError("Missing physical input or invalid targets")
    decision = method.profile(mix, stems, device)
    active = decision["selected"]["loose"]
    candidate = torch.empty_like(stems) if active else stems
    totals = torch.zeros((3, 4), device=device, dtype=torch.float64)
    valid = torch.ones((), device=device, dtype=torch.bool)
    backing = PAIRS.get(kind)
    seconds = []
    n = mix.size(-1)
    for left in range(0, n, RATE * 4):
        right = min(n, left + RATE * 4)
        dry = mix[:, left:right].to(device)
        old = stems[..., left:right].to(device)
        truth = _reference(refs, left, right, dry).double()
        new = method.quarter(dry, old) if active else old
        if active:
            valid.logical_and_(method._physical(dry, new) & (new[1] == old[1]).all())
            candidate[..., left:right].copy_(new)
        powers = torch.stack((truth, truth - old.double(), truth - new.double())).square()
        totals += powers.sum((2, 3))
        if backing:
            # Keep the incomplete tail to reconstruct the file total. Only full
            # seconds enter the short-window decision.
            index = ROLES.index(backing[0])
            seconds.extend(part.sum((1, 2)) for part in powers[:, index].split(RATE, dim=-1))
    if not bool(valid & torch.isfinite(totals).all()):
        raise ArithmeticError("Invalid physical output, changed Bass or nonfinite score")
    target, before, after = totals.tolist()
    hashes = _images(stems)
    row = dict(profile=decision, scale=scale, mixture_sha256=_hash(mix), exact_residual=True,
               before=before, trial=after, target=target, before_sha256=hashes,
               trial_sha256=_images(candidate) if active else hashes.copy(),
               seconds=torch.stack(seconds).tolist() if seconds else [])
    validate(kind, row)
    return row


def _energy(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0.


def _digest(x):
    return isinstance(x, str) and len(x) == 64 and all(i in "0123456789abcdef" for i in x)


def _close(a, b):
    return math.isclose(a, b, rel_tol=1.e-10, abs_tol=1.e-24)


def validate(kind, row):
    """Recreate the gate from the evidence. References are only used in scoring."""
    if kind not in KINDS or row["exact_residual"] is not True or not _digest(row["mixture_sha256"]):
        raise ValueError("Invalid file observation")
    for key in ("target", "before", "trial", "before_sha256", "trial_sha256"):
        items = row[key]
        check = _digest if key.endswith("sha256") else _energy
        if not isinstance(items, list) or len(items) != 4 or not all(check(x) for x in items):
            raise ValueError("Missing source energy or digest")
    p = row["profile"]
    n = p["frames"]
    gate = method.decide(n, p["energy"], p["bass_error"], p["other"], p["low_fraction"])
    if (type(p["centers"]) is not int or p["centers"] != (n + method.HOP - 1) // method.HOP
            or not _energy(p["low"]) or not _energy(p["total"]) or p["low"] > p["total"] * (1. + 1.e-12)
            or p["low_fraction"] != (min(1., p["low"] / p["total"]) if p["total"] else 0.)
            or gate != p["selected"] or any(type(v) is not bool for v in p["selected"].values())):
        raise ValueError("Inconsistent spectrum or selection")
    if (row["before"][1] != row["trial"][1] or row["before_sha256"][1] != row["trial_sha256"][1]
            or (not gate["loose"] and (row["before_sha256"] != row["trial_sha256"]
                                       or row["before"] != row["trial"]))):
        raise ValueError("Bass changed or the inactive control was edited")
    targets = row["target"]
    if kind in PAIRS:
        role, db, sign = PAIRS[kind]
        i = ROLES.index(role)
        scale = row["scale"]
        seconds = row["seconds"]
        if (type(scale) is not float or not math.isfinite(scale) or scale * sign <= 0.
                or targets[1] <= 0. or not math.isclose(targets[i], targets[1] * 10. ** (db / 10.), rel_tol=5.e-7)
                or any(x for j, x in enumerate(targets) if j not in (i, 1))
                or not isinstance(seconds, list) or len(seconds) != (n + RATE - 1) // RATE
                or any(not isinstance(v, list) or len(v) != 3 or not all(_energy(a) for a in v) for v in seconds)
                or (not gate["loose"] and any(v[1] != v[2] for v in seconds))):
            raise ValueError("Invalid backing calibration, sign, targets or timing")
        for pos, key in enumerate(("target", "before", "trial")):
            if not _close(math.fsum(v[pos] for v in seconds), row[key][i]):
                raise ValueError("Backing windows disagree with the complete file")
    elif row["scale"] is not None or row["seconds"] != []:
        raise ValueError("Unexpected backing metadata")
    elif kind != "natural":
        part, mode = kind.split("_")
        idx = ROLES.index(part)
        if mode == "solo":
            if (not _close(targets[idx], p["energy"]) or any(x for j, x in enumerate(targets) if j != idx)
                    or (idx == 1 and not _close(row["before"][1], p["bass_error"]))):
                raise ValueError("Solo energy or Bass error disagrees with input")
        elif targets[idx] != 0.:
            raise ValueError("Missing source still present")
    if targets[3] == 0. and not _close(row["before"][3], p["other"]):
        raise ValueError("Other energy differs from its error against silence")
    for i in (0, 2):
        if gate["loose"] and not targets[i] and not _close(row["trial"][i], row["before"][i] / 16.):
            raise ValueError("Quarter gain violated on a silent source")


def delta_db(old, new):
    return 10. * (math.log10(max(old, 1.e-300)) - math.log10(max(new, 1.e-300)))


def consequence(kind, row, name):
    """Positive scores indicate less squared error. Count failures before rounding."""
    if name not in method.THRESHOLDS or kind not in KINDS:
        raise ValueError("Unknown threshold or input")
    old = row["before"]
    selected = row["profile"]["selected"][name]
    new = row["trial"] if selected else old
    out = dict(selected=selected, after=new, changed=selected and row["before_sha256"] != row["trial_sha256"])
    if kind in PAIRS:
        role, db, sign = PAIRS[kind]
        i = ROLES.index(role)
        seconds = row["seconds"][:row["profile"]["frames"] // RATE]
        active = [(j, b, c if selected else b) for j, (a, b, c) in enumerate(seconds) if a >= MIN_POWER]
        worst = min(((delta_db(b, c), j) for j, b, c in active), default=(None, None))
        out.update(role=role, db=db, sign=sign, active=len(active), gain=delta_db(old[i], new[i]),
                   worst_second=worst[1], worst_gain=worst[0],
                   file_harm=new[i] > old[i] * 10. ** (OBJECTIVE["file_limit_db"] / 10.),
                   second_harm=sum(c > b * 10. ** (OBJECTIVE["second_limit_db"] / 10.) for _, b, c in active))
    return out


def summarize(items, name):
    """Aggregate only after validating the complete, paired artist schedule."""
    if len(items) != RULE["expected_artists"] or name not in method.THRESHOLDS:
        raise ValueError("Incomplete artist coverage or unknown arm")
    errors, selected, controls = [], 0, []
    backing = {kind: [] for kind in PAIRS}
    for views in items:
        if set(views) != set(KINDS):
            raise ValueError("Incomplete intervention coverage")
        for kind, row in views.items():
            validate(kind, row)
            edit = consequence(kind, row, name)
            selected += edit["selected"]
            if kind == "bass_solo":
                errors.append((row["profile"]["energy"], row["before"][3], edit["after"][3]))
            elif kind in PAIRS:
                backing[kind].append(edit)
            elif edit["selected"] or edit["changed"]:
                controls.append(kind)
    high = sum(b > .1 * a for a, b, _ in errors)
    cleared = sum(b > .1 * a >= c for a, b, c in errors)
    after = sum(c > .1 * a for a, _, c in errors)
    gain = delta_db(math.fsum(b for _, b, _ in errors), math.fsum(c for _, _, c in errors))
    stats = {}
    for kind, rows in backing.items():
        stats[kind] = dict(selected=sum(r["selected"] for r in rows), active=sum(r["active"] for r in rows),
                           missing=sum(not r["active"] for r in rows), worst_file=min(r["gain"] for r in rows),
                           worst_second=min((r["worst_gain"] for r in rows if r["active"]), default=None),
                           file_harm=sum(r["file_harm"] for r in rows), second_harm=sum(r["second_harm"] for r in rows))
    safe = all(not row["file_harm"] and not row["second_harm"]
               and (PAIRS[k][1] != -20 or not row["missing"] and not row["selected"]) for k, row in stats.items())
    keep = (high >= OBJECTIVE["minimum_large"] and cleared >= high * OBJECTIVE["minimum_cleared_fraction"]
            and gain >= OBJECTIVE["minimum_reduction_db"] and not controls and safe)
    return dict(physical_inputs=len(items) * len(KINDS), selected=selected, flagged_controls=len(controls),
                high=high, cleared=cleared, remaining=after, pooled_reduction_db=gain,
                backing=stats, backing_safe=safe, retain=keep)
