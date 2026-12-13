"""Record sparse changes to a previously checked full-length playback.

A native reference keeps one unmodified four-stem waveform and only the
rejected windows for the three subsequent methods. All full outputs must
reproduce their hashes after expansion.
"""
import math

import numpy as np
import torch
from torch.nn import functional as F

from . import bounded_rounding as step
from . import rounding_comparison as prior

native = prior.native
WIDTH = step.bounds.BLOCK
ARMS = ("inward", "repaired", *step.MODES)
PAYLOAD = ("inward", "indices", "decisions", *ARMS[1:])


def exact_energy(dry, baseline, output):
    """Check both energy changes exactly on a newly accepted stereo block."""
    def integer(wave):
        return [int(math.ldexp(t, 149)) for t in wave.flatten().tolist()]

    x = integer(dry)
    for old, new in zip(baseline, output, strict=True):
        a, b = integer(old), integer(new)
        total = sum((v-u)*(v+u) for u, v in zip(a, b, strict=True))
        solo = total - 2 * sum((v-u)*t for u, v, t in zip(a, b, x, strict=True))
        if total > 0 or solo > 0:
            raise ArithmeticError("Exact integer energy increased")
    return 8


def layouts(frames, count):
    if type(frames) is not int or type(count) is not int or frames <= 0 or not 0 <= count <= math.ceil(frames/WIDTH):
        raise ValueError("Incorrect sparse waveform dimensions")
    plans = {"inward": (np.float32, (4, 2, frames)), "indices": (np.int64, (count,)),
             "decisions": (np.uint8, (count, 3))}
    plans.update({k: (np.float32, (count, 4, 2, WIDTH)) for k in ARMS[1:]})
    return plans


def descriptor(bank):
    if tuple(bank) != PAYLOAD:
        raise ValueError("Incomplete recovery payload")
    n, count = bank["inward"].shape[-1], len(bank["indices"])
    for key, (dtype, shape) in layouts(n, count).items():
        value = bank[key]
        if (value.shape != shape or value.dtype != dtype or not value.flags.c_contiguous
                or not np.isfinite(value).all()):
            raise ValueError("Invalid recovery data")
    ids, state = bank["indices"], bank["decisions"]
    if (np.any(ids < 0) or np.any(ids >= math.ceil(n/WIDTH)) or np.any(np.diff(ids) <= 0)
            or np.any(state[:, 0] > 1) or np.any(state[:, 1:] > step.ROUNDS)
            or np.any(state[state[:, 0] > 0, 1:])):
        raise ValueError("Unexpected rejected index or decision")
    for j, key in enumerate(step.MODES, 1):
        keep = state[:, j] == 0
        if bank[key][keep].tobytes() != bank["repaired"][keep].tobytes():
            raise ArithmeticError("A retained correction changed")
    for i, idx in enumerate(ids.tolist()):
        size = min(WIDTH, n-idx*WIDTH)
        for key in ARMS[1:]:
            if np.any(bank[key][i, ..., size:]):
                raise ArithmeticError("Changed a padded tail")
        if state[i, 0] == 0:
            previous = bank["inward"][..., idx*WIDTH:idx*WIDTH+size]
            if bank["repaired"][i, ..., :size].tobytes() != previous.tobytes():
                raise ArithmeticError("An unrecovered block must preserve the original")
    return dict(frames=n, rejected=count, bytes=sum(v.nbytes for v in bank.values()),
                hashes={k: native.digest(v) for k, v in bank.items()})


def expand(bank, arm):
    """Reconstruct one method at a time, keeping the original array unchanged."""
    if arm not in ARMS:
        raise ValueError("Unknown recovery method")
    output = bank["inward"].copy()
    if arm != "inward":
        for i, idx in enumerate(bank["indices"].tolist()):
            start = idx * WIDTH
            size = min(WIDTH, output.shape[-1]-start)
            output[..., start:start+size] = bank[arm][i, ..., :size]
    return output


def _combine(items, dtype, dims):
    return np.ascontiguousarray(np.concatenate(items, axis=0)) if items else np.empty(dims, dtype=dtype)


def _byte_equal(a, b):
    return torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))


@torch.inference_mode()
def compact(dry, controls, device):
    """Reproduce both earlier procedures, record decisions and check each new adjustment."""
    if device not in ("cpu", "cuda") or not {"inward", "released", "raw"} <= controls.keys():
        raise ValueError("Expected a native or CUDA replay with all three inputs")
    native.full.rate_shift_ensemble.checked_mix(dry)
    for key in ("inward", "released", "raw"):
        prior.checked(dry, controls[key])
    m, base, raw = (torch.from_numpy(np.ascontiguousarray(v)).to(device)
                    for v in (dry, controls["released"], controls["raw"]))
    h = torch.from_numpy(np.ascontiguousarray(controls["inward"]))
    chunks = {k: [] for k in PAYLOAD[1:]}
    statistics = {k: dict(recovered=0, changed=0, exact_checks=0, peak_move=0.) for k in step.MODES}
    offset = 0

    def visit(x, released, candidate):
        nonlocal offset
        outputs, rejected, was_saved, attempts = step.comparison(x, released, candidate)
        left = offset * WIDTH
        right = min(h.shape[-1], left+len(x)*WIDTH)
        ref = F.pad(h[..., left:right], (0, left+len(x)*WIDTH-right)).reshape(4, 2, -1, WIDTH)
        if not _byte_equal(outputs["inward"], ref.permute(2, 0, 1, 3).to(device)):
            raise ArithmeticError("Full playback no longer reproduces its old accepted result")
        if (was_saved & ~rejected).any():
            raise ArithmeticError("A previously accepted block was repaired")
        if rejected.any():
            ids = rejected.nonzero().flatten()
            chunks["indices"].append(ids.cpu().numpy()+offset)
            states = torch.stack([was_saved.long(), *(attempts[k] for k in step.MODES)], 1)
            if (states[~rejected] != 0).any():
                raise ArithmeticError("Attempt on an accepted block")
            chunks["decisions"].append(states[ids].to(torch.uint8).cpu().numpy())
            for name in ARMS[1:]:
                chunks[name].append(outputs[name][ids].cpu().numpy())
            if (rejected & ~was_saved).any():
                initial = step._first(x, released, candidate)[0]
                for key, at in attempts.items():
                    q = outputs[key]
                    stats = statistics[key]
                    for j in (at > 0).nonzero().flatten().tolist():
                        if not rejected[j] or was_saved[j]:
                            raise ArithmeticError("Attempt on a locked block")
                        delta = (q[j].double() - initial[j].double()).abs().max().item()
                        if not math.isfinite(delta) or delta > step.CAP:
                            raise ArithmeticError("Requested change exceeds the permitted distance")
                        stats["exact_checks"] += exact_energy(x[j].cpu(), released[j].cpu(), q[j].cpu())
                        stats["peak_move"] = max(stats["peak_move"], delta)
                        stats["recovered"] += 1
                        stats["changed"] += int(not torch.equal(q[j], outputs["repaired"][j]))
        for name in ARMS[1:]:
            if not _byte_equal(outputs[name][~rejected], outputs["inward"][~rejected]):
                raise ArithmeticError("A previous acceptance changed")
        offset += len(x)
        selected = outputs["repaired"]
        return selected, (selected != released).flatten(1).any(1)

    reconstructed, proof = step.bounds._apply_blocks(m, base, raw, WIDTH, visit)
    if offset != math.ceil(dry.shape[-1] / WIDTH) or proof["violations"]:
        raise ArithmeticError("Incomplete block replay")
    count = sum(map(len, chunks["indices"]))
    bank = {"inward": np.ascontiguousarray(controls["inward"])}
    for key, (dtype, shape) in layouts(dry.shape[-1], count).items():
        if key != "inward":
            bank[key] = _combine(chunks[key], dtype, shape)
    receipt = descriptor(bank)
    if native.digest(reconstructed.cpu().numpy()) != native.digest(expand(bank, "repaired")):
        raise ArithmeticError("Sparse transport changed a complete repair")
    for j, key in enumerate(step.MODES, 1):
        if statistics[key]["recovered"] != np.count_nonzero(bank["decisions"][:, j]):
            raise ArithmeticError("Wrong continuation count")
    return bank, dict(transport=receipt, blocks=offset, respected_prior=True,
                      first_recoveries=int(bank["decisions"][:, 0].sum()), methods=statistics)


def certify(dry, base, output):
    """Check exact residuals and both original distances on each full or partial block."""
    prior.checked(dry, output)
    blocks = math.ceil(dry.shape[-1] / WIDTH)
    changed = 0
    for left in range(0, dry.shape[-1], WIDTH):
        segment = slice(left, left+WIDTH)
        changed += int(not np.array_equal(base[..., segment], output[..., segment]))
    record = dict(blocks=blocks, changed_blocks=changed, source_inequalities=blocks*8, violations=0)
    checks = native.verify_bounds(dry, base, output, record)
    return dict(blocks=blocks, changes=changed, inequalities=checks, hashes=native.stereo(output),
                exact_residual=True)
