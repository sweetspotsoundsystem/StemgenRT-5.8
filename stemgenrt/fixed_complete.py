"""Full-length GPU playback of the existing fixed-Drums fourth pass.

The returned segment matrix stores powers and squared errors only. Every
complete 32768-frame segment and any partial tail can be audited independently.
"""
import base64
import hashlib
import math

import numpy as np
import torch

from . import fixed_drums_protection as fixed
from . import full_song_replay as playback
from . import inward_protected_full_songs as full
from . import rate_shift_ensemble as ensemble
from .perpendicular_bass_training import require_cuda

ARMS = ("released", "inward", "fixed")
STEMS = ("drums", "bass", "vocals", "other")
WIDTH = 1 + 4 * (1 + len(ARMS))
STEP = 32768
PROTECTION = 1024


def encode(matrix):
    array = np.ascontiguousarray(matrix, dtype="<f8")
    if (array.ndim != 2 or array.shape[1] != WIDTH or not len(array)
            or not np.isfinite(array).all() or (array < 0.).any()):
        raise ValueError("Expected finite nonnegative segment energies")
    blob = array.tobytes()
    return dict(sha256=hashlib.sha256(blob).hexdigest(), data=base64.b64encode(blob).decode("ascii"))


def decode(record, frames):
    if type(frames) is not int or frames < 1 or set(record) != {"sha256", "data"}:
        raise ValueError("Invalid energy record")
    n = (frames + STEP - 1) // STEP
    expected = n * WIDTH * 8
    if not isinstance(record["data"], str) or len(record["data"]) != (expected + 2) // 3 * 4:
        raise ValueError("Wrong length for segment energies")
    blob = base64.b64decode(record["data"], validate=True)
    if (len(blob) != expected or hashlib.sha256(blob).hexdigest() != record["sha256"]
            or base64.b64encode(blob).decode("ascii") != record["data"]):
        raise ValueError("Corrupt segment energies")
    array = np.frombuffer(blob, dtype="<f8").reshape(n, WIDTH)
    if not np.isfinite(array).all() or (array < 0.).any():
        raise ValueError("Invalid energy")
    return array


def check_counts(proof, frames):
    n = (frames + PROTECTION - 1) // PROTECTION
    if (set(proof) != {"blocks", "changed_blocks", "source_inequalities", "violations"}
            or any(type(v) is not int for v in proof.values()) or proof["violations"] != 0
            or proof["blocks"] != n or proof["source_inequalities"] != 8 * n
            or not 0 <= proof["changed_blocks"] <= n):
        raise ValueError("Invalid source bounds")


def valid_digest(h):
    return isinstance(h, str) and len(h) == 64 and all(x in "0123456789abcdef" for x in h)


def verify(record, previous):
    """Authenticate the historical renders and all whole-song energy totals."""
    expected = {"previous", "segments", "fixed_errors", "fixed_hashes", "bounds", "exact_residual"}
    if (set(record) != expected or record["previous"] != previous or record["exact_residual"] is not True
            or previous["exact_residual"] is not True or set(previous["hashes"]) != set(full.ARMS)
            or set(previous["errors"]) != set(full.ARMS)):
        raise ValueError("The historical render or reconstruction changed")
    n = previous["frames"]
    check_counts(record["bounds"], n)
    for tag in ("certificate", "legacy_certificate"):
        check_counts(previous[tag], n)
    hashes = record["fixed_hashes"]
    for value in [hashes, *previous["hashes"].values()]:
        if (len(value) != 4 or any(len(pair) != 2 or not all(valid_digest(h) for h in pair)
                                  for pair in value)):
            raise ValueError("Expected four pairs of channel checksums")
    if hashes[0] != previous["hashes"]["released"][0]:
        raise ValueError("Changed Drums channel")
    matrix = decode(record["segments"], n)
    if not np.array_equal(matrix[:, 5], matrix[:, 13]):
        raise ValueError("Changed Drums error inside the song")
    baseline = previous["errors"]
    totals = [previous["mix_energy"], *previous["target_energy"], *baseline["released"],
              *baseline["inward"], *record["fixed_errors"]]
    if (len(totals) != WIDTH or len(record["fixed_errors"]) != 4
            or record["fixed_errors"][0] != baseline["released"][0]
            or any(type(x) not in (float, int) or not math.isfinite(x) or x < 0. for x in totals)
            or not np.array_equal(matrix.cumsum(axis=0)[-1], totals)):
        raise ValueError("Whole-song energy disagrees with the segments")
    return matrix


def _merge(current, extra):
    for k in current:
        current[k] += extra[k]


def _update(hashes, signal):
    host = signal.cpu().numpy()
    for i, pair in enumerate(hashes):
        for j, digest in enumerate(pair):
            digest.update(np.ascontiguousarray(host[i, j]))


def _digest(pairs):
    return [[d.hexdigest() for d in pair] for pair in pairs]


def source_proof():
    return dict(blocks=0, changed_blocks=0, source_inequalities=0, violations=0)


@torch.inference_mode()
def measure(p, engine, wave, refs, weights, previous):
    """Render a complete natural mixture once with the same four-pass schedule."""
    require_cuda(p)
    if (engine.key != "four" or playback.BLOCK != STEP or fixed.bounds.BLOCK != PROTECTION
            or weights.device != torch.device("cuda:0") or wave.shape != (2, previous["frames"])
            or len(refs) != 4 or any(x.shape != wave.shape for x in refs)):
        raise ValueError("Invalid fixed-Drums input or scheduling")
    dry = ensemble.checked_mix(wave.numpy())
    original, released, reverse = engine.members(dry)
    require_cuda(p)
    hashes = full.audio_digest()
    hashes["fixed"] = [[hashlib.sha256(), hashlib.sha256()] for _ in STEMS]
    errors = {k: torch.zeros(4, device="cuda", dtype=torch.float64) for k in hashes}
    power = torch.zeros_like(errors["fixed"])
    energy = power.new_zeros(())
    counts = {k: source_proof() for k in ("certificate", "legacy_certificate")}
    bounds = source_proof()
    pieces = []
    for at, end, arms, proofs in playback.chunks(dry, original, released, reverse, weights, engine.guard):
        if at != len(pieces) * STEP or end != min(at + STEP, dry.shape[1]):
            raise ArithmeticError("Missing or reordered song segment")
        if len(pieces) % 16 == 0:
            require_cuda(p)
        for k in counts:
            _merge(counts[k], proofs[k])
        mix = wave[:, at:end].to("cuda")
        truth = torch.stack([x[:, at:end].to("cuda", torch.float64) for x in refs])
        arms["fixed"], receipt = fixed.protect(mix, arms["released"], arms["raw"], mode="fixed")
        check_counts(receipt, end - at)
        _merge(bounds, receipt)
        dry_sum = mix.double().square().sum()
        target = truth.square().sum((-1, -2))
        energy += dry_sum
        power += target
        local = {}
        for name, sample in arms.items():
            err = (truth - sample.double()).square().sum((-1, -2))
            errors[name] += err
            if name in ARMS:
                local[name] = err
            _update(hashes[name], sample)
        pieces.append(torch.cat([dry_sum.reshape(1), target, *(local[k] for k in ARMS)]))
    require_cuda(p)
    history = dict(frames=dry.shape[1], mix_energy=energy.item(), target_energy=power.tolist(),
                   errors={k: errors[k].tolist() for k in full.ARMS}, exact_residual=True,
                   hashes={k: _digest(hashes[k]) for k in full.ARMS}, **counts)
    playback.matching(history, previous)
    data = dict(previous=history, segments=encode(torch.stack(pieces).cpu().numpy()),
                fixed_errors=errors["fixed"].tolist(), fixed_hashes=_digest(hashes["fixed"]),
                bounds=bounds, exact_residual=True)
    verify(data, previous)
    return data
