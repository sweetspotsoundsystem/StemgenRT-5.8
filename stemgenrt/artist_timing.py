"""Read verified training references with one isolated change of time alignment.

This loader applies only to an explicitly bound container. It leaves the
native stereo mix alone and rejects every window that could cross the fault.
The evidence file is private and must be built from a separate full decode.
"""
from . import artist_catalogue as catalogue, stem_balance_training as balanced
from .live_visits import LENGTH
import torch


def shift(proof, at, length=LENGTH):
    if type(at) is not int or at < 65536 or at % 4096 or length != LENGTH:
        raise ValueError("Invalid registered sample position")
    spec = proof["result"]
    first,last = spec["uncertain"]
    delta = spec["shift"]
    if not (type(first) is type(last) is type(delta) is int and 0 <= first <= last and 0 < delta <= 4096):
        raise ValueError("Invalid reference timing bounds")
    if at + length <= first:
        return 0
    if at >= last:
        return delta
    raise ValueError("The excerpt may cross the timing change")


def header(song, proof):
    sizes = song["stream_frames"]
    delta = proof["result"]["shift"]
    if (song["source_sha256"] != proof["source"] or sizes["mixture"] != song["frames"]
            or set(sizes) != set(catalogue.stems.ROLES)
            or any(sizes[k] - sizes["mixture"] != delta for k in sizes if k != "mixture")
            or proof["result"]["uncertain"][-1] > song["frames"]):
        raise ValueError("Source or stream geometry changed")


def corrected_recording(p, tracks, item, length, proof):
    """Read both sides of the correction and require agreement with the full-decode hashes."""
    header(item, proof)
    at = item["offsets"]
    extra = proof["result"]["shift"]
    if (not at or len(set(at)) != len(at)
            or any(str(i) not in proof["proofs"] or i + length + extra > item["frames"] for i in at)):
        raise ValueError("Unverified timing position")
    changes = [shift(proof, i, length) for i in at]
    clips = balanced.training_audio(p, tracks, item, length + extra)
    result = []
    for i,delta,full in zip(at, changes, clips, strict=True):
        before = {k:v[:,:length].contiguous() for k,v in full.items()}
        expected = proof["proofs"][str(i)]
        if catalogue.digest(before) != expected["original"]:
            raise ValueError("Original samples disagree with full decode")
        after = {k:v[:,delta:delta+length].contiguous() if k != "mixture" else before[k]
                 for k,v in full.items()}
        if (not torch.equal(after["mixture"], before["mixture"])
                or catalogue.digest(after) != expected["aligned"]):
            raise ValueError("Unverified corrected reference")
        result.append(after)
    return result
