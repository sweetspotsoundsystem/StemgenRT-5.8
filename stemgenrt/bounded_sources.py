"""Authenticated sparse ONNX references for the bounded rounding comparison."""
import math
import os
from pathlib import Path

import numpy as np
import torch

from . import bounded_playback as playback
from . import rounding_evaluation as prior
from .peer_readout_training import allowed, read, sha

native, source = prior.native, prior.source
FROZEN = "08bc6578859619033207319ee5824aee6cf69f0954b5022071512a33c18a6453"
PREVIOUS = "8db327b48e69b14966f1ee8b8281c85ed958e1fd151292c94b100aca96e8e4d1"
PREVIOUS_RESULT = "5e13c1da59508debe2ffca2b1bc0fa2b3296e51439ddd17eafae6f847c6ee65f"
CASES = (("studio", "vocals_solo"), ("studio", "natural"), ("commercial", "vocals_solo"),
         ("commercial", "drums_solo"), ("commercial", "drums_absent"), ("commercial", "bass_solo"),
         ("commercial", "bass_absent"), ("external", "natural"), ("external", "bass_solo"),
         ("external", "vocals_solo"))
FRAMES = (8114400, 8114400, 9254650, 9254650, 9254650, 9254650, 9254650, 14112000, 14112000, 14112000)
OUTSIDE = (6222, 0, 18693, 0, 1298, 5484, 9, 4, 25, 372)
SCHEMA = "bounded-rounding-continuation-v1"
RULE = dict(schema=SCHEMA, source=PREVIOUS, source_result=PREVIOUS_RESULT,
            cases=list(map(list, CASES)), frames=list(FRAMES), inward=list(OUTSIDE),
            prior_repaired=[129, 0, 0, 0], original_values=838704400, original_outside=32107,
            arms=list(playback.ARMS), primary=playback.step.PRIMARY, rounds=playback.step.ROUNDS,
            block=playback.WIDTH, cap=playback.step.CAP, absolute=2.e-5, relative=2.e-4,
            permitted=0, new_exceptions=0, changed_previously_accepted_blocks=0, violations=0,
            usage="Numerical playback only", optimizer_updates=0, analytic_fits=0,
            fit_device=None, score_device="cuda", generated_seeds=[720000, 724095])


def validate(previous, frozen):
    """Check the old proof, ten recordings and the rule before allowing playback."""
    previous, frozen = Path(previous), Path(frozen)
    if sha(previous) != PREVIOUS or sha(frozen) != FROZEN:
        raise ValueError("Changed earlier procedure or rule")
    plan, spec = read(previous), read(frozen)
    allowed(plan)
    prior.require(plan, previous, PREVIOUS)
    result = previous.parent / "records/result.json"
    proof = previous.parent / "checks/independent-result.json"
    check = read(proof)
    if (spec["rule"] != RULE or spec["training"] is not False or spec["new_rejections_observed"]
            or len(spec["observations"]) != len(CASES) or spec["observations"][:4] != plan["observations"]
            or spec["inputs"][str(proof)] != sha(proof) or sha(result) != PREVIOUS_RESULT
            or check["plan_sha256"] != PREVIOUS or check["result_sha256"] != PREVIOUS_RESULT
            or check["verifier_sha256"] != sha(previous.parent / "checks/operations/verify.py")
            or check["before"] != 24915 or check["after"] != 129 or check["added"]
            or check["altered"] != 90 or check["original_changes"] != 52542
            or check["optimizer_updates"] or check["analytic_fits"] or check["deployment_qualified"]):
        raise ValueError("Earlier numerical results do not match")
    if any(sha(k) != v for k, v in spec["inputs"].items()):
        raise ValueError("A frozen numerical input changed")
    history = read(result)
    references = []
    for i, (label, kind) in enumerate(CASES):
        item = spec["observations"][i]
        row = source._bound(item["native"])
        scored = source._bound(item["cuda"])
        target = scored["views"][kind]
        if (row["panel"] != label or row["kind"] != kind or row["index"] != 0 or row["frames"] != FRAMES[i]
                or row["plan_sha256"] != plan["prior_catalogue"]["sha256"]
                or row["scored_sha256"] != item["cuda"]["sha256"] or row["source_sha256"] != scored["plan_sha256"]
                or scored["plan_sha256"] != plan["whole_song_schedule"]["sha256"] or scored["device"] != "cuda:0"
                or row["optimizer_updates"] or row["native_device"] != "cpu" or row["device"] != "cuda:0"
                or row["exact_residual"] is not True or not row["repeat_matched"] or target["frames"] != row["frames"]
                or target["exact_residual"] is not True
                or [row["comparison"][k]["outside"] for k in prior.REPLAY] != [0, 0, OUTSIDE[i]]):
            raise ValueError("Wrong protected control or physical recording")
        old = None
        if i < 4:
            filename = f"recording-{i}.json"
            path = result.parent / filename
            old = read(path)
            if (sha(path) != history["files"][filename] or old["earlier"] != item or old["plan_sha256"] != PREVIOUS
                    or old["input_sha256"] != row["input_sha256"] or old["index"] != i
                    or old["comparison"]["repaired"]["outside"] != RULE["prior_repaired"][i]):
                raise ValueError("First repair control missing")
        references.append((row, target, old))
    return plan, references


def check_receipt(record, index, side, reference, old):
    """Require both historical waveforms and the unchanged first repair."""
    n = FRAMES[index]
    blocks = math.ceil(n/playback.WIDTH)
    original = record["transport"]
    rejected = original["rejected"]
    methods = record["methods"]
    if (original["frames"] != n or not 0 <= rejected <= blocks or record["blocks"] != blocks
            or not record["respected_prior"] or not 0 <= record["first_recoveries"] <= rejected
            or set(methods) != set(playback.step.MODES) or set(record["outputs"]) != set(playback.ARMS)
            or record["index"] != index or record["input_sha256"] != reference["input_sha256"]):
        raise ValueError("Unexpected recovery coverage")
    if original["bytes"] != sum(np.dtype(dt).itemsize * math.prod(dims)
                                for dt, dims in playback.layouts(n, rejected).values()):
        raise ValueError("Unexpected transport size")
    for entry in methods.values():
        if (not 0 <= entry["changed"] <= entry["recovered"] <= rejected-record["first_recoveries"]
                or entry["exact_checks"] != 8*entry["recovered"]
                or not 0. <= entry["peak_move"] <= playback.step.CAP):
            raise ArithmeticError("An ineligible continuation was accepted")
    for item in record["outputs"].values():
        if (not item["exact_residual"] or item["blocks"] != blocks or item["inequalities"] != 8*blocks
                or not 0 <= item["changes"] <= blocks or len(item["hashes"]) != 4):
            raise ArithmeticError("Missing waveform certificate")
    if side not in ("native", "cuda"):
        raise ValueError("Unrecognized comparison device")
    if side == "native" and record["outputs"]["inward"]["hashes"] != reference["native_sha256"]["inward"]:
        raise ArithmeticError("Native history changed")
    if old is not None:
        previous = old[side]
        if (rejected != previous["fallbacks"] or record["first_recoveries"] != previous["recovered"]
                or record["outputs"]["inward"]["changes"] != previous["original_changes"]
                or record["outputs"]["repaired"]["changes"] != previous["final_changes"]
                or record["outputs"]["repaired"]["hashes"] != previous["hashes"]):
            raise ArithmeticError("A previous full-length result changed")


def measure(dry, controls, device, index, references):
    reference, _, old = references[index]
    if native.digest(dry) != reference["input_sha256"]:
        raise ValueError("Physical input changed")
    bank, metadata = playback.compact(dry, controls, device)
    metadata.update(index=index, input_sha256=reference["input_sha256"], outputs={})
    for arm in playback.ARMS:
        audio = playback.expand(bank, arm)
        metadata["outputs"][arm] = playback.certify(dry, controls["released"], audio)
        del audio
    check_receipt(metadata, index, "native" if device == "cpu" else "cuda", reference, old)
    return bank, metadata


def prepare(previous, frozen, index):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or torch.cuda.is_available():
        raise RuntimeError("Reference rendering requires a CUDA-hidden ONNX worker")
    if type(index) is not int or not 0 <= index < len(CASES):
        raise ValueError("Unknown native recording")
    plan, references = validate(previous, frozen)
    row = references[index][0]
    dry = source.get_audio(plan, *CASES[index])
    if native.digest(dry) != row["input_sha256"]:
        raise ValueError("Wrong physical recording")
    controls, certificates = native.render(dry, previous, PREVIOUS)
    allowed(plan)
    source.verify_native(controls, row)
    if certificates != row["bounds"]:
        raise ArithmeticError("Earlier reference certificates changed")
    bank, metadata = measure(dry, controls, "cpu", index, references)
    allowed(plan)
    return bank, metadata


def transfer(pipe, bank, expected):
    if playback.descriptor(bank) != expected:
        raise ArithmeticError("Reference changed before transfer")
    for key in playback.PAYLOAD:
        view = memoryview(bank[key].reshape(-1)).cast("B")
        while view:
            size = pipe.write(view)
            if not size:
                raise EOFError("Interrupted reference transfer")
            view = view[size:]


def receive(pipe, expected):
    bank = {}
    for key, (dtype, shape) in playback.layouts(expected["frames"], expected["rejected"]).items():
        value = np.empty(shape, dtype=dtype)
        view = memoryview(value.reshape(-1)).cast("B")
        while view:
            size = pipe.readinto(view)
            if not size:
                raise EOFError("Incomplete reference waveform or decisions")
            view = view[size:]
        bank[key] = value
    if playback.descriptor(bank) != expected:
        raise ArithmeticError("Reference changed during transfer")
    return bank
