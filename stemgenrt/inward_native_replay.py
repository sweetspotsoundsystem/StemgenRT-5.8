"""Compare all four native and CUDA source estimates on the registered numerical challenges."""
from pathlib import Path

import numpy as np
import torch

from . import accompaniment_invariant_vocals as joint
from . import inward_protection as inward
from . import inward_protection_evaluation as evaluation
from . import offline_ensemble_playback as playback
from . import reverse_context_fusion as fusion
from . import reverse_context_fusion_training as direction
from . import solo_mute_protection as legacy
from .peer_readout_training import allowed, read, save, sha
from .reverse_context_fusion_playback import load_weights


def verify_bounds(mixture, baseline, result):
    count = 0
    for at in range(0, mixture.shape[-1], 1024):
        part = slice(at, at + 1024)
        before = baseline[..., part].astype(np.float64)
        after = result[..., part].astype(np.float64)
        dry = mixture[..., part].astype(np.float64)
        for center in (0.0, dry):
            radius = np.square(before - center).sum((1, 2))
            returned = np.square(after - center).sum((1, 2))
            if np.any(returned > radius + 1e-12 * np.maximum(1.0, radius)):
                raise ArithmeticError("Returned stem exceeds its independent physical bound")
            count += len(radius)
    return count


def _compare_case(wave, host, weights, theta, renderer, sl, prior_hashes, historical_outside):
    """Render one entire physical input on both runtimes and verify its scored center."""
    independent_bounds = 0
    dry = wave.numpy()
    base, extra = fusion.passes(dry, lambda x:playback.stream(host,x), ("reverse",))
    raw = fusion.blend(dry,base,extra["reverse"],weights)
    inputs = [torch.from_numpy(y) for y in (dry,base,raw)]
    native = {"released":base[...,sl], "raw":raw[...,sl]}
    cuda, _, _ = evaluation.evaluate(wave,renderer,theta)
    for arm, processor in (("legacy",legacy.protect),("inward",inward.protect)):
        output, proof = processor(*inputs)
        if proof["violations"]:
            raise ArithmeticError("Failed to certify a native protection block")
        y = output.numpy()
        independent_bounds += verify_bounds(dry, base, y)
        independent_bounds += verify_bounds(dry[:,sl], cuda["released"].cpu().numpy(), cuda[arm].cpu().numpy())
        native[arm] = y[...,sl]
    rows = {}
    for arm, value in cuda.items():
        previous_arm = "protected" if historical_outside is not None and arm=="legacy" else arm
        if historical_outside is None or arm!="inward":
            if direction.tensor_hash(value) != prior_hashes[previous_arm]:
                raise ArithmeticError("CUDA replay differs from its recorded source waveform")
        decoded = native[arm]
        np.testing.assert_array_equal(decoded[3],dry[:,sl]-((decoded[0]+decoded[1])+decoded[2]))
        reference = value.double().cpu().numpy()
        error = abs(decoded.astype(np.float64)-reference)
        count = int((error > 2e-5 + 2e-4*abs(reference)).sum())
        rows[arm] = dict(outside=count, maximum=float(error.max()), samples=int(error.size))
        if historical_outside is not None and arm=="legacy" and count != historical_outside:
            raise ArithmeticError("The historical native discrepancy did not reproduce")
    return rows, independent_bounds


@torch.inference_mode()
def compare_waveforms(plan, digest, directory, *, exposed):
    previous = plan["engineering_source"]
    prior_plan = read(previous["plan"])
    if sha(previous["plan"]) != previous["plan_sha256"]:
        raise ValueError("Changed prior short-window experiment")
    source_directory = Path(previous["plan"]).parent / "records" if exposed else directory
    address = prior_plan["protection_addresses"] if exposed else plan["inward_addresses"]
    if sha(address["path"]) != address["sha256"]:
        raise ValueError("Changed artist challenge")
    enrollment = read(address["path"])["held"]
    old_native = read(previous["native"])
    if sha(previous["native"]) != previous["native_sha256"]:
        raise ValueError("Changed native challenge evidence")
    old_results = read(Path(previous["plan"]).parent/"records/result.json")
    if exposed and sha(Path(previous["plan"]).parent/"records/result.json") != previous["result_sha256"]:
        raise ValueError("Changed reference results")
    reverse = plan["reverse_endpoint"]
    weights = load_weights(reverse["path"],reverse["sha256"],reverse["plan_sha256"],"reverse")
    theta = torch.from_numpy(weights).to("cuda")
    renderer = direction.Renderer(plan)
    source = read(plan["target_source"]["plan"])["continued_source"]
    graph = plan["native_graph"]
    outside = {arm:0 for arm in ("released", "raw", "legacy", "inward")}
    samples = dict.fromkeys(outside, 0)
    evidence = {}
    independent_bounds = 0
    sl = slice(evaluation.START, evaluation.STOP)
    with joint.streaming_session(source["plan"],source["plan_sha256"],source["checkpoint"],source["checkpoint_sha256"],
                                 source["arm"],graph["path"],graph["sha256"],refine_roundoff=True) as host:
        for group, items in enrollment.items():
            item = items[0]
            address = item["offsets"][0]
            row_file = source_directory/group/"000.json"
            if exposed and sha(row_file) != old_results["files"][group+"/000.json"]:
                raise ValueError("Changed reference audio hashes")
            doc = read(row_file)
            if doc["item"] != item or doc["plan_sha256"] != (previous["plan_sha256"] if exposed else digest):
                raise ValueError("Mismatch in the reference artist or plan")
            prior = doc["cuts"][0]
            if prior["offset"] != address:
                raise ValueError("Changed start of numerical test excerpt")
            data = renderer.material(item | {"offset":address})
            cases, checkpoint_hashes = {}, {}
            for kind, wave, _ in evaluation.waveforms(data):
                allowed(plan)
                checkpoint = directory/("native-challenge-exposed" if exposed else "native-challenge-fresh")/group/(kind+".json")
                identity = dict(plan_sha256=digest, endpoint_sha256=reverse["sha256"], artist_file_sha256=sha(row_file),
                                previously_exposed=exposed, artist=item["artist"], offset=address, kind=kind)
                if checkpoint.is_file():
                    completed = read(checkpoint)
                    if any(completed[k]!=v for k,v in identity.items()):
                        raise ValueError("Changed recovered physical native challenge")
                    rows, verified = completed["comparisons"], completed["independent_bounds"]
                else:
                    historical = old_native["clips"][group][kind]["protected"]["outside"] if exposed else None
                    rows, verified = _compare_case(wave,host,weights,theta,renderer,sl,prior["views"][kind]["hashes"],historical)
                    checkpoint.parent.mkdir(parents=True,exist_ok=True)
                    save(checkpoint,identity|dict(comparisons=rows,independent_bounds=verified))
                independent_bounds += verified
                for arm, row in rows.items():
                    outside[arm] += row["outside"]
                    samples[arm] += row["samples"]
                checkpoint_hashes[kind] = sha(checkpoint)
                cases[kind] = rows
            evidence[group] = dict(artist=item["artist"], offset=address, artist_file_sha256=sha(row_file), views=cases, checkpoint_hashes=checkpoint_hashes)
    failures = sum(outside[k] for k in ("released","raw","inward"))
    if exposed and outside["legacy"] != old_native["samples_outside_tolerance"]:
        raise ArithmeticError("Incomplete historical numerical challenge")
    return dict(plan_sha256=digest, previously_exposed=exposed, physical_inputs=sum(len(v["views"]) for v in evidence.values()),
                samples_outside_tolerance=failures, legacy_outside_tolerance=outside["legacy"], outside=outside, samples=samples,
                independent_source_inequalities=independent_bounds, clips=evidence, passes=failures==0)
