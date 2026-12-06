#!/usr/bin/env python3
"""Export authenticated independent EMA models and native plugin parity fixtures.

The output is experimental. Use the state inventory recorded in model.json. Distribute
the matching source package, including training, with any candidate handoff.
"""
import argparse
import json
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from stemgenrt import checkpoint as ck
from stemgenrt.bass_mask_pilot import ARMS as MASK_ARMS, assemble_endpoint as assemble_mask_endpoint
from stemgenrt.joint_residual_heads import RECIPE as JOINT_RECIPE, assemble_joint_endpoints
from stemgenrt.joint_teacher_training import RECIPE as TEACHER_RECIPE, load_endpoint as load_teacher_endpoint
from stemgenrt.bass_interpolation import interpolate_bass_emas
from stemgenrt.bass_replicate_average import average_bass_replicates, average_bass_sampling_runs
from stemgenrt.independent import IndependentStems, SOURCE_ORDER
from stemgenrt.independent_export import export_fp32
from examples.native_independent.prepare import load_endpoint


def write(path, value):
    with Path(path).open("x") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


def native_fixture(model, output, report, checkpoints):
    """Use the original PyTorch models, never ONNX output, as the oracle."""
    lengths = [1, 127, 128, 129, 255, 256, 257, 16521]
    rng = np.random.default_rng(20261010)
    path = output / "independent-pytorch.bin"
    with path.open("xb") as stream, torch.inference_mode():
        stream.write(b"SGRTG001" + struct.pack("<I", len(lengths)))
        for frames in lengths:
            audio = rng.normal(0, .08, (2, frames)).astype(np.float32)
            phase = np.arange(frames, dtype=np.float64) / 44100
            audio += (.1 * np.sin(2*np.pi*np.array([47., 251.])[:, None]*phase)).astype(np.float32)
            # Pad a partial hop once, then submit precisely one zero flush hop.
            padded = np.pad(audio, ((0, 0), (0, (-frames) % 128 + 128)))
            state, emitted = None, []
            for start in range(0, padded.shape[1], 64*128):
                result = model.render(torch.from_numpy(padded[None, :, start:start+64*128].copy()), state)
                state = result.state
                emitted.append(result.deployed[0].numpy())
            aligned = np.concatenate(emitted, axis=-1)[..., 128:128+frames]
            assert aligned.shape == (4, 2, frames) and np.isfinite(aligned).all()
            stream.write(struct.pack("<I", frames))
            stream.write(audio.astype("<f4").tobytes())
            stream.write(aligned.astype("<f4").tobytes())
    bass_role = checkpoints.get("bass", {}).get("role")
    reference = {
        "interpolated_inference": "Independent native PyTorch models with interpolated Bass, zero state, one graph flush and exact partial-EOF crop",
        "balanced_sampling_average_inference": "Independent native PyTorch models with four matched Bass sampling endpoints, zero state, one graph flush and exact partial-EOF crop",
        "replicate_average_inference": "Independent native PyTorch models with averaged Bass replicates, zero state, one graph flush and exact partial-EOF crop",
        "paired_mask_inference": "Independent native PyTorch models with final trained Bass output heads, zero state, one graph flush and exact partial-EOF crop",
        "joint_teacher_inference": "Native jointly trained heads with physical residual, zero state, one flush and exact EOF crop",
        "joint_mask_inference": "Independent native PyTorch specialists with jointly trained output heads, zero state, one graph flush and exact partial-EOF crop",
    }.get(bass_role, "Independent native PyTorch EMA models; zero state, one graph flush, exact partial-EOF crop")
    if "filter" in checkpoints.get("bass", {}):
        reference = "Native PyTorch specialists with the trained Bass correction, carried gain and stereo FIR history"
    elif getattr(model, "bass_gate", None) is not None:
        reference = "Native PyTorch specialists with a fitted hop-local Bass correction and physical residual Other"
    if getattr(model,"context_readout",None) is not None:
        reference = "Native PyTorch causal waveform correction with physical output alignment and six preceding mixture hops"
    if getattr(model,"spectral_readout",None) is not None:
        reference = "Native PyTorch source-spectrum correction with carried mixture and stem history"
    if getattr(model,"spectral_confidence",None) is not None:
        reference = "Native PyTorch source-spectrum correction gated by the three aligned specialist memories"
    if "fader_training" in checkpoints.get("bass", {}):
        reference = "Fader-trained PyTorch specialists with a carried Bass FIR, one flush and exact residual Other"
    if "source_consistency" in checkpoints.get("bass", {}):
        reference = "PyTorch Bass head trained on controlled instrument transforms, with its carried FIR and residual Other"
    write(output / "independent-pytorch.json", {
        "format": "SGRTG001: LE uint32 case count, then LE uint32 frames, input[2,T], deployed[4,2,T] LE float32",
        "fixture_sha256": ck.file_sha256(path), "generator_sha256": ck.file_sha256(__file__),
        "deployment_graph_sha256": report["onnx_sha256"], "model_state_sha256": report["weight_sha256"],
        "checkpoints": checkpoints, "state_names": report["interface"]["state_names"],
        "state_shapes": report["interface"]["input_shapes"][1:], "frames": lengths,
        "sample_rate": 44100, "hop": 128, "source_order": list(SOURCE_ORDER),
        "runtime_inference_used": False,
        "reference": reference})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-updates", type=int, required=True)
    parser.add_argument("--bass-agreement-gate", nargs=3, metavar=("WEIGHTS", "SHA256", "ARM"),
                        help="Apply an authenticated conditional, scalar, or filtered fitted Bass correction")
    parser.add_argument("--bass-blend-parent", type=Path, help="Frozen Bass EMA that initialized the continuation")
    parser.add_argument("--bass-blend-parent-sha256", help="Expected SHA-256 of the parent Bass checkpoint")
    parser.add_argument("--bass-trained-fraction", type=float, help="Fraction of the continuation in the parameter interpolation")
    parser.add_argument("--bass-replicate-checkpoint", type=Path, help="Second matched training run for an equal average of the two final Bass EMAs")
    parser.add_argument("--bass-replicate-sha256", help="Expected SHA-256 of the second full Bass training checkpoint")
    parser.add_argument("--bass-sampling-parent", nargs=2, action="append", metavar=("CHECKPOINT", "SHA256"),
                        help="Additional Bass checkpoint and digest for a two-stream fixed/alternating average; supply three times")
    parser.add_argument("--bass-mask-pilot", nargs=3, metavar=("CHECKPOINT", "SHA256", "ARM"),
                        help="Final paired output-head checkpoint, digest and supervised or student arm")
    parser.add_argument("--vocal-low-rate-repeat", nargs=5,
                        metavar=("ORIGINAL", "ORIGINAL_SHA256", "REPEAT", "REPEAT_SHA256", "ARM"),
                        help="Use the original or repeated low-rate vocal EMA, or their parameter midpoint")
    bass_response = parser.add_mutually_exclusive_group()
    bass_response.add_argument("--source-consistency", nargs=3, metavar=("CHECKPOINT","SHA256","ARM"),
                               help="Export one Bass arm trained on independent source transformations")
    bass_response.add_argument("--fader-null", nargs=3, metavar=("CHECKPOINT","SHA256","ARM"),
                        help="Export the matched supervised or difference Bass-fader fine-tune")
    parser.add_argument("--bass-vocal-coupling",nargs=3,metavar=("CHECKPOINT","SHA256","ARM"),
                        help="Load the two simultaneously trained Bass and Vocals output heads")
    parser.add_argument("--drum-waveform-gains", nargs=3, metavar=("WEIGHTS","SHA256","ARM"),
                        help="Fold a shared or per-basis fitted gain into the original drum waveform decoder")
    parser.add_argument("--vocal-offline-teacher", nargs=3, metavar=("CHECKPOINT", "SHA256", "ARM"),
                        help="Use a full-network vocal EMA trained on ground truth or with HDemucs supervision")
    parser.add_argument("--vocal-polarity-encoder", nargs=3, metavar=("WEIGHTS", "SHA256", "ARM"),
                        help="Apply fitted or exact polarity attenuation to the original vocal encoder")
    parser.add_argument("--vocal-symmetry-heads", nargs=3, metavar=("CHECKPOINT","SHA256","ARM"),
                        help="Apply a single-pass vocal readout trained with native or four-view supervision")
    parser.add_argument("--vocal-objective-transport", nargs=5,
                        metavar=("PHYSICAL", "SHA_PHYSICAL", "REFERENCE", "SHA_REFERENCE", "ARM"),
                        help="Apply the matched physical-minus-reference weight difference to the common vocal midpoint")
    parser.add_argument("--vocal-residual-endpoint", nargs=3, metavar=("CHECKPOINT", "SHA256", "ARM"),
                        help="Use the full reference or physical Other vocal training endpoint")
    parser.add_argument("--vocal-mask-calibration", nargs=3, metavar=("WEIGHTS", "SHA256", "ARM"),
                        help="Fold trained vocal_fit or joint_fit coefficients onto the matched vocal midpoint")
    parser.add_argument("--vocal-average-weights", nargs=3, metavar=("WEIGHTS", "SHA256", "ARM"),
                        help="Apply a fitted vocal continuation average after preparing the registered Bass and Drums")
    parser.add_argument("--vocal-continuation", action="append", nargs=3, metavar=("RECIPE", "CHECKPOINT", "SHA256"),
                        help="A full training endpoint used by the fitted vocal average; supply all four recipes")
    parser.add_argument("--spectral-confidence", nargs=3, metavar=("CHECKPOINT","SHA256","ARM"),
                        help="Use the matched positive or signed confidence gate with its real spectral gain checkpoint")
    parser.add_argument("--spectral-readout", nargs=3, metavar=("CHECKPOINT","SHA256","ARM"),
                        help="Use a GPU-trained gain or phase-aware spectral reassignment model")
    parser.add_argument("--context-readout", nargs=3, metavar=("CHECKPOINT","SHA256","ARM"),
                        help="Load the authenticated current-hop or causal-context waveform readout")
    parser.add_argument("--bounded-readout", nargs=3, metavar=("CHECKPOINT","SHA256","ARM"),
                        help="Apply a GPU-fitted shared or subband bounded readout to its three original peers")
    parser.add_argument("--joint-teacher-heads", nargs=3, metavar=("CHECKPOINT", "SHA256", "ARM"),
                        help="Apply trained joint reference or distilled output heads to matching parents")
    parser.add_argument("--joint-residual-heads", nargs=3, metavar=("CHECKPOINT", "SHA256", "ARM"),
                        help="Final three-specialist head checkpoint, digest and bass_only or all_stems arm")
    for source in SOURCE_ORDER[:3]:
        parser.add_argument("--"+source+"-checkpoint", type=Path, required=True)
        parser.add_argument("--"+source+"-sha256", required=True)
        parser.add_argument("--"+source+"-updates", type=int,
                            help="Expected current-stage updates for this stem; overrides --expected-updates")
        parser.add_argument("--"+source+"-parent-updates", type=int, default=0,
                            help="Expected training updates before this stem's current stage (default: 0)")
    args = parser.parse_args()
    if args.output.exists() or args.expected_updates <= 0:
        parser.error("Require a new output directory and positive expected updates")
    blend_options = (args.bass_blend_parent, args.bass_blend_parent_sha256, args.bass_trained_fraction)
    if any(x is not None for x in blend_options) and any(x is None for x in blend_options):
        parser.error("Bass interpolation requires the parent checkpoint, its SHA-256 and the trained fraction")
    if (args.bass_replicate_checkpoint is None) != (args.bass_replicate_sha256 is None):
        parser.error("Bass replicate averaging requires the second checkpoint and its SHA-256")
    if args.bass_sampling_parent is not None and len(args.bass_sampling_parent) != 3:
        parser.error("Supply exactly three additional Bass sampling parents")
    if args.bass_mask_pilot is not None and args.bass_mask_pilot[2] not in MASK_ARMS:
        parser.error("Bass mask pilot arm must be supervised or student")
    if args.vocal_low_rate_repeat and (args.vocal_average_weights or args.vocal_low_rate_repeat[-1] not in ("original", "repeat", "midpoint")):
        parser.error("Choose one low-rate vocal endpoint or the matched midpoint")
    if args.bass_vocal_coupling:
        incompatible=(args.vocal_average_weights,args.vocal_low_rate_repeat,args.vocal_residual_endpoint,
                      args.vocal_mask_calibration,args.vocal_objective_transport,args.vocal_symmetry_heads,
                      args.vocal_polarity_encoder,args.vocal_offline_teacher,args.joint_teacher_heads,
                      args.joint_residual_heads,args.vocal_continuation,args.bass_mask_pilot,args.drum_waveform_gains)
        if (any(incompatible) or args.bass_vocal_coupling[-1] not in ("separate","coupled")
                or not args.bass_agreement_gate or args.bass_agreement_gate[-1]!="filtered"):
            parser.error("Coupled Bass and Vocal training requires its original three peers, fitted filter and matched arm")
    if args.drum_waveform_gains:
        other_models = (args.vocal_average_weights,args.vocal_low_rate_repeat,args.vocal_residual_endpoint,
                        args.vocal_mask_calibration,args.vocal_objective_transport,args.vocal_symmetry_heads,
                        args.vocal_polarity_encoder,args.vocal_offline_teacher,args.joint_teacher_heads,
                        args.joint_residual_heads,args.vocal_continuation,args.bass_mask_pilot)
        if (any(other_models) or args.drum_waveform_gains[-1] not in ("scalar","basis")
                or not args.bass_agreement_gate or args.bass_agreement_gate[-1] != "filtered"):
            parser.error("Drum waveform gains require the original Drums and Vocals, fitted Bass and registered arm")
    if args.vocal_offline_teacher:
        others = (args.vocal_average_weights, args.vocal_low_rate_repeat, args.vocal_residual_endpoint,
                  args.vocal_mask_calibration, args.vocal_objective_transport, args.vocal_symmetry_heads,
                  args.vocal_polarity_encoder, args.joint_teacher_heads, args.joint_residual_heads, args.vocal_continuation)
        if (any(others) or args.vocal_offline_teacher[-1] not in ("reference", "distilled")
                or not args.bass_agreement_gate or args.bass_agreement_gate[-1] != "filtered"):
            parser.error("The vocal teacher comparison requires the original voice, its filtered Bass and a trained arm")
    if args.vocal_polarity_encoder:
        others = (args.vocal_average_weights, args.vocal_low_rate_repeat, args.vocal_residual_endpoint,
                  args.vocal_mask_calibration, args.vocal_objective_transport, args.vocal_symmetry_heads,
                  args.joint_teacher_heads, args.joint_residual_heads, args.vocal_continuation)
        if (any(others) or args.vocal_polarity_encoder[-1] not in ("fitted", "exact")
                or not args.bass_agreement_gate or args.bass_agreement_gate[-1] != "filtered"):
            parser.error("The vocal encoder fit requires its original voice, filtered Bass and registered arm")
    if args.vocal_symmetry_heads and (args.vocal_average_weights or args.vocal_low_rate_repeat
            or args.vocal_residual_endpoint or args.vocal_mask_calibration or args.vocal_objective_transport
            or args.vocal_symmetry_heads[-1] not in ("reference","distilled")
            or not args.bass_agreement_gate or args.bass_agreement_gate[-1]!="filtered"):
        parser.error("The single-pass vocal student requires its original voice, filtered Bass and matched training arm")
    if args.vocal_objective_transport and (not args.vocal_low_rate_repeat or args.vocal_low_rate_repeat[-1] != "midpoint"
            or args.vocal_mask_calibration or args.vocal_residual_endpoint or args.vocal_objective_transport[-1] not in ("forward", "half", "reverse")
            or not args.bass_agreement_gate or args.bass_agreement_gate[-1] != "filtered"):
        parser.error("Objective transport requires the common vocal midpoint, filtered Bass, both trained objectives and one contrast")
    if args.vocal_residual_endpoint and (not args.vocal_low_rate_repeat or args.vocal_low_rate_repeat[-1] != "midpoint"
            or args.vocal_mask_calibration or args.vocal_residual_endpoint[-1] not in ("physical", "reference")
            or not args.bass_agreement_gate or args.bass_agreement_gate[-1] != "filtered"):
        parser.error("Vocal residual training requires its matched midpoint, filtered Bass and training arm")
    if args.vocal_mask_calibration and (not args.vocal_low_rate_repeat or args.vocal_low_rate_repeat[-1] != "midpoint"
                                        or args.vocal_mask_calibration[-1] not in ("vocal_fit", "joint_fit")):
        parser.error("Vocal mask calibration requires a matched midpoint and a supported fitting objective")
    if bool(args.vocal_continuation) != bool(args.vocal_average_weights):
        parser.error("Supply the vocal weights and their four continuation checkpoints together")
    if args.joint_teacher_heads is not None:
        if args.joint_teacher_heads[2] not in TEACHER_RECIPE.arms:
            parser.error("Joint teacher arm must be reference or distilled")
        if any(v is not None for v in (args.bass_mask_pilot, args.joint_residual_heads)):
            parser.error("Choose a single trained output-head checkpoint")
    if args.joint_residual_heads is not None and args.joint_residual_heads[2] not in JOINT_RECIPE.arms:
        parser.error("Joint residual mask arm must be bass_only or all_stems")
    if sum(value is not None for value in (args.bass_replicate_checkpoint, args.bass_blend_parent,
                                           args.bass_sampling_parent, args.bass_mask_pilot, args.joint_residual_heads)) > 1:
        parser.error("Choose a single Bass parameter-averaging method or a paired mask endpoint")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert not torch.cuda.is_initialized()
    children, checkpoints = {}, {}
    for source in SOURCE_ORDER[:3]:
        path, digest = getattr(args, source+"_checkpoint"), getattr(args, source+"_sha256")
        updates = getattr(args, source+"_updates")
        updates = args.expected_updates if updates is None else updates
        parent_updates = getattr(args, source+"_parent_updates")
        if updates <= 0 or parent_updates < 0:
            parser.error("Require positive stem updates and nonnegative parent updates")
        child = load_endpoint(path, digest, source, updates, expected_parent_updates=parent_updates)
        children[source] = child.eval().requires_grad_(False)
        checkpoints[source] = {"sha256": digest, "role": "ema", "updates": updates,
            "parent_updates": parent_updates, "total_updates": child.provenance["training_updates"],
            "state_sha256": ck.state_sha256(child.state_dict()),
            "ema_parameters_sha256": ck.state_sha256(dict(child.named_parameters()))}
    if args.bass_blend_parent is not None:
        parent = ck.load_model(args.bass_blend_parent, expected_sha256=args.bass_blend_parent_sha256, role="ema")
        continued = checkpoints["bass"]
        bass = interpolate_bass_emas(parent, children["bass"], trained_fraction=args.bass_trained_fraction)
        children["bass"] = bass
        checkpoints["bass"] = {"role": "interpolated_inference", "updates": continued["updates"],
            "parent_updates": continued["parent_updates"], "total_updates": continued["total_updates"],
            "parent_checkpoint_sha256": args.bass_blend_parent_sha256, "continuation_checkpoint": continued,
            "interpolation": bass.provenance["bass_ema_interpolation"], "state_sha256": ck.state_sha256(bass.state_dict())}
    if args.bass_replicate_checkpoint is not None:
        first = checkpoints["bass"]
        bass = average_bass_replicates(args.bass_checkpoint, args.bass_replicate_checkpoint,
                                      first_sha256=args.bass_sha256, second_sha256=args.bass_replicate_sha256)
        children["bass"] = bass
        checkpoints["bass"] = {"role": "replicate_average_inference", "updates": first["updates"],
            "parent_updates": first["parent_updates"], "total_updates": first["total_updates"],
            "replicate_average": bass.provenance["bass_replicate_average"], "state_sha256": ck.state_sha256(bass.state_dict())}
    if args.bass_sampling_parent is not None:
        first = checkpoints["bass"]
        bass = average_bass_sampling_runs([(args.bass_checkpoint, args.bass_sha256), *args.bass_sampling_parent])
        children["bass"] = bass
        checkpoints["bass"] = {"role": "balanced_sampling_average_inference", "updates": first["updates"],
            "parent_updates": first["parent_updates"], "total_updates": first["total_updates"],
            "sampling_average": bass.provenance["bass_sampling_average"], "state_sha256": ck.state_sha256(bass.state_dict())}
    if args.bass_mask_pilot is not None:
        path, digest, arm = args.bass_mask_pilot
        parents = {s: row["sha256"] for s, row in checkpoints.items()}
        bass = assemble_mask_endpoint(children["bass"], path, digest, arm, parents)
        children["bass"] = bass
        provenance = bass.provenance["bass_mask_pilot"]
        checkpoints["bass"] = {"role": "paired_mask_inference", "updates": provenance["updates"],
            "parent_updates": bass.provenance["parent_training_updates"], "total_updates": bass.provenance["training_updates"],
            "paired_training": provenance, "state_sha256": ck.state_sha256(bass.state_dict())}
    if args.joint_residual_heads is not None:
        path, digest, arm = args.joint_residual_heads
        parents = {s: row["sha256"] for s, row in checkpoints.items()}
        trained = assemble_joint_endpoints(torch.nn.ModuleDict(children), path, digest, arm, parents)
        for s,child in trained.items():
            children[s] = child
            provenance = child.provenance["joint_residual_heads"]
            checkpoints[s] = {"role": "joint_mask_inference", "updates": provenance["updates"],
                "parent_updates": child.provenance["parent_training_updates"], "total_updates": child.provenance["training_updates"],
                "joint_training": provenance, "state_sha256": ck.state_sha256(child.state_dict())}
    if args.joint_teacher_heads is not None:
        path, digest, arm = args.joint_teacher_heads
        trained = load_teacher_endpoint(torch.nn.ModuleDict(children), path, digest, arm)
        for s, child in trained.items():
            provenance = child.provenance["joint_teacher_heads"]
            checkpoints[s] = {"role": "joint_teacher_inference", "updates": provenance["updates"],
                "parent_updates": child.provenance["parent_training_updates"], "total_updates": child.provenance["training_updates"],
                "starting_checkpoint": checkpoints[s], "joint_training": provenance, "state_sha256": ck.state_sha256(child.state_dict())}
            children[s] = child
    gate = None
    if args.bass_agreement_gate is not None:
        from stemgenrt.bass_agreement import load_gate
        path, digest, role = args.bass_agreement_gate
        fitted_role = "conditional" if role == "filtered" else role
        fitted = load_gate(path, digest, fitted_role, {s: r["state_sha256"] for s, r in checkpoints.items()})
        checkpoints["bass"]["agreement_gate"] = {"weights_sha256": digest, "arm": role, **fitted.specification()}
        if role == "filtered":
            from stemgenrt.filtered_bass import FilteredBassSeparator
            children["bass"] = FilteredBassSeparator(children["bass"], fitted)
            checkpoints["bass"]["base_state_sha256"] = checkpoints["bass"]["state_sha256"]
            checkpoints["bass"]["state_sha256"] = ck.state_sha256(children["bass"].state_dict())
            checkpoints["bass"]["filter"] = children["bass"].correction.specification()
        else:
            gate = fitted
    if args.vocal_average_weights:
        from stemgenrt import vocal_continuation_average as vocal
        path, digest, arm = args.vocal_average_weights
        data = {name: {"path": file, "sha256": h} for name, file, h in args.vocal_continuation}
        if len(args.vocal_continuation) != len(vocal.RECIPES) or set(data) != set(vocal.RECIPES):
            parser.error("Each of the four registered vocal recipes must appear once")
        if ck.file_sha256(path) != digest:
            parser.error("The sealed vocal calibration checksum differs")
        context = {s: ck.state_sha256(m.state_dict()) for s,m in children.items()}
        if gate is not None or json.loads(Path(path).read_bytes())["context_states"] != context:
            parser.error("Vocal calibration requires its original Drums, filtered Bass and Vocals")
        voice = vocal.deploy(children["vocals"], data, path, digest, arm)
        children["vocals"] = voice
        checkpoints["vocals"] = {"role": "vocal_continuation_average", "updates": 0,
            "starting_checkpoint": checkpoints["vocals"], "parent_updates": voice.provenance["training_updates"],
            "total_updates": voice.provenance["training_updates"], "average": voice.provenance["vocal_continuation_average"],
            "state_sha256": ck.state_sha256(voice.state_dict())}
    if args.vocal_low_rate_repeat:
        from stemgenrt.vocal_low_rate_repeat import load_endpoints
        path_a, sha_a, path_b, sha_b, arm = args.vocal_low_rate_repeat
        refs = {"original": {"path": path_a, "sha256": sha_a}, "repeat": {"path": path_b, "sha256": sha_b}}
        models, identities = load_endpoints(children["vocals"], refs)
        if arm == "midpoint":
            from stemgenrt import vocal_mask_calibration as calibration
            voice = calibration.midpoint(models)
            updates = 0
        else:
            voice = models[arm]
            updates = identities[arm]["updates"]
        parent_count = voice.provenance["training_updates"] if arm == "midpoint" else children["vocals"].provenance["training_updates"]
        checkpoints["vocals"] = {"role": "low_rate_vocal_" + arm, "updates": updates,
            "parent_updates": parent_count,
            "total_updates": voice.provenance["training_updates"], "state_sha256": ck.state_sha256(voice.state_dict()),
            "starting_checkpoint": checkpoints["vocals"], "matched_training": identities}
        if args.vocal_mask_calibration:
            if gate is not None:
                parser.error("Vocal calibration requires its fitted Bass peer inside the Bass specialist")
            weights, digest, fit_arm = args.vocal_mask_calibration
            peers = {s: ck.state_sha256(children[s].state_dict()) for s in ("drums", "bass")}
            voice = calibration.deploy(voice, identities, peers, weights, digest, fit_arm)
            checkpoints["vocals"].update(role="vocal_mask_calibration", state_sha256=ck.state_sha256(voice.state_dict()),
                                          mask_calibration=voice.provenance["vocal_mask_calibration"])
        if args.vocal_residual_endpoint:
            from stemgenrt import vocal_residual_training
            path, digest, role = args.vocal_residual_endpoint
            peers = {s: ck.state_sha256(children[s].state_dict()) for s in ("drums", "bass")}
            voice, identity = vocal_residual_training.load_endpoint(voice, identities, peers, path, digest, role)
            checkpoints["vocals"] = {"role": "vocal_residual_" + role, "updates": identity["updates"],
                "parent_updates": identity["parent_updates"], "total_updates": voice.provenance["training_updates"],
                "state_sha256": identity["state_sha256"], "starting_checkpoint": checkpoints["vocals"],
                "matched_training": identity}
        if args.vocal_objective_transport:
            from stemgenrt import vocal_objective_transport
            physical, hp, reference, hr, role = args.vocal_objective_transport
            refs = {"physical":{"path":physical,"sha256":hp}, "reference":{"path":reference,"sha256":hr}}
            peers = {s:ck.state_sha256(children[s].state_dict()) for s in ("drums", "bass")}
            trained, matched = vocal_objective_transport.load_pair(voice, identities, peers, refs)
            voice = vocal_objective_transport.compose(voice, trained, matched, role)
            checkpoints["vocals"] = {"role":"vocal_objective_transport", "updates":0,
                "parent_updates":voice.provenance["training_updates"], "total_updates":voice.provenance["training_updates"],
                "state_sha256":ck.state_sha256(voice.state_dict()), "starting_checkpoint":checkpoints["vocals"],
                "contrast":voice.provenance["vocal_objective_transport"]}
        children["vocals"] = voice
    if args.vocal_symmetry_heads:
        from stemgenrt import vocal_symmetry
        path, digest, role = args.vocal_symmetry_heads
        peers = {s:ck.state_sha256(child.state_dict()) for s,child in children.items()}
        voice = vocal_symmetry.deploy(children["vocals"], peers, path, digest, role)
        training = voice.provenance["vocal_symmetry_student"]
        checkpoints["vocals"] = {"role":"vocal_symmetry_"+role, "updates":training["updates"],
            "parent_updates":voice.provenance["parent_training_updates"], "total_updates":voice.provenance["training_updates"],
            "state_sha256":ck.state_sha256(voice.state_dict()), "starting_checkpoint":checkpoints["vocals"], "paired_training":training}
        children["vocals"] = voice
    if args.vocal_polarity_encoder:
        from stemgenrt import vocal_polarity
        path, digest, role = args.vocal_polarity_encoder
        peers = {s: ck.state_sha256(child.state_dict()) for s, child in children.items()}
        voice = vocal_polarity.deploy(children["vocals"], peers, path, digest, role)
        updates = voice.provenance["training_updates"]
        checkpoints["vocals"] = {"role": "vocal_polarity_" + role, "updates": 0, "parent_updates": updates,
            "total_updates": updates, "polarity_fit": voice.provenance["vocal_polarity_encoder"],
            "state_sha256": ck.state_sha256(voice.state_dict()), "starting_checkpoint": checkpoints["vocals"]}
        children["vocals"] = voice
    if args.vocal_offline_teacher:
        from stemgenrt.vocal_teacher_finetune import load_trained
        path, digest, role = args.vocal_offline_teacher
        voice, trained = load_trained(children["vocals"], path, digest, role)
        checkpoints["vocals"] = {"role": "vocal_offline_teacher_" + role, "updates": trained["updates"],
            "parent_updates": trained["parent_updates"], "total_updates": voice.provenance["training_updates"],
            "state_sha256": trained["state_sha256"], "starting_checkpoint": checkpoints["vocals"], "training": trained}
        children["vocals"] = voice
    if args.drum_waveform_gains:
        from stemgenrt import drum_waveform_calibration
        path, digest, arm = args.drum_waveform_gains
        peers = {s:ck.state_sha256(child.state_dict()) for s,child in children.items()}
        drum = drum_waveform_calibration.deploy(children["drums"],peers,path,digest,arm)
        updates = drum.provenance["training_updates"]
        checkpoints["drums"] = {"role":"drum_waveform_"+arm,"updates":0,"parent_updates":updates,"total_updates":updates,
            "state_sha256":ck.state_sha256(drum.state_dict()),"starting_checkpoint":checkpoints["drums"],
            "training":drum.provenance["drum_waveform_calibration"]}
        children["drums"] = drum
    if args.bass_vocal_coupling:
        from stemgenrt import bass_vocal_coupling
        path,digest,arm=args.bass_vocal_coupling
        peers={s:ck.state_sha256(child.state_dict()) for s,child in children.items()}
        starting=torch.nn.ModuleDict({s:children[s] for s in bass_vocal_coupling.STEMS})
        trained=bass_vocal_coupling.deploy(starting,peers,path,digest,arm)
        for source,child in trained.items():
            provenance=child.provenance
            checkpoints[source]={"role":"bass_vocal_"+arm,"updates":bass_vocal_coupling.STEPS,
                "parent_updates":provenance["parent_training_updates"],"total_updates":provenance["training_updates"],
                "training":provenance["bass_vocal_residual_training"],"state_sha256":ck.state_sha256(child.state_dict()),
                "starting_checkpoint":checkpoints[source]}
            children[source]=child
    if args.fader_null:
        from stemgenrt import fader_null, fader_training
        if gate is not None:
            parser.error("Fader-trained heads require the embedded filtered Bass specialist")
        path, digest, arm = args.fader_null
        starting = torch.nn.ModuleDict({s: children[s] for s in fader_null.SOURCES[:3]})
        fitted = fader_training.deploy(starting, path, digest, arm)
        for stem, child in fitted.items():
            info = child.provenance
            checkpoints[stem] = {**checkpoints[stem], "role":"fader_null_"+arm, "starting_checkpoint":checkpoints[stem],
                "updates":fader_training.STEPS, "parent_updates":info["parent_training_updates"],
                "total_updates":info["training_updates"], "state_sha256":ck.state_sha256(child.state_dict()),
                "fader_training":info["fader_training"]}
            children[stem] = child
    if args.source_consistency:
        from stemgenrt import source_consistency_training
        if not args.bass_agreement_gate or args.bass_agreement_gate[-1] != "filtered":
            parser.error("Source consistency uses the original filtered Bass specialist")
        if any((args.bounded_readout,args.context_readout,args.spectral_readout,args.spectral_confidence)):
            parser.error("The fitted source-consistency endpoint has a single Bass head correction")
        path, digest, arm = args.source_consistency
        starting = torch.nn.ModuleDict({s:children[s] for s in ("drums","bass","vocals")})
        fitted = source_consistency_training.deploy(starting,path,digest,arm)
        bass = fitted["bass"]
        info = bass.provenance
        checkpoints["bass"] = {**checkpoints["bass"], "role":"source_consistency_"+arm,
            "starting_checkpoint":checkpoints["bass"], "updates":source_consistency_training.STEPS,
            "parent_updates":info["parent_training_updates"], "total_updates":info["training_updates"],
            "state_sha256":ck.state_sha256(bass.state_dict()), "source_consistency":info["source_consistency"]}
        children["bass"] = bass
    readout=None
    context=None
    spectral=None
    confidence=None
    if args.spectral_confidence and (not args.spectral_readout or args.spectral_readout[2]!="gain"):
        parser.error("Spectral confidence requires its original real-gain readout")
    if sum(bool(x) for x in (args.bounded_readout,args.context_readout,args.spectral_readout))>1:
        parser.error("Choose one shared Bass and Vocal readout")
    if args.bounded_readout or args.context_readout or args.spectral_readout:
        from stemgenrt import bounded_readout,context_readout,spectral_readout
        path,digest,arm=args.bounded_readout or args.context_readout or args.spectral_readout
        peers={s:ck.state_sha256(c.state_dict()) for s,c in children.items()}
        if gate is not None:
            parser.error("The selected output readout requires the embedded filtered Bass peer")
        if args.bounded_readout:
            readout=bounded_readout.deploy(path,digest,arm,peers)
            active=readout
        elif args.context_readout:
            context=context_readout.deploy(path,digest,arm,peers)
            active=context
        else:
            spectral=spectral_readout.deploy(path,digest,arm,peers)
            active=spectral
        for s in ("bass","vocals"):
            checkpoints[s]["shared_output_readout"]=active.specification()
    if args.spectral_confidence:
        from stemgenrt import spectral_confidence
        confidence=spectral_confidence.deploy(*args.spectral_confidence,{**peers,"spectral_gain":args.spectral_readout[1]})
        for s in ("bass","vocals"):
            checkpoints[s]["spectral_confidence"]=confidence.specification()
    model = IndependentStems(**children,bass_gate=gate,bounded_readout=readout,context_readout=context,
                             spectral_readout=spectral,spectral_confidence=confidence)
    args.output.mkdir(parents=True)
    report = export_fp32(model, args.output / "model.onnx")
    write(args.output / "model.json", report)
    write(args.output / "checkpoints.json", checkpoints)
    native_fixture(model, args.output, report, checkpoints)
    files = sorted((ROOT/"stemgenrt").rglob("*.py")) + sorted((ROOT/"stemgenrt").rglob("*.json"))
    files += sorted((ROOT/"configs").glob("*.json"))
    files += [Path(__file__), ROOT/"pyproject.toml", ROOT/"train_streaming.py"]
    write(args.output / "source-bindings.json", {str(p.relative_to(ROOT)): ck.file_sha256(p) for p in files})
    print(json.dumps({"output": str(args.output), "onnx_sha256": report["onnx_sha256"],
        "bytes": report["bytes"], "states": report["state_count"],
        "updates_per_child": {source: row["updates"] for source, row in checkpoints.items()},
        "native_host_qualified": False}), flush=True)


if __name__ == "__main__":
    main()
