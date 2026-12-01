"""Reconstruct and compare full-network vocal fine-tunes from a matched teacher experiment."""
import argparse
from pathlib import Path

from . import checkpoint, data, teacher, vocal_continuation_training as scoring
from . import vocal_symmetry_evaluation as evaluation
from .joint_teacher_training import configure
from .peer_readout_training import allowed, read, record_lock, save, sha
from .vocal_symmetry_training import systems

ARMS = ("reference", "distilled")
STEPS, START = 64, 10400000
CONTRASTS = (("reference","filtered"), ("distilled","filtered"),
             ("distilled","reference"), ("distilled","release"))


def load_trained(parent, path, digest, arm):
    if arm not in ARMS:
        raise ValueError("Unknown full-network vocal training arm")
    state = checkpoint.load_training_checkpoint(path, sha256=digest, device="cpu", restore_rng=False)
    cfg = state.config
    expected = {"model_family":"banded", "target_source":"vocals", "steps":STEPS, "data_start":START,
                "batch_size":16, "crop_samples":264576, "warmup_samples":88064, "lr":3.e-5, "min_lr":3.e-6,
                "warmup":8, "ema_decay":.95, "extra_ordinary_primary_sdr_weight":.2, "seed":20261003,
                "data_seed":60, "precision":"fp32", "vocal_active_probability":.85}
    coefficient = 1. if arm == "distilled" else 0.
    base = checkpoint.state_sha256(parent.state_dict())
    updates = parent.provenance["training_updates"]
    if (any(cfg.get(k) != v for k,v in expected.items()) or cfg.get("teacher_coefficient", 0.) != coefficient
            or any(cfg.get(k, 0.) for k in ("release_margin_weight","residual_other_weight","residual_other_sdr_weight"))
            or cfg.get("auxiliary_weight", .1) != .1 or cfg["root_weights"] != {"musdb18hq_train":.5,"moisesdb_train":.5}
            or state.step != STEPS or state.ema.updates != STEPS or state.ema.decay != .95
            or state.ema.base_state_sha256 != base or state.next_sample_index != START + 16*STEPS
            or state.model.architecture_metadata != parent.architecture_metadata
            or state.model.provenance.get("parent_training_updates") != updates
            or state.model.provenance.get("training_updates") != updates + STEPS):
        raise ValueError("Vocal teacher checkpoint, original network, data cursor or recipe differs")
    teacher.validate_checkpoint(cfg,state.model.provenance)
    voice = state.ema.inference_copy(state.model).eval().requires_grad_(False)
    identity = {"arm":arm,"updates":STEPS,"parent_updates":updates,"checkpoint_sha256":digest,
                "state_sha256":checkpoint.state_sha256(voice.state_dict()),"parent_state_sha256":base,
                "teacher_coefficient":coefficient,"teacher_supervision":teacher.specification(coefficient),
                "data_identity":state.data_identity,"data_range":[START,state.next_sample_index]}
    return voice,identity


def observe(p, digest, output, device, panel, shard):
    tracks, released_bass, drums, bass, parent = systems(p, device)
    if panel == "development":
        source = p["valid"]
        held = data.load_manifest(source["path"], expected_split="valid", expected_sha256=source["sha256"], verify_audio_hashes=False)
        tracks = {t.track_id:t for t in held.tracks}
    seal = output / "endpoint.json"
    end = read(seal)
    if end["plan_sha256"] != digest or end["matched_updates"] != STEPS:
        raise ValueError("A complete matched pair of vocal fine-tunes is required")
    roles = {"filtered":parent}
    for arm in ARMS:
        f = end["checkpoints"][arm]
        voice,identity = load_trained(parent,f["path"],f["sha256"],arm)
        if identity != end["arms"][arm]:
            raise ValueError("Sealed vocal fine-tune differs from its training checkpoint")
        roles[arm] = voice.to(device)
    folder = output / panel / device
    folder.mkdir(parents=True,exist_ok=True)
    seen = set()
    for i,item in enumerate(p[panel]):
        if i % shard[1] != shard[0]:
            continue
        allowed(p)
        f = folder / f"{i:03d}.json"
        ident = dict(item, plan_sha256=digest, endpoint_sha256=sha(seal), device=device)
        with record_lock(f.with_suffix(".lock")):
            if f.is_file():
                row = read(f)
                if any(row.get(k) != v for k,v in ident.items()):
                    raise ValueError("Different registered vocal fine-tune artist observation")
            else:
                track = tracks[item["id"]]
                scoring.check_track(track,item)
                save(f,ident | scoring.measure(p,track,item,(tracks,released_bass,drums,bass,roles),seen,device))
        print(panel,i+1,item["artist"],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("score","report"))
    parser.add_argument("--plan",type=Path,required=True)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--panel",choices=("development","transfer"))
    parser.add_argument("--shard",nargs=2,type=int,default=(0,1),metavar=("INDEX","COUNT"))
    args=parser.parse_args()
    p=read(args.plan)
    if (sha(args.plan)!=args.sha256 or p["schema"]!="vocal-full-network-offline-teacher-v1"
            or p["steps"]!=STEPS or p["data_start"]!=START or p["teacher"]["sha256"]!=teacher.CHECKPOINT_SHA256
            or any(sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Vocal fine-tune plan or bound input changed")
    allowed(p);configure(p["seed"],args.device if args.stage=="score" else "cpu")
    if args.stage=="score":
        if args.panel is None or not 0<=args.shard[0]<args.shard[1]:parser.error("Supply a registered panel and valid shard")
        observe(p,args.sha256,args.output,args.device,args.panel,args.shard)
    else:
        if args.panel is not None or tuple(args.shard)!=(0,1):parser.error("The report covers every registered recording")
        evaluation.report(p,args.sha256,args.output,args.device,roles=("distilled",),contrasts=CONTRASTS)
