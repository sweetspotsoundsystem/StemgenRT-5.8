"""Reflect a fitted vocal objective change across a matched mixed-domain endpoint."""
import argparse
import copy
import math
import os
from pathlib import Path

import torch

from . import accompaniment_invariant_vocals as remix
from . import balanced_residual_vocal_target as balanced
from . import bass_mask_pilot as paired
from . import checkpoint, continued_accompaniment_vocals as continued, fader_null
from . import instrument_vocal_training as studio, parallel_residual_vocals as early
from . import parallel_vocal_regret as scoring, shrinkage_catalogues as catalog
from . import stereo_wiener_training as study
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, record_lock, save, sha
from .prospective_remix_interpolation import subset
from .vocal_symmetry_training import systems


SCHEMA = "reflected-vocal-update-v1"
ORIGIN = "reflected_vocal_update"
SOURCES = ("joint", "ordinary", "balanced")
CANDIDATES = ("reflected", "orthogonal")
ARMS = SOURCES + CANDIDATES
PANELS = ("development", "transfer", "prospective")


def source(plan):
    ref = plan["target_source"]
    for key in ("plan", "checkpoint", "result", "native"):
        if sha(ref[key]) != ref[key + "_sha256"]:
            raise ValueError("A trained endpoint or its evidence changed")
    base = read(ref["plan"])
    if (plan["schema"] != SCHEMA or plan["optimizer_updates"] != 0
            or tuple(plan["objective"]["arms"]) != ARMS or base["schema"] != balanced.RECIPE.schema
            or read(ref["result"])["plan_sha256"] != ref["plan_sha256"]
            or read(ref["native"])["plan_sha256"] != ref["plan_sha256"] or not read(ref["native"])["exact_residual"]
            or any(plan[k] != base[k] for k in ("peers", "teacher_gain", "shrinkage", "early_source", "development", "transfer"))):
        raise ValueError("The reflection requires matched starting weights and source models")
    return base


def endpoints(plan, peers):
    base = source(plan)
    ref = plan["target_source"]
    live = base | {"active_digest": ref["plan_sha256"]}
    models = {"joint": continued.starting(base, peers, schema=balanced.RECIPE.schema)}
    for name, arm in zip(SOURCES[1:], balanced.RECIPE.arms, strict=True):
        models[name] = balanced.deploy(live, peers, ref["checkpoint"], ref["checkpoint_sha256"], arm)["vocals"]
    return models


def matched_parameters(models, names):
    original = models["joint"].state_dict()
    for model in models.values():
        state = model.state_dict()
        if state.keys() != original.keys() or any(
            not torch.equal(value, state[k]) for k, value in original.items() if "vocals." + k not in names
        ):
            raise ValueError("A weight outside the registered vocal family changed")
    return {a: subset(m, names) for a, m in models.items()}


def coefficients(ordinary_squared, objective_squared, inner_product):
    """Return the positive projection coefficient and signed cosine."""
    if not all(math.isfinite(x) for x in (ordinary_squared, objective_squared, inner_product)) or min(ordinary_squared, objective_squared) < 0:
        raise ValueError("Invalid squared norms or inner product")
    beta = max(0., inner_product / objective_squared) if objective_squared else 0.
    cosine = inner_product / (math.sqrt(ordinary_squared) * math.sqrt(objective_squared)) if ordinary_squared and objective_squared else 0.
    return beta, cosine


@torch.no_grad()
def assemble(parts):
    names = tuple(parts["joint"])
    if not names or any(tuple(parts[a]) != names for a in SOURCES):
        raise ValueError("The vocal parameter families differ")
    device = parts["joint"][names[0]].device
    if device.type != "cuda":
        raise RuntimeError("Experimental vocal parameter assembly requires CUDA")
    if any(v.device != device or v.dtype != torch.float32 or v.shape != parts["joint"][k].shape
           for a in SOURCES for k, v in parts[a].items()):
        raise ValueError("Mismatched native vocal tensor")
    flat = {a: torch.cat([parts[a][k].detach().reshape(-1) for k in names]).double() for a in SOURCES}
    training = flat["ordinary"] - flat["joint"]
    objective = flat["balanced"] - flat["ordinary"]
    uu, vv, uv = (x.item() for x in (training.dot(training), objective.dot(objective), training.dot(objective)))
    beta, cosine = coefficients(uu, vv, uv)
    weights = {}
    for arm, scale in zip(CANDIDATES, (1., beta), strict=True):
        values = (flat["ordinary"] - scale * objective).float()
        if not torch.isfinite(values).all():
            raise ArithmeticError("The assembled native weights are not finite")
        chunks = values.split([parts["joint"][k].numel() for k in names])
        weights[arm] = {k: v.reshape_as(parts["joint"][k]).cpu() for k, v in zip(names, chunks, strict=True)}
    geometry = dict(ordinary_update_norm=math.sqrt(uu), objective_update_norm=math.sqrt(vv),
                    inner_product=uv, cosine=cosine, beta=beta, parameter_elements=training.numel())
    return weights, geometry


def payload(path, digest, plan_sha):
    if sha(path) != digest:
        raise ValueError("Changed vocal reflection checkpoint")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved["schema"] != SCHEMA or saved["plan_sha256"] != plan_sha or saved["device"] != "cuda:0"
            or tuple(saved["parameters"]) != CANDIDATES or tuple(saved["sources"]) != SOURCES
            or saved["state_sha256"] != {a: checkpoint.state_sha256(v) for a, v in saved["parameters"].items()}):
        raise ValueError("Mismatched reflection weights or registered sources")
    return saved


def origin(saved, digest, arm):
    return dict(plan_sha256=saved["plan_sha256"], checkpoint_sha256=digest, arm=arm,
                endpoint_states=saved["sources"], coefficient=1. if arm == "reflected" else saved["geometry"]["beta"])


def load(plan, plan_sha, peers, path, digest):
    saved = payload(path, digest, plan_sha)
    models = endpoints(plan, peers)
    names = remix.parameters(peers)
    matched_parameters(models, names)
    if {a: checkpoint.state_sha256(m.state_dict()) for a, m in models.items()} != saved["sources"]:
        raise ValueError("Fitted source weights have changed")
    for a, weights in saved["parameters"].items():
        child = copy.deepcopy(models["ordinary"]).eval().requires_grad_(False)
        paired.apply_heads(child, weights, parameters=lambda model: subset(model, names))
        child.provenance[ORIGIN] = origin(saved, digest, a) | {"parents": plan["peers"]}
        models[a] = child
    return models


def construct(plan, plan_sha, peers, out, replay):
    models = endpoints(plan, peers)
    weights, geometry = assemble(matched_parameters(models, remix.parameters(peers)))
    sources = {a: checkpoint.state_sha256(m.state_dict()) for a, m in models.items()}
    digests = {a: checkpoint.state_sha256(values) for a, values in weights.items()}
    path = out / "reflected.pt"
    if not replay and not path.exists():
        checkpoint._atomic_save(path, dict(schema=SCHEMA, plan_sha256=plan_sha, device="cuda:0", sources=sources,
                                           parameters=weights, state_sha256=digests, geometry=geometry))
    digest = sha(path)
    saved = payload(path, digest, plan_sha)
    if saved["sources"] != sources or saved["state_sha256"] != digests or saved["geometry"] != geometry:
        raise ValueError("The registered GPU did not reconstruct the exact endpoint")
    all_models = load(plan, plan_sha, peers, path, digest)
    states = {a: checkpoint.state_sha256(m.state_dict()) for a, m in all_models.items()}
    endpoint = dict(plan_sha256=plan_sha, checkpoint_sha256=digest, device="cuda:0",
                    states=states, optimizer_updates=0, geometry=geometry)
    if replay:
        if endpoint != read(out / "endpoint.json"):
            raise ValueError("The reconstructed weights differ")
        save(out / "recovery-verification.json", dict(plan_sha256=plan_sha, endpoint_sha256=sha(out / "endpoint.json"),
                                                     states=states, exact_cuda_replay=True))
    else:
        save(out / "endpoint.json", endpoint)


def settings(plan, device):
    base = source(plan)
    ref = plan["shrinkage"]
    return early.load_settings(balanced.previous(base), ref["checkpoint"], ref["checkpoint_sha256"], device)


def streaming_session(plan_path, plan_sha, path, digest, arm, graph, graph_sha, *, trace=None):
    if sha(plan_path) != plan_sha or sha(graph) != graph_sha or arm not in ARMS:
        raise ValueError("Changed reflected vocal playback identity")
    saved = payload(path, digest, plan_sha)
    plan = read(plan_path)
    base = source(plan)
    if arm in SOURCES:
        ref = base["continued_source"] if arm == "joint" else plan["target_source"]
        module = remix if arm == "joint" else balanced
        name = ref["arm"] if arm == "joint" else balanced.RECIPE.arms[SOURCES[1:].index(arm)]
        return module.streaming_session(ref["plan"], ref["plan_sha256"], ref["checkpoint"], ref["checkpoint_sha256"],
                                        name, graph, graph_sha, trace=trace)
    graphs = balanced.previous(base)["parallel_graphs"] | {"donor": {"path": str(graph), "sha256": graph_sha}}
    return early.ParallelSession.from_graphs(graphs, plan["teacher_gain"], settings(plan, "cpu"),
                                            ORIGIN, origin(saved, digest, arm), trace=trace)


def criteria(panels):
    primary = panels["prospective"]
    ordinary = primary["reflected_vs_ordinary"]
    joint = primary["reflected_vs_joint"]
    transfer = panels["transfer"]["reflected_vs_joint"]
    def meets(row, name, minimum):
        value = row[name]["mean"]
        return value is not None and value >= minimum
    checked = (joint, transfer, panels["development"]["reflected_vs_joint"])
    return dict(
        coverage=sum(joint["vocals"]["artists"].values()) >= 72,
        ordinary_vocals=meets(ordinary, "vocals", .006) and ordinary["vocals"]["ci975"][0] > 0,
        ordinary_other=meets(ordinary, "other", -.035), ordinary_four=meets(ordinary, "four_stems", -.008),
        joint_vocals=meets(joint, "vocals", 0.) and joint["vocals"]["ci95"][0] >= -.008,
        joint_other=meets(joint, "other", .012) and joint["other"]["ci95"][0] > 0,
        joint_four=meets(joint, "four_stems", .004) and joint["four_stems"]["ci95"][0] > 0,
        studio=meets(transfer, "vocals", -.004) and meets(transfer, "other", -.005) and meets(transfer, "four_stems", -.003),
        guards=all(row[k]["mean"] is None or meets(row, k, -.050) for row in checked for k in study.KINDS[1:]),
        stems=all(row[k]["mean"] == 0. for row in checked for k in ("drums", "bass")), per_hop_bounds=True,
    )


def report(plan, plan_sha, out):
    pairs = [(a, b) for a in ARMS for b in ("teacher", "parent")]
    pairs += [(a, b) for i, a in enumerate(ARMS) for b in ARMS[:i]] + [("teacher", "parent")]
    panels, files, coverage, certificates = study.summarize_results(plan, plan_sha, out, ARMS, pairs)
    held, counts, records, tails = catalog.summarize(plan, plan_sha, out, ARMS, pairs, labels=("prospective",))
    panels.update(held)
    checks = criteria(panels)
    passed = all(checks.values())
    save(out / "result.json", dict(plan_sha256=plan_sha, endpoint_sha256=sha(out / "endpoint.json"),
         panels=panels, coverage=coverage | counts, files=files | records, certificates=certificates, vocal_tails=tails,
         geometry=read(out / "endpoint.json")["geometry"], optimizer_updates=0,
         criteria={"reflected": checks}, qualified_arms={"reflected": passed}, qualifies=passed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "replay", "score", "report", "export"))
    for k in ("plan", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--panel", choices=PANELS)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--onnx", type=Path)
    args = parser.parse_args()
    plan = read(args.plan)
    if (sha(args.plan) != args.sha256 or plan["score_device"] != "cuda" or (args.panel is not None) != (args.stage == "score")
            or (args.arm is not None) != (args.stage == "export") or (args.onnx is not None) != (args.stage == "export")
            or any(sha(f) != h for f, h in (plan["source_bindings"] | plan["input_bindings"]).items())):
        raise ValueError("Changed assessment sources or stage")
    allowed(plan)
    source(plan)
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    if args.stage == "report":
        report(plan, args.sha256, out)
        return
    if args.stage == "export":
        from .band_export import export_fp32
        peers = fader_null.peer_models(systems(plan, "cpu"))
        model = load(plan, args.sha256, peers, out / "reflected.pt", read(out / "endpoint.json")["checkpoint_sha256"])[args.arm]
        save(args.onnx.with_suffix(".json"), export_fp32(model, args.onnx))
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") != plan["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("The registered GPU is unavailable")
    configure(plan["seed"], "cuda")
    if runtime("cuda") != plan["training_runtime"]:
        raise ValueError("Changed CUDA runtime")
    children = systems(plan, "cuda")
    peers = fader_null.peer_models(children)
    if args.stage in ("prepare", "replay"):
        with record_lock(out / "fit.lock"):
            construct(plan, args.sha256, peers, out, args.stage == "replay")
        return
    device = next(peers.parameters()).device
    models = load(plan, args.sha256, peers, out / "reflected.pt", read(out / "endpoint.json")["checkpoint_sha256"])
    donors = {a: ("parallel", m) for a, m in models.items()}
    knots = settings(plan, device)
    def evaluate(wave, truth, start):
        return scoring.measured(peers, wave, truth, start, device, plan["teacher_gain"], donors, knots)
    if args.panel == "prospective":
        catalog.score_panel(plan, args.sha256, out, args.panel, device, evaluate)
    else:
        studio.score_panel(plan, args.sha256, out, children, args.panel, device, evaluate, interventions=study.views, kinds=study.KINDS)


if __name__ == "__main__":
    main()
