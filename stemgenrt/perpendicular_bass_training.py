"""GPU-only supervised training and restart for protected Bass and Other transfers."""
import copy
import hashlib
import os
from pathlib import Path

import torch

from . import checkpoint, feasible_rhythm_data as corpus, feasible_rhythm_training as prior
from . import perpendicular_bass as model, rhythm_frozen as frozen, rhythm_measurements as metrics
from . import rhythm_sum
from .peer_readout_training import allowed, read, save, sha

SCHEMA = "perpendicular-bass-transfer-v1"
SEED = 2026121227
KINDS = ("natural", "other_solo", "bass_solo", "bass_absent", "quiet_backing")
WEIGHTS = (1., .10, .05, .35, .75)
FLOOR = .005
QUIET = .125
BLOCKS = corpus.SCORED // model.BLOCK
DEV = torch.device("cuda:0")
CONFIG = dict(seed=SEED, arms=list(model.ARMS), fit_device="cuda", score_device="cuda",
              optimizer_updates=1120, analytic_fits=0, learning_rate=prior.LR,
              decay=prior.DECAY, ema=prior.EMA, batch_size=2)
TRAINING = dict(samples=[corpus.WARM, corpus.SCORED], kinds=list(KINDS), weights=list(WEIGHTS),
                floor=FLOOR, quiet_gain=QUIET, block=model.BLOCK, taper=model.EDGE, neighbors=9,
                head_widths=[2*model.FEATURES, model.WIDTH, 16, 1], optimizer="AdamW",
                gradient_clip=1., endpoint="ema", checkpoint_period=prior.PERIOD,
                restart_check=2, samples_per_epoch=280, epochs=8)


def bound(ref):
    path = Path(ref["path"])
    if sha(path) != ref["sha256"]:
        raise ValueError("Changed plan or control")
    return read(path)


def validate(p, path, digest):
    if (sha(path) != digest or p != read(path) or p["schema"] != SCHEMA or p["training"] != TRAINING
            or any(p[k] != v for k, v in CONFIG.items())
            or type(p["optimizer_updates"]) is not int or type(p["analytic_fits"]) is not int):
        raise ValueError("Changed correction training plan")
    allowed(p)
    previous = bound(p["comparison_plan"])
    fit = bound(p["training_plan"])
    common = ("models", "teacher_gain", "target_source", "peers", "joint", "filter", "manifest",
              "initial_state_sha256", "training_runtime", "gpu_uuid", "vocal_stream_block_samples",
              "refine_vocal_roundoff", "warmup_samples", "train_scored_samples", "shrinkage")
    recipe = ("fit_songs", "schedule", "order", "forbidden_artists", "excluded")
    if (previous["schema"] != "paired-hop-protection-v2" or previous["optimizer_updates"] != 0
            or fit["schema"] != "reference-weighted-rhythm-v1" or fit["fit_device"] != "cuda"
            or any(p[k] != previous[k] or p[k] != fit[k] for k in common) or any(p[k] != fit[k] for k in recipe)
            or not set(previous["stop_files"] + fit["stop_files"]) <= set(p["stop_files"])
            or p["held"] != previous["held"] or p["vocal_stream_block_samples"] != frozen.BLOCK
            or p["refine_vocal_roundoff"] is not True or p["warmup_samples"] != corpus.WARM
            or p["train_scored_samples"] != corpus.SCORED or p["schedule"] != corpus.schedule(
                p["fit_songs"], set(p["forbidden_artists"]), p["excluded"])
            or p["order"] != corpus.order(p["schedule"]) or len(p["schedule"]) != 280
            or len(p["order"]) != CONFIG["optimizer_updates"]):
        raise ValueError("Changed frozen systems, input clips or training order")
    fitting = p["fit_songs"]
    held = [r for group in p["held"].values() for r in group]
    if ({k:len(v) for k,v in p["held"].items()} != {"studio":40, "commercial":64}
            or len({r["artist"] for r in fitting}) != 70 or len({r["id"] for r in fitting}) != len(fitting)
            or len({r["id"] for r in held}) != 104 or len({r["artist"] for r in held}) != 104
            or any(len(r["offsets"]) != 2 for r in held)
            or any({r[k] for r in held} & {r[k] for r in fitting} for k in ("artist", "id"))):
        raise ValueError("Artist overlap or changed study coverage")


def require_cuda(p):
    allowed(p)
    if p.get("identity_check_only"):
        raise RuntimeError("An identity check cannot authorize an experiment")
    if (not torch.cuda.is_available() or torch.cuda.device_count() != 1
            or os.environ.get("CUDA_VISIBLE_DEVICES") != p["gpu_uuid"]):
        raise RuntimeError("The registered GPU is unavailable")


def physical(media, kind):
    if kind not in KINDS:
        raise ValueError("Unknown training input")
    if kind != "quiet_backing":
        return metrics.intervention(media, kind)
    # Preserve the actual Other waveform. Attenuate all other sources, including mix residual.
    wave = media["other"] + QUIET * (media["mixture"] - media["other"])
    truth = torch.stack([media[s] if s == "other" else QUIET * media[s] for s in metrics.ROLES])
    return wave, truth


@torch.inference_mode()
def render(engine, wave):
    """Use exactly the earlier five specialist calls, omitting two unused reference systems."""
    require_cuda(engine.plan)
    if wave.ndim != 2 or wave.size(0) != 2 or wave.dtype != torch.float32 or wave.device.type != "cpu":
        raise ValueError("Need one physical stereo input")
    (drums, _, bass, _, _), voices, _ = frozen.native.signals(
        engine.peers, wave[None], DEV, engine.plan["teacher_gain"], engine.expert,
        engine.knots, (engine.schedule,), refine_roundoff=True, block=frozen.BLOCK)
    x = wave.unsqueeze(0).to(DEV)
    return x, rhythm_sum.pack(x, drums.to(DEV), bass.to(DEV), voices[engine.schedule].to(DEV))


def moments(dry, stems, change, target, first):
    """Quadratic coefficients of the exact block errors before rounding and fallback."""
    if (target.shape != stems.shape or target.device != stems.device or first < 0
            or first % model.BLOCK or first + corpus.SCORED != dry.size(-1)):
        raise ValueError("The training block grid must follow the exact warmup")
    start = first // model.BLOCK
    h = change[:, start:]
    z = torch.stack((h, -h), 1)
    err = model._blocks((stems[:, (1, 3), :, first:].double() -
                         target[:, (1, 3), :, first:].double()))
    energy = model._energy(err)
    dry_energy = model._energy(model._blocks(dry[..., first:]))
    denom = (energy.sum(-1, keepdim=True) +
             FLOOR * dry_energy.sum(-1)[:, None, None]).clamp_min(1.e-9)
    quadratic = (model._energy(z) / denom).mean(1)
    linear = (2 * (z * err).sum((-1, -2)) / denom).mean(1)
    return torch.stack((quadratic, linear), -1)


@torch.inference_mode()
def measurement(engine, media, kind):
    wave, truth = physical(media, kind)
    dry, stems = render(engine, wave)
    features, h = model.analyze(dry, stems)
    values = moments(dry, stems, h, truth.unsqueeze(0).to(DEV), corpus.WARM)
    if (features.shape != (1, corpus.LENGTH // model.BLOCK, model.FEATURES)
            or values.shape != (1, BLOCKS, 2) or features.device != DEV or values.device != DEV
            or not torch.isfinite(features).all() or not torch.isfinite(values).all()):
        raise ArithmeticError("Invalid training statistics")
    return features, values.float()


def prepare(p, engine):
    """Keep only CUDA features and sufficient statistics. Recover them from the bound audio."""
    groups = {}
    songs = {t["id"]:t for t in p["fit_songs"]}
    for i, entry in enumerate(p["schedule"]):
        groups.setdefault(entry["id"], []).append((i, entry))
    cache = [None] * len(p["schedule"])
    digest = hashlib.sha256()
    for j, (key, group) in enumerate(groups.items(), 1):
        require_cuda(p)
        desc = songs[key] | {"offsets":[r["offset"] for _, r in group]}
        cuts = frozen.read_song(p, engine.tracks, desc, corpus.LENGTH)
        for media, (i, entry) in zip(cuts, group, strict=True):
            if entry["artist"] != desc["artist"] or cache[i] is not None:
                raise ValueError("Unregistered training material")
            pairs = [measurement(engine, media, name) for name in KINDS]
            # The cache is outside inference mode so it can be saved for autograd.
            tensors = {k:torch.cat(list(seq), 0).clone()
                       for k, seq in zip(("features", "moments"), zip(*pairs), strict=True)}
            if any(x.device != DEV or x.is_inference() or x.requires_grad or not torch.isfinite(x).all()
                   for x in tensors.values()):
                raise ArithmeticError("Invalid GPU feature cache")
            cache[i] = tensors
            digest.update(str(i).encode())
            digest.update(checkpoint.state_sha256(tensors).encode())
        print("Features", j, len(groups), torch.cuda.memory_allocated(), flush=True)
    if any(a is None for a in cache):
        raise ValueError("Missing training examples")
    return cache, digest.hexdigest()


def risk(strength, coeff):
    if (strength.ndim != 2 or strength.size(0) != 2 * len(KINDS)
            or strength.size(1) != corpus.LENGTH // model.BLOCK
            or coeff.shape != (strength.size(0), BLOCKS, 2) or coeff.device != strength.device):
        raise ValueError("Expected two artists with all five input conditions")
    g = strength[:, -BLOCKS:]
    cost = (g * (coeff[..., 1] + g * coeff[..., 0])).sum(-1).unflatten(0, (2, len(KINDS)))
    return (cost * cost.new_tensor(WEIGHTS)).sum(-1).mean()


class Training(prior.Training):
    """Keep atomic AdamW and EMA recovery identical to the earlier compact guides."""
    def __init__(self, p):
        require_cuda(p)
        self.p = p
        self.heads = model.heads(DEV)
        self.ema = copy.deepcopy(self.heads).eval().requires_grad_(False)
        self.optimizer = torch.optim.AdamW(self.heads.parameters(), lr=prior.LR, weight_decay=prior.DECAY,
                                           capturable=True, foreach=False, fused=False)
        self.history = []

    def update(self, batch, ids):
        require_cuda(self.p)
        if (any(t.device != DEV for t in batch.values()) or ids != self.p["order"][len(self.history)]
                or any(t.device != DEV for t in self.heads.parameters())
                or any(t.device != DEV for state in self.optimizer.state.values() for t in state.values())):
            raise RuntimeError("Invalid batch, parameters or GPU device")
        self.optimizer.zero_grad(set_to_none=True)
        losses = torch.stack([risk(net(batch["features"]), batch["moments"]) for net in self.heads.values()])
        if not torch.isfinite(losses).all():
            raise ArithmeticError("Nonfinite transfer objective")
        losses.sum().backward()
        norms = [torch.nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True)
                 for m in self.heads.values()]
        if any(t.grad is None or t.grad.device != DEV for t in self.heads.parameters()):
            raise RuntimeError("Missing CUDA gradient")
        require_cuda(self.p)
        self.optimizer.step()
        with torch.no_grad():
            for avg, raw in zip(self.ema.parameters(), self.heads.parameters(), strict=True):
                avg.lerp_(raw, 1. - prior.EMA)
        row = dict(batch=ids, loss=losses.detach().tolist(), norm=torch.stack(norms).tolist(), device="cuda:0")
        self.history.append(row)
        return row


def train(p, digest, out, engine):
    require_cuda(p)
    cache, features = prepare(p, engine)
    identity = dict(schema=SCHEMA, plan_sha256=digest, features_sha256=features,
                    device="cuda:0", peers=p["peers"], runtime=p["training_runtime"])
    state = Training(p)
    current, audit = out/"current.pt", out/"replay.json"
    if current.exists():
        state.load(current, identity, p["order"])
    elif audit.exists():
        raise ValueError("Missing recovery checkpoint")
    if len(state.history) >= 2 and not read(audit)["exact"]:
        raise ValueError("Missing replay evidence")
    for i in range(len(state.history), len(p["order"])):
        require_cuda(p)
        ids = p["order"][i]
        batch = {k:torch.cat([cache[j][k] for j in ids]) for k in cache[0]}
        row = state.update(batch, ids)
        if i == 1:
            replay = Training(p)
            replay.load(current, identity, p["order"])
            repeated = replay.update(batch, ids)
            replay.validate()
            if row != repeated or replay.hashes() != state.hashes():
                raise ArithmeticError("Independent CUDA update replay diverged")
            save(audit, dict(checkpoint_sha256=sha(current), **identity, exact=True, step=2,
                             tensors=replay.hashes(), metrics=repeated))
            del replay
        if i < 2 or (i + 1) % prior.PERIOD == 0 or i + 1 == len(p["order"]):
            require_cuda(p)
            state.save(current, identity)
            print("CUDA", i + 1, row["loss"], flush=True)
    recovered = Training(p)
    recovered.load(current, identity, p["order"])
    receipt = read(audit)
    if (recovered.hashes() != state.hashes() or not receipt["exact"] or receipt["step"] != 2
            or receipt["metrics"] != recovered.history[1] or any(receipt[k] != v for k, v in identity.items())):
        raise ArithmeticError("Failed to reproduce the saved training endpoint")
    save(out/"endpoint.json", dict(identity=identity, updates=len(state.history), replay_sha256=sha(audit),
                                   checkpoint_sha256=sha(current), hashes=recovered.hashes(), weight_role="ema",
                                   arms={k:v.specification() for k,v in recovered.ema.items()}))


def deploy(p, digest, out, device):
    """Load only authenticated inference weights. This path never constructs an optimizer."""
    path = Path(out)/"current.pt"
    meta = read(out/"endpoint.json")
    replay = read(out/"replay.json")
    identity = meta["identity"]
    if (sha(path) != meta["checkpoint_sha256"] or identity["plan_sha256"] != digest
            or identity["device"] != "cuda:0" or identity["peers"] != p["peers"]
            or identity["schema"] != SCHEMA or identity["runtime"] != p["training_runtime"]
            or meta["updates"] != len(p["order"]) or sha(out/"replay.json") != meta["replay_sha256"]
            or replay["exact"] is not True or replay["step"] != 2 or meta["weight_role"] != "ema"
            or any(replay[k] != v for k, v in identity.items())):
        raise ValueError("Invalid correction endpoint")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state["identity"] != identity or checkpoint.state_sha256(state["ema"]) != meta["hashes"]["ema"]
            or checkpoint.state_sha256(state["raw"]) != meta["hashes"]["raw"]
            or state["step"] != len(p["order"]) or [r["batch"] for r in state["history"]] != p["order"]
            or any(r["device"] != "cuda:0" for r in state["history"])
            or replay["metrics"] != state["history"][1]):
        raise ValueError("Unconfirmed trained parameters or recovery cursor")
    heads = model.heads(device)
    heads.load_state_dict(state["ema"], strict=True)
    if ({k:v.specification() for k,v in heads.items()} != meta["arms"]
            or not all(torch.isfinite(t).all() for t in heads.parameters())):
        raise ArithmeticError("Invalid correction weights")
    return heads.eval().requires_grad_(False)
