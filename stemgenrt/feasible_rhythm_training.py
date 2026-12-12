"""GPU-only training, exact restart, and deployment weights for small rhythm guides."""
import copy
import hashlib
from pathlib import Path

import torch

from . import checkpoint, feasible_rhythm as model, feasible_rhythm_data as corpus
from . import rhythm_frozen
from .peer_readout_training import allowed, read, save, sha

LR = .001
EMA = .98
DECAY = .001
PERIOD = 14


def check_plan(p, path, digest, *, schema=corpus.SCHEMA, arms=model.ARMS):
    if (sha(path) != digest or p["schema"] != schema or p["seed"] != corpus.SEED
            or p["fit_device"] != "cuda" or p["score_device"] != "cuda"
            or p["optimizer_updates"] != len(p["order"]) or tuple(p["arms"]) != arms
            or [p["learning_rate"], p["decay"], p["ema"]] != [LR, DECAY, EMA]
            or p["schedule"] != corpus.schedule(p["fit_songs"], set(p["forbidden_artists"]), p["excluded"])
            or p["order"] != corpus.order(p["schedule"]) or p["warmup_samples"] != corpus.WARM
            or p["train_scored_samples"] != corpus.SCORED):
        raise ValueError("Changed compact rhythm training recipe")
    for name, h in (p["source_bindings"] | p["input_bindings"]).items():
        if sha(name) != h:
            raise ValueError("Changed registered input " + name)
    pilot = read(p["pilot_decision"])
    if (p["objective"]["teacher"] != "three_safe_sum" or not pilot["leads"]["three_safe_sum"]
            or pilot["result_sha256"] != sha(p["pilot_scores"])
            or not pilot["overlap"]["exact_unprotected_replay"]
            or p["objective"]["arm_order"] != list(arms)
            or p["objective"]["evaluation"] != [153600,65152,153352]
            or p["batch_size"] != corpus.BATCH or p["optimizer_updates"] != 1120):
        raise ValueError("The protected sum requires the verified two-domain result")
    if any(len(row["offsets"]) != 1 for group in p["held"].values() for row in group):
        raise ValueError("Require one untouched assessment crop per artist")
    if any(x["artist"] in {t["artist"] for t in p["fit_songs"]} for rows in p["held"].values() for x in rows):
        raise ValueError("Overlap between assessment and fitting")
    allowed(p)


def prepare(p, *, example=corpus.training_example):
    """Compute once on CUDA. A restart regenerates the cache from the original inputs."""
    db = corpus.tracks(p)
    nets = corpus.parent_models(p, include_joint=True)
    songs = {x["id"]:x for x in p["fit_songs"]}
    rows = {}
    fingerprint = hashlib.sha256()
    for i, x in enumerate(p["schedule"]):
        rows.setdefault(x["id"], []).append((i,x))
    cache = [None] * len(p["schedule"])
    for j, (key, group) in enumerate(rows.items()):
        allowed(p)
        desc = songs[key] | {"offsets":[v["offset"] for _, v in group]}
        media = rhythm_frozen.read_song(p, db, desc, corpus.LENGTH)
        for cut, (i, entry) in zip(media, group, strict=True):
            allowed(p)
            if entry["artist"] != desc["artist"]:
                raise ValueError("Wrong fit artist")
            tensors = example(nets, cut, entry["guard"])
            if not all(t.is_cuda and not t.requires_grad and torch.isfinite(t).all() for t in tensors.values()):
                raise ValueError("Nonfinite or non-CUDA frozen input")
            cache[i] = tensors
            fingerprint.update(str(i).encode())
            fingerprint.update(checkpoint.state_sha256(tensors).encode())
        print("Frozen features", j+1, len(rows), torch.cuda.memory_allocated(), flush=True)
    if any(t is None for t in cache):
        raise ValueError("Incomplete feature inventory")
    return cache, fingerprint.hexdigest()


def objective(prediction, truth, dry):
    """Track the physical or frozen peer change and prefer identity on interventions."""
    if (prediction.shape != truth.shape or dry.size(0) % 2 or dry.size(0) != prediction.size(0)
            or prediction.size(-1) != corpus.SCORED or dry.size(-1) != corpus.SCORED):
        raise ValueError("Changed alternating natural/guard examples")
    power = dry.unflatten(-1, (-1, 2048)).square().mean((1, 3))
    den = (power + .05 * power.mean(1, keepdim=True)).clamp_min(1.e-9)
    err = (prediction-truth).unflatten(-1, (-1, 2048)).square().mean((1, 2, 4))
    cost = (err/den).mean(1)
    return cost[::2].mean() + .25*cost[1::2].mean()


class Training:
    def __init__(self, device, *, arms=model.ARMS):
        device = torch.device(device)
        if device != torch.device("cuda:0") or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Compact guide fitting requires one CUDA device")
        self.heads = model.paired_heads(device, arms=arms)
        self.ema = copy.deepcopy(self.heads).eval().requires_grad_(False)
        self.optimizer = torch.optim.AdamW(self.heads.parameters(), lr=LR, weight_decay=DECAY,
                                            capturable=True, foreach=False, fused=False)
        self.history = []

    def update(self, batch, ids):
        if not torch.cuda.is_available() or not all(t.device == torch.device("cuda:0") for t in batch.values()):
            raise RuntimeError("GPU lost before the optimizer step")
        self.optimizer.zero_grad(set_to_none=True)
        values = {}
        for arm, net in self.heads.items():
            estimate = net(batch["x"], batch["basis"])[...,model.HOP:]
            values[arm] = objective(estimate, batch[arm], batch["dry"])
        losses = torch.stack(list(values.values()))
        if not torch.isfinite(losses).all():
            raise ArithmeticError("Invalid guide objective")
        losses.sum().backward()
        norms = [torch.nn.utils.clip_grad_norm_(h.parameters(), 1., error_if_nonfinite=True)
                 for h in self.heads.values()]
        if not all(t.is_cuda and t.grad is not None and t.grad.is_cuda for t in self.heads.parameters()):
            raise RuntimeError("All guide gradients must remain on CUDA")
        self.optimizer.step()
        with torch.no_grad():
            for avg, raw in zip(self.ema.parameters(), self.heads.parameters(), strict=True):
                avg.lerp_(raw, 1.-EMA)
        row = dict(batch=ids, loss=losses.detach().tolist(), norm=torch.stack(norms).tolist(), device="cuda:0")
        self.history.append(row)
        return row

    def validate(self):
        step = len(self.history)
        if len(self.optimizer.state) != len(list(self.heads.parameters())):
            raise ValueError("Missing optimizer state")
        for t in self.heads.parameters():
            state = self.optimizer.state[t]
            if (not t.is_cuda or float(state["step"]) != step or
                    not all(q.is_cuda and torch.isfinite(q).all() for q in (t, *state.values()))):
                raise ArithmeticError("Incorrect step, nonfinite state or CPU optimizer")
        if not all(t.is_cuda and torch.isfinite(t).all() for t in self.ema.parameters()):
            raise ArithmeticError("Invalid EMA state")

    def save(self, path, identity):
        self.validate()
        torch.cuda.synchronize()
        record = dict(identity=identity, step=len(self.history), raw=self.heads.state_dict(),
                      ema=self.ema.state_dict(), adam=self.optimizer.state_dict(), rng=checkpoint._rng_state(),
                      backend=checkpoint._backend_state(), history=self.history)
        return checkpoint._atomic_save(path, record)

    def load(self, path, identity, order):
        state = torch.load(path, map_location="cpu", weights_only=True)
        i = state["step"]
        if (state["identity"] != identity or state["backend"] != checkpoint._backend_state()
                or not 0 < i <= len(order) or len(state["history"]) != i
                or [h["batch"] for h in state["history"]] != order[:i]
                or any(h["device"] != "cuda:0" for h in state["history"]) or len(state["rng"]["cuda"]) != 1):
            raise ValueError("Recovery identity or optimizer cursor mismatch")
        self.heads.load_state_dict(state["raw"], strict=True)
        self.ema.load_state_dict(state["ema"], strict=True)
        self.optimizer.load_state_dict(state["adam"])
        self.history = state["history"]
        checkpoint._restore_rng(state["rng"], state["backend"])
        self.validate()

    def hashes(self):
        tensors = {str(i)+"."+name:t for i, values in enumerate(self.optimizer.state_dict()["state"].values())
                   for name,t in values.items()}
        return dict(raw=checkpoint.state_sha256(self.heads.state_dict()),
                    ema=checkpoint.state_sha256(self.ema.state_dict()), adam=checkpoint.state_sha256(tensors))


def train(p, digest, out, *, example=corpus.training_example, arms=model.ARMS, check_device=None):
    # PyTorch permits a single interop-pool setup in a fresh worker.
    rhythm_frozen.configure_gpu(p)
    if check_device is not None:
        check_device()
    cache, feature_hash = prepare(p, example=example)
    identity = dict(schema=p["schema"], plan_sha256=digest, features_sha256=feature_hash,
                    device="cuda:0", models=p["models"], joint=p["joint"], runtime=p["training_runtime"])
    state = Training("cuda:0", arms=arms)
    current = out/"current.pt"
    audit = out/"replay.json"
    if current.exists():
        state.load(current, identity, p["order"])
    if len(state.history) >= 2 and not audit.is_file():
        raise ValueError("Missing replay evidence")
    def get_batch(ids):
        return {k:torch.cat([cache[i][k] for i in ids]) for k in cache[0]}
    for i in range(len(state.history), len(p["order"])):
        allowed(p)
        ids = p["order"][i]
        batch = get_batch(ids)
        row = state.update(batch, ids)
        if i == 1:
            # The second real update is independently computed from the first persisted step.
            expected = state.hashes()
            replay = Training("cuda:0", arms=arms)
            replay.load(current, identity, p["order"])
            repeated = replay.update(batch, ids)
            replay.validate()
            if row != repeated or replay.hashes() != expected:
                raise ArithmeticError("Restart changed CUDA training")
            save(audit, dict(checkpoint_sha256=sha(current), plan_sha256=digest, exact=True,
                             step=i+1, tensors=expected, metrics=repeated))
            del replay
        if i in (0, 1) or (i+1) % PERIOD == 0 or i+1 == len(p["order"]):
            state.save(current, identity)
            print("CUDA", i+1, row["loss"], flush=True)
    # Authenticate the persisted endpoint independently of the live parameter views.
    restored = Training("cuda:0", arms=arms)
    restored.load(current, identity, p["order"])
    if restored.hashes() != state.hashes() or not read(audit)["exact"]:
        raise ArithmeticError("Saved endpoint changed")
    save(out/"endpoint.json", dict(identity=identity, updates=len(state.history), replay_sha256=sha(audit),
                                  checkpoint_sha256=sha(current), hashes=restored.hashes(), weight_role="ema",
                                  arms={k:v.specification() for k,v in restored.ema.items()}))


def deploy(p, digest, out, device, *, arms=model.ARMS):
    meta = read(out/"endpoint.json")
    path = Path(out)/"current.pt"
    identity = meta["identity"]
    if (sha(path) != meta["checkpoint_sha256"] or identity["plan_sha256"] != digest
            or identity["device"] != "cuda:0" or identity["models"] != p["models"] or identity["joint"] != p["joint"]
            or meta["updates"] != len(p["order"]) or sha(out/"replay.json") != meta["replay_sha256"]
            or not read(out/"replay.json")["exact"] or meta["weight_role"] != "ema"):
        raise ValueError("Invalid compact endpoint")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state["identity"] != identity or checkpoint.state_sha256(state["ema"]) != meta["hashes"]["ema"]
            or state["step"] != len(p["order"]) or [r["batch"] for r in state["history"]] != p["order"]):
        raise ValueError("Unconfirmed training path")
    heads = model.paired_heads(device, arms=arms)
    heads.load_state_dict(state["ema"], strict=True)
    return heads.eval().requires_grad_(False)
