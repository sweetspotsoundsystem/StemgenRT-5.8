"""Fit and recover matched local Vocal gate updates on one CUDA device."""
import copy
import hashlib
from pathlib import Path

import torch

from . import checkpoint, data, rhythm_frozen, vocal_gate_data as corpus, vocal_gates as model
from .banded import BandState
from .peer_readout_training import allowed, read, save, sha

LR = .001
EMA = .98
DECAY = .001
PERIOD = 14
SCORED = slice(corpus.PIVOT-128, corpus.PIVOT-128+corpus.TRAIN_FRAMES)
EVENT = slice(corpus.START-SCORED.start, corpus.START-SCORED.start+22050)
WEIGHTS = dict(natural=1., change=.1, guard=.5, stop=.35, quiet=.35)


def check_plan(p, path, digest):
    recipe = p["objective"]
    if (sha(path) != digest or p["schema"] != corpus.SCHEMA or p["seed"] != corpus.SEED
            or p["fit_device"] != "cuda" or p["score_device"] != "cuda"
            or p["optimizer_updates"] != len(p["order"]) or tuple(p["arms"]) != model.ARMS
            or [p["learning_rate"], p["decay"], p["ema"]] != [LR, DECAY, EMA]
            or p["schedule"] != corpus.schedule(p["fit_rows"]) or p["order"] != corpus.order(p["schedule"])
            or recipe["rank"] != model.RANK or recipe["weights"] != WEIGHTS or p["batch_size"] != corpus.BATCH
            or recipe["geometry"] != [corpus.LENGTH, corpus.PIVOT, corpus.TRAIN_FRAMES, corpus.START, corpus.END]
            or len({x["artist"] for x in p["schedule"]}) != 70):
        raise ValueError("Changed Vocal training settings")
    for name, h in (p["source_bindings"] | p["input_bindings"]).items():
        if sha(name) != h:
            raise ValueError("Changed registered input " + name)
    if "local" not in read(p["pilot_decision"])["leads"]["vocals"]:
        raise ValueError("Missing local-state evidence")
    tests = [r["item"]["artist"] for group in p["held"].values() for r in group]
    if len(set(tests)) != len(tests) or set(tests).intersection(x["artist"] for x in p["schedule"]):
        raise ValueError("Invalid assessment roster")
    allowed(p)


def tracks(p):
    m = p["manifest"]
    return {x.track_id:x for x in data.load_manifest(m["path"], expected_split="train",
                                  expected_sha256=m["sha256"], verify_audio_hashes=False).tracks}


def parent_model(p, device):
    ref = p["models"]["vocals"]
    parent = checkpoint.load_model(ref["path"], expected_sha256=ref["sha256"], role="ema", device=device)
    model.check(parent)
    if parent.training or checkpoint.state_sha256(dict(parent.named_parameters())) != ref["ema_parameters_sha256"]:
        raise ValueError("Mismatched frozen Vocal parameters")
    return parent


def context(state):
    """Expand just two prefixes to natural, stopped, quiet and control tracks."""
    b = state.audio_history.size(0)
    if b != 2:
        raise ValueError("Need one transition prefix and one physical control")
    ix = [0, 0, 0, 1]
    local = state.local_hidden.unflatten(1, (2, -1))[:, ix].flatten(1,2)
    return BandState(state.audio_history[ix], local, state.global_hidden[:, ix],
                     state.spectral_numerator_tail[ix])


def state_from_batch(batch):
    return BandState(batch["audio_history"], batch["local_hidden"].transpose(0,1).contiguous(),
                     batch["global_hidden"].transpose(0,1).contiguous(), batch["spectral_numerator_tail"])


@torch.no_grad()
def training_example(parent, media, item):
    """Truncated training starts with the same frozen parent states 4096 samples before the edit."""
    if item["guard"] not in corpus.TESTS[1:] or corpus.history.active(media, "vocals") != item["levels"]:
        raise ValueError("Changed training waveform or physical control")
    clip = {k: v.cuda() for k,v in media.items()}
    rows = [corpus.example(clip, label) for label in ("natural", *corpus.EVENTS, item["guard"])]
    x = torch.stack([r[0] for r in rows])
    truth = torch.stack([r[1][..., SCORED] for r in rows])
    if not torch.equal(x[:1, :, :corpus.PIVOT].expand(3,-1,-1), x[:3, :, :corpus.PIVOT]):
        raise ArithmeticError("Future event changed an earlier input")
    source = x[[0,3], :, :corpus.PIVOT]
    warm = None
    for block in source.split(rhythm_frozen.BLOCK, -1):
        warm = parent.render(block, warm).state
    h = context(warm)
    body = x[..., corpus.PIVOT:corpus.PIVOT+corpus.TRAIN_FRAMES].contiguous()
    out = parent.render(body, h)
    if (not torch.equal(out.delayed_mixture, x[..., SCORED])
            or not torch.equal(truth[1,:,EVENT], torch.zeros_like(truth[1,:,EVENT]))
            or not torch.equal(truth[2,:,EVENT], .25*truth[0,:,EVENT])):
        raise ArithmeticError("Wrong crop or event reference")
    return dict(body=body, truth=truth, anchor=out.deployed[:,0].clone(),
                dry=out.delayed_mixture.contiguous(), active=x.new_tensor([float(item["levels"] is not None)]),
                audio_history=h.audio_history, local_hidden=h.local_hidden.transpose(0,1).contiguous(),
                global_hidden=h.global_hidden.transpose(0,1).contiguous(),
                spectral_numerator_tail=h.spectral_numerator_tail)


def prepare(p, parent):
    database = tracks(p)
    slots = {r["item"]["id"]:r["item"] for r in p["fit_rows"]}
    rows = {}
    fingerprint = hashlib.sha256()
    for i, x in enumerate(p["schedule"]):
        rows.setdefault(x["id"], []).append((i, x))
    cache = [None] * len(p["schedule"])
    for j, (key, group) in enumerate(rows.items()):
        allowed(p)
        desc = slots[key] | {"offsets":[v["offset"] for _, v in group]}
        cuts = rhythm_frozen.read_song(p, database, desc, corpus.LENGTH)
        for clip, (i, entry) in zip(cuts, group, strict=True):
            allowed(p)
            if entry["artist"] != desc["artist"]:
                raise ValueError("Wrong fit artist")
            tensors = training_example(parent, clip, entry)
            if not all(t.is_cuda and not t.requires_grad and torch.isfinite(t).all() for t in tensors.values()):
                raise ValueError("Nonfinite or non-CUDA frozen input")
            cache[i] = tensors
            fingerprint.update(str(i).encode())
            fingerprint.update(checkpoint.state_sha256(tensors).encode())
        print("Vocal examples", j+1, len(rows), torch.cuda.memory_allocated(), flush=True)
    if any(t is None for t in cache):
        raise ValueError("Incomplete training inventory")
    return cache, fingerprint.hexdigest()


def risks(estimate, target, baseline, mix):
    """Anchor each error to the original error with a small floor proportional to dry power."""
    def energy(x):
        return x.square().mean((-2, -1))
    before = energy(baseline-target)
    den = before + 1.e-5*energy(mix) + 1.e-10
    score = torch.log1p(energy(estimate-target)/den)
    move = torch.log1p(energy(estimate-baseline)/den)
    return score, move, torch.relu(score-torch.log1p(before/den))


def objective(arm, estimate, batch):
    if (arm not in model.ARMS or estimate.shape != batch["truth"].shape
            or estimate.shape != (4*len(batch["active"]), 2, corpus.TRAIN_FRAMES)):
        raise ValueError("Require registered Vocal clips")
    def take(i, sl):
        return risks(*(t[i::4,:,sl] for t in (estimate, batch["truth"], batch["anchor"], batch["dry"])))
    costs = WEIGHTS
    err, movement, _ = take(0, slice(None))
    _, change, regret = take(3, slice(None))
    value = costs["natural"]*err.mean() + costs["change"]*movement.mean() + costs["guard"]*(change+regret).mean()
    if arm == "paired":
        use = batch["active"]
        for i, name in enumerate(corpus.EVENTS, 1):
            event, _, _ = take(i, EVENT)
            value = value + costs[name]*(event*use).sum()/use.sum().clamp_min(1.)
    return value


class Training:
    def __init__(self, device, parent):
        device = torch.device(device)
        if device != torch.device("cuda:0") or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Vocal gate fitting requires one CUDA device")
        model.check(parent)
        if any(t.device != device for t in parent.parameters()):
            raise RuntimeError("Vocal training only accepts CUDA weights")
        self.parent = parent
        # cuDNN needs training buffers for gradients through frozen GRUs. There is no dropout.
        for r in self.parent.modules():
            if isinstance(r, torch.nn.GRU):
                r.train(True)
        self.heads = model.matched(parent)
        self.ema = copy.deepcopy(self.heads).eval().requires_grad_(False)
        self.optimizer = torch.optim.AdamW(self.heads.parameters(), lr=LR, weight_decay=DECAY,
                                            capturable=True, foreach=False, fused=False)
        self.history = []

    def update(self, batch, ids):
        if (not torch.cuda.is_available() or torch.cuda.device_count() != 1
                or not all(t.device == torch.device("cuda:0") for t in batch.values())):
            raise RuntimeError("CUDA required for every update")
        self.optimizer.zero_grad(set_to_none=True)
        values = []
        norms = []
        for arm, net in self.heads.items():
            signals, _ = net(self.parent, batch["body"], state_from_batch(batch))
            loss = objective(arm, signals[:,0], batch)
            if not torch.isfinite(loss):
                raise ArithmeticError("Nonfinite Vocal objective")
            loss.backward()
            values.append(loss.detach().item())
            norms.append(torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True).item())
        if (not all(t.is_cuda and t.grad is not None and t.grad.is_cuda for t in self.heads.parameters())
                or any(t.grad is not None for t in self.parent.parameters()) or not torch.cuda.is_available()):
            raise RuntimeError("Only CUDA gate gradients are allowed")
        self.optimizer.step()
        with torch.no_grad():
            for avg, raw in zip(self.ema.parameters(), self.heads.parameters(), strict=True):
                avg.lerp_(raw, 1.-EMA)
        row = dict(batch=ids, loss=values, norm=norms, device="cuda:0")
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


def train(p, digest, out):
    rhythm_frozen.configure_gpu(p)
    parent = parent_model(p, "cuda:0")
    cache, feature_hash = prepare(p, parent)
    identity = dict(schema=p["schema"], plan_sha256=digest, features_sha256=feature_hash,
                    device="cuda:0", models=p["models"], stage="local_z", runtime=p["training_runtime"])
    state = Training("cuda:0", parent)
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
            replay = Training("cuda:0", parent)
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
    restored = Training("cuda:0", parent)
    restored.load(current, identity, p["order"])
    if restored.hashes() != state.hashes() or not read(audit)["exact"]:
        raise ArithmeticError("Saved endpoint changed")
    if checkpoint.state_sha256(dict(parent.named_parameters())) != p["models"]["vocals"]["ema_parameters_sha256"]:
        raise ArithmeticError("Frozen Vocal base changed")
    with torch.no_grad():
        # Store the exact CUDA sums. CPU export need not reproduce a matrix product's rounding.
        folded = {k:v.weights(parent) for k,v in restored.ema.items()}
        saved = dict(arms=folded, identity=identity, checkpoint_sha256=sha(current))
        if not all(torch.isfinite(t).all() for u in folded.values() for t in u.values()):
            raise ArithmeticError("Invalid deployment tensors")
        checkpoint._atomic_save(out/"gates.pt", saved)
    save(out/"endpoint.json", dict(identity=identity, updates=len(state.history), replay_sha256=sha(audit),
                                  checkpoint_sha256=sha(current), hashes=restored.hashes(), weight_role="ema",
                                  folded_sha256=sha(out/"gates.pt"),
                                  folded={k:checkpoint.state_sha256(v) for k,v in folded.items()},
                                  arms={k:v.specification() for k,v in restored.ema.items()}))


@torch.no_grad()
def apply_gates(parent, entries):
    """Copy the six allowed matrices and biases after checking every frozen section."""
    model.check(parent)
    keys = {f"backbone.local.{i}.{name}_l0" for i in range(2)
            for name in ("weight_ih", "weight_hh", "bias_ih")}
    if set(entries) != keys:
        raise ValueError("Unexpected deployed tensors")
    result = copy.deepcopy(parent).eval().requires_grad_(False)
    native = dict(result.named_parameters())
    for key, value in entries.items():
        dst = native[key]
        if (dst.shape != value.shape or value.dtype != torch.float32 or not torch.isfinite(value).all()
                or not all(torch.equal(dst.chunk(3)[n], value.to(dst.device).chunk(3)[n]) for n in (0,2))):
            raise ValueError("Only finite update-gate changes are allowed")
        dst.copy_(value)
    for cell in result.modules():
        if isinstance(cell, torch.nn.GRU):
            cell.flatten_parameters()
    return result


def deploy(p, digest, out, arm, parent):
    out = Path(out)
    meta = read(out/"endpoint.json")
    identity = meta["identity"]
    if (arm not in model.ARMS or sha(out/"current.pt") != meta["checkpoint_sha256"]
            or identity["plan_sha256"] != digest or identity["device"] != "cuda:0"
            or identity["stage"] != "local_z" or identity["models"] != p["models"]
            or meta["updates"] != len(p["order"]) or sha(out/"replay.json") != meta["replay_sha256"]
            or not read(out/"replay.json")["exact"] or meta["weight_role"] != "ema"
            or sha(out/"gates.pt") != meta["folded_sha256"]
            or checkpoint.state_sha256(dict(parent.named_parameters())) != p["models"]["vocals"]["ema_parameters_sha256"]):
        raise ValueError("Invalid Vocal endpoint")
    state = torch.load(out/"current.pt", map_location="cpu", weights_only=True)
    merged = torch.load(out/"gates.pt", map_location="cpu", weights_only=True)
    if (state["identity"] != identity or checkpoint.state_sha256(state["ema"]) != meta["hashes"]["ema"]
            or state["step"] != len(p["order"]) or [r["batch"] for r in state["history"]] != p["order"]
            or merged["identity"] != identity or merged["checkpoint_sha256"] != meta["checkpoint_sha256"]
            or checkpoint.state_sha256(merged["arms"][arm]) != meta["folded"][arm]):
        raise ValueError("Unconfirmed training path")
    result = apply_gates(parent, merged["arms"][arm])
    steps = parent.provenance["training_updates"]
    result.provenance = dict(checkpoint._raw_provenance(parent.provenance),
                             checkpoint_weight_role="averaged_inference",
                             weight_averaging=dict(schema="vocal-local-factors-v1", decay=EMA,
                                 updates=meta["updates"], factors_sha256=meta["hashes"]["ema"],
                                 ema_parameters_sha256=checkpoint.state_sha256(dict(result.named_parameters()))),
                             parent_training_updates=steps, training_updates=steps+meta["updates"],
                             vocal_gates=dict(plan_sha256=digest, checkpoint_sha256=meta["checkpoint_sha256"],
                                              parent_sha256=p["models"]["vocals"]["sha256"],
                                              folded_sha256=meta["folded"][arm], arm=arm,
                                              role="ema", updates=meta["updates"]))
    return result


def export(plan, digest, out, arm, destination):
    """Export the unchanged four-state Vocal interface with the learned update rows folded in."""
    from .band_export import export_fp32
    p = read(plan)
    check_plan(p, plan, digest)
    net = deploy(p, digest, out, arm, parent_model(p, "cpu"))
    return export_fp32(net, destination)
