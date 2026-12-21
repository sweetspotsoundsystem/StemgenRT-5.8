"""CUDA-only fitting and verified per-artist recovery for a conditional fourth pass."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from . import disagreement_fusion as model
from . import reverse_context_fusion_training as earlier
from .peer_readout_training import read, record_lock, save, sha
from .perpendicular_bass_training import require_cuda
from .rhythm_frozen import configure_gpu

DIMENSIONS = {"reference": 9, "reverse_size": 12, "disagreement": 12}
START, STOP = earlier.START, earlier.STOP


def _cuda(*values):
    if not values or any(x.device != torch.device("cuda:0") for x in values):
        raise RuntimeError("Sufficient statistics and bounded fits require the registered GPU")


def equations(mix, truth, released, features):
    """Original weighted error for three predicted sources or just the movable pair."""
    _cuda(mix, truth, released, features)
    n, channels, frames, width = features.shape
    if (mix.shape != (2, earlier.SIZE) or released.shape != truth.shape or released.shape != (4, *mix.shape)
            or channels != 2 or frames != STOP - START or (n, width) not in ((3, 3), (2, 6))
            or any(x.dtype != torch.float32 for x in (mix, truth, released)) or features.dtype != torch.float64):
        raise ValueError("Wrong training crop or design")
    sl = slice(START, STOP)
    target = truth[..., sl].double() - released[..., sl].double()
    power = mix[:, sl].double().square().sum()
    den = torch.maximum(target.square().sum((1, 2)), .001 * power).clamp_min(2e-12 * (STOP - START))
    z = features.reshape(n, -1, width)
    other = -z.permute(1, 0, 2).reshape(-1, width * n)
    g = other.T @ other / den[3]
    b = other.T @ target[3].flatten() / den[3]
    for j in range(n):
        stem = 3 - n + j
        k = slice(width * j, width * (j + 1))
        g[k, k].add_(z[j].T @ z[j] / den[stem])
        b[k].add_(z[j].T @ target[stem].flatten() / den[stem])
    return .25 * g, .25 * b


def systems(mix, truth, original, released, reverse):
    _cuda(mix, truth, original, released, reverse)
    back = earlier.bands(released, reverse, START, STOP)
    yield "reference", equations(mix, truth, released, back)
    shift = earlier.bands(released, original, START, STOP)[1:3]
    for tag in ("reverse_size", "disagreement"):
        q = model.reliability(mix[:, START:STOP], back[1:3], shift, tag)
        design = model.design(back[1:3], q)
        yield tag, equations(mix, truth, released, design)


def solve(g, b, ridge):
    """Search active bounds in CUDA batches, requiring a feasible stationary point."""
    _cuda(g, b, ridge)
    dim = b.numel()
    if (dim not in (6, 12) or b.shape != (dim,) or g.shape != (dim, dim) or ridge.shape != ()
            or any(x.dtype != torch.float64 or not torch.isfinite(x).all() for x in (g, b, ridge))
            or ridge <= 0 or not torch.allclose(g, g.T, rtol=1.e-12, atol=1.e-13)):
        raise ValueError("Invalid normal equations")
    eye = torch.eye(dim, device=g.device, dtype=torch.float64)
    left = .5 * (g + g.T) + ridge * eye
    scale = left.abs().amax().clamp_min(1.e-12)
    digits = 3 ** torch.arange(dim, device=g.device, dtype=torch.int64)
    for offset in range(0, 3 ** dim, 2048):
        cases = torch.arange(offset, min(offset + 2048, 3 ** dim), device=g.device)
        status = (cases[:, None] // digits) % 3
        free = status == 1
        matrix = torch.where(free[:, :, None], left[None], eye[None])
        rhs = torch.where(free, b[None], .5 * (status == 2).double())
        values, info = torch.linalg.solve_ex(matrix, rhs.unsqueeze(-1), check_errors=False)
        theta = values.squeeze(-1).clamp(0., .5)
        diff = theta @ left.T - b
        kkt = (theta - (theta - diff / scale).clamp(0., .5)).abs().amax(1)
        good = (info == 0) & torch.isfinite(values).flatten(1).all(1) & (kkt <= 2.e-10)
        if bool(good.any()):
            # A positive ridge makes the constrained quadratic strictly convex.
            index = torch.nonzero(good, as_tuple=False)[0, 0]
            solution = theta[index].clone()
            grad = left @ solution - b
            residual = (solution - (solution - grad / scale).clamp(0., .5)).abs().amax()
            if not torch.isfinite(residual) or residual > 2.e-10:
                raise ArithmeticError("Unverified constrained fit")
            return solution, residual.item()
    raise ArithmeticError("No stationary solution to the bounded GPU fit")


def _empty():
    return {name + suffix: torch.zeros(shape, device="cuda", dtype=torch.float64)
            for name, n in DIMENSIONS.items() for suffix, shape in (("_gram", (n, n)), ("_cross", (n,)))}


def _checkpoint(digest, history, acc):
    from .disagreement_fusion_evaluation import fingerprint
    body = dict(plan_sha256=digest, device="cuda:0", completed=len(history), history=list(history),
                values={k: x.tolist() for k, x in acc.items()},
                hashes={k: earlier.tensor_hash(x) for k, x in acc.items()})
    return body | dict(content_sha256=fingerprint(body))


def _restore(record, digest, acc, artists):
    from .disagreement_fusion_evaluation import fingerprint, is_hash
    _cuda(*acc.values())
    seen = record["history"]
    if (record["plan_sha256"] != digest or record["device"] != "cuda:0"
            or len(seen) != record["completed"] or not 0 < len(seen) <= len(artists)
            or not all(is_hash(x) for x in seen)
            or fingerprint({k: v for k, v in record.items() if k != "content_sha256"}) != record["content_sha256"]
            or set(record["values"]) != set(acc)):
        raise ValueError("Unknown completed artist state")
    for key, tensor in acc.items():
        source = torch.tensor(record["values"][key], dtype=tensor.dtype, device=tensor.device)
        if source.shape != tensor.shape or not torch.isfinite(source).all():
            raise ValueError("Invalid sufficient statistic")
        tensor.copy_(source)
    if _checkpoint(digest, seen, acc) != record:
        raise ValueError("Changed checkpoint values or digests")
    return list(seen)


def physical(media):
    truth = torch.stack([media[k] for k in earlier.ROLES])
    for kind in earlier.KINDS:
        if kind == "natural":
            yield kind, media["mixture"], truth
        else:
            role, action = kind.split("_")
            i = earlier.ROLES.index(role)
            alone = torch.zeros_like(truth)
            alone[i] = truth[i]
            if action == "solo":
                yield kind, truth[i], alone
            elif action == "absent":
                yield kind, media["mixture"] - truth[i], truth - alone
            else:
                raise ValueError("Unknown physical intervention")


def _reference(acc, p):
    """Require exact original CUDA sums before removing the three Drums coordinates."""
    _cuda(*acc.values())
    spec = p["original_moments"]
    if sha(spec["path"]) != spec["sha256"]:
        raise ValueError("Changed training reference")
    with np.load(spec["path"], allow_pickle=False) as old:
        if int(old["index"]) != 64 or old["digest"].item() != p["original_fit"]["sha256"]:
            raise ValueError("Wrong historical fit")
        for suffix in ("_gram", "_cross"):
            x = acc["reference" + suffix]
            archived = torch.from_numpy(old["reverse" + suffix]).to(device=x.device)
            if earlier.tensor_hash(x) != earlier.tensor_hash(archived):
                raise ArithmeticError("Reverse training controls changed")


def endpoint(p, digest, acc, snapshot):
    require_cuda(p)
    _reference(acc, p)
    ridge = .0005 * acc["reference_gram"].diagonal().mean().clamp_min(1.e-12)
    options = {}
    for name, dim in model.METHODS.items():
        require_cuda(p)
        if name == "constant":
            g, b = acc["reference_gram"][3:, 3:], acc["reference_cross"][3:]
        else:
            g, b = acc[name + "_gram"], acc[name + "_cross"]
        penalty = ridge if name == "constant" else ridge * .5
        theta, kkt = solve(g, b, penalty)
        reward = 2. * theta @ b - theta @ g @ theta
        options[name] = dict(dimension=dim, ridge=penalty.item(), kkt=kkt, coefficients=theta.tolist(),
                             weights_sha256=earlier.tensor_hash(theta), reduction=reward.item())
    return dict(plan_sha256=digest, device="cuda:0", gpu_uuid=p["gpu_uuid"],
                checkpoint_sha256=sha(snapshot), artists=64, physical_inputs=448,
                analytic_fits=3, optimizer_updates=0, options=options)


@torch.inference_mode()
def fit(p, digest, out, renderer, artists, *, replay):
    """Commit only complete artists. The independent replay always starts from zero."""
    from .disagreement_fusion_evaluation import fingerprint
    require_cuda(p)
    snapshot, result = out / "fit-state.json", out / "endpoint.json"
    proof = out / "recovery-verification.json"
    if (len(artists) != 64 or any(len(item["clips"]) != 1 for item in artists)
            or (replay and (not snapshot.is_file() or not result.is_file()))):
        raise ValueError("Expected the fitted endpoint for replay and all 64 training artists")
    acc = _empty()
    archived = read(snapshot) if snapshot.exists() else None
    if replay and archived["completed"] != len(artists):
        raise ValueError("Incomplete training checkpoint")
    history = [] if archived is None or replay else _restore(archived, digest, acc, artists)
    if not replay and result.exists() and len(history) != len(artists):
        raise ValueError("An existing endpoint cannot be paired with an incomplete checkpoint")
    for i, row in enumerate(artists):
        if i < len(history):
            continue
        require_cuda(p)
        media = renderer.material(row["clips"][0])
        sign = hashlib.sha256(fingerprint(row).encode())
        count = 0
        for kind, wave, truth in physical(media):
            require_cuda(p)
            original, released, reverse = model.full.members(wave.numpy(), renderer.render)
            values = [torch.from_numpy(y).to("cuda") for y in (original, released, reverse)]
            weight = (.70 if kind == "natural" else .05) / 64
            sign.update(kind.encode())
            for name, (g, b) in systems(wave.to("cuda"), truth.to("cuda"), *values):
                if not torch.isfinite(g).all() or not torch.isfinite(b).all():
                    raise ArithmeticError("Invalid artist equations")
                acc[name + "_gram"].add_(g, alpha=weight)
                acc[name + "_cross"].add_(b, alpha=weight)
                sign.update((earlier.tensor_hash(g) + earlier.tensor_hash(b)).encode())
            count += 1
        if count != 7:
            raise ArithmeticError("Missing physical training inputs")
        history.append(sign.hexdigest())
        require_cuda(p)
        if replay:
            if history[-1] != archived["history"][i]:
                raise ArithmeticError("Artist did not reproduce")
        else:
            save(snapshot, _checkpoint(digest, history, acc))
        print("Replay" if replay else "Training", i + 1, len(artists), flush=True)
    if _checkpoint(digest, history, acc) != read(snapshot):
        raise ArithmeticError("Replayed training checkpoint differs")
    doc = endpoint(p, digest, acc, snapshot)
    require_cuda(p)
    if result.exists():
        if read(result) != doc:
            raise ArithmeticError("Fitted gain vectors did not reproduce")
    elif not replay:
        save(result, doc)
    else:
        raise FileNotFoundError("Missing endpoint")
    if replay:
        data = dict(plan_sha256=digest, endpoint_sha256=sha(result), checkpoint_sha256=sha(snapshot),
                    device="cuda:0", exact_cuda_replay=True, artists=64, physical_inputs=448, repeated_fits=3)
        if proof.exists() and read(proof) != data:
            raise ArithmeticError("Recovery record changed")
        if not proof.exists():
            save(proof, data)
    print("Verified fit" if replay else "Completed fit", sha(result), flush=True)


def main():
    from .disagreement_fusion_evaluation import validate
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("fit", "replay"))
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    p = read(args.plan)
    artists, _ = validate(p, args.plan, args.sha256)
    require_cuda(p)
    configure_gpu(p)
    args.output.mkdir(parents=True, exist_ok=True)
    with record_lock(args.output / "run.lock"):
        require_cuda(p)
        fit(p, args.sha256, args.output, earlier.Renderer(p), artists, replay=args.mode == "replay")


if __name__ == "__main__":
    main()
