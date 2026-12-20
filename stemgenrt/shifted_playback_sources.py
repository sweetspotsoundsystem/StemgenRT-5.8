"""Observe three authenticated ONNX origins and send aligned samples through RAM."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from . import origin_interventions as swaps
from . import playback_trace_sources as source
from .peer_readout_training import allowed, read, sha

SCHEMA = "shifted-origin-replay-v1"
CASES = (("commercial","other_solo"), ("studio","other_solo"))
PAYLOAD = tuple(f"start_{k}" for k in swaps.ORIGINS)
SIGNALS = (*swaps.diff.STEMS, *source.INTERNAL)
DETAIL = dict(inputs=[list(v) for v in CASES], offsets=list(swaps.ORIGINS),
              signals=list(SIGNALS), weights=list(swaps.WEIGHTS), masks=list(swaps.REPLACEMENTS),
              atol=swaps.diff.ABSOLUTE, rtol=swaps.diff.RELATIVE,
              reference="released_cuda", residual="float32_left_associative", aligned=True,
              references=["original","released"], hop_samples=128, block_samples=1024)
native = source.native


def nbytes(frames):
    if type(frames) is not int or frames < 1:
        raise ValueError("At least one frame is required")
    return 4 * len(PAYLOAD) * len(SIGNALS) * 2 * frames


def validate(plan, digest, path):
    if (sha(path) != digest or read(path) != plan or plan["schema"] != SCHEMA or plan["objective"] != DETAIL
            or plan["optimizer_updates"] or plan["analytic_fits"] or plan["fit_device"] is not None
            or plan["score_device"] != "cuda" or len(plan["observations"]) != len(CASES)):
        raise ValueError("Changed replay protocol")
    prior = source._bound(plan["prior_catalogue"])
    allowed(plan)
    required = ("target_source","reverse_endpoint","native_graph","gpu_uuid","training_runtime","assessments",
                "manifest","peers","models","teacher_gain","whole_song_schedule","seed")
    if (any(plan[key] != prior[key] for key in required)
            or prior["objective"]["tolerance"] != [DETAIL["atol"],DETAIL["rtol"]]
            or not set(prior["stop_files"]) <= set(plan["stop_files"])):
        raise ValueError("Wrong separator, input set or tolerance")
    cases = []
    for (panel,kind), obs in zip(CASES, plan["observations"], strict=True):
        row, cuda = [source._bound(obs[name]) for name in ("native","cuda")]
        view = cuda["views"][kind]
        if (row["panel"] != panel or row["kind"] != kind or row["index"] != 0
                or row["device"] != "cuda:0" or row["native_device"] != "cpu" or cuda["device"] != "cuda:0"
                or row["optimizer_updates"] or not row["exact_residual"] or not row["repeat_matched"]
                or row["plan_sha256"] != plan["prior_catalogue"]["sha256"]
                or row["source_sha256"] != cuda["plan_sha256"] or row["scored_sha256"] != obs["cuda"]["sha256"]
                or cuda["plan_sha256"] != plan["whole_song_schedule"]["sha256"]
                or cuda["item"] != plan["assessments"][panel]["songs"][0]
                or row["frames"] != view["frames"] or not view["exact_residual"]):
            raise ValueError("Changed paired recording")
        cases.append((row,view))
    if sum(nbytes(row["frames"]) for row,_ in cases) != plan["transport_bytes"]:
        raise ValueError("Incorrect transport size")
    return cases


def pack(stems, extras, skip):
    """Remove only the inserted leading zero frames, after both passes finish."""
    if tuple(extras) != source.INTERNAL or type(skip) is not int or skip not in swaps.ORIGINS:
        raise ValueError("Unexpected origin or order of branches")
    if (stems.ndim != 3 or stems.shape[:2] != (4,2) or stems.shape[-1] <= skip
            or any(v.shape != stems.shape[1:] for v in extras.values())
            or any(x.dtype != np.float32 or not np.isfinite(x).all() for x in (stems, *extras.values()))):
        raise ValueError("Malformed branch estimates")
    return np.stack([y[:,skip:] for y in (*stems, *extras.values())])


def manifest(frames, values):
    if tuple(values) != PAYLOAD or sum(v.nbytes for v in values.values()) != nbytes(frames):
        raise ValueError("Unexpected transport size or order")
    hashes = {}
    for k, x in values.items():
        if x.shape != (len(SIGNALS),2,frames) or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError("Malformed aligned estimates")
        hashes[k] = native.digest(x)
    return dict(frames=frames, bytes=nbytes(frames), signals=hashes)


def receive(pipe, descriptor):
    frames = descriptor["frames"]
    if descriptor["bytes"] != nbytes(frames):
        raise ValueError("Unexpected native packet size")
    result = {}
    for key in PAYLOAD:
        result[key] = np.empty((len(SIGNALS),2,frames), np.float32)
        buf = memoryview(result[key]).cast("B")
        while buf:
            count = pipe.readinto(buf)
            if not count:
                raise EOFError("Truncated playback data")
            buf = buf[count:]
    if manifest(frames, result) != descriptor:
        raise ArithmeticError("The aligned estimates changed in transit")
    return result


def verify_native(dry, values, reference):
    aligned = [values[k][:4] for k in PAYLOAD]
    released = swaps.reconstruct(dry, aligned)
    source.verify_native(dict(original=aligned[0], released=released), reference)


def _cpu():
    if torch.cuda.is_available() or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Expected a native-only worker with CUDA hidden")


def exchange(child, x, skip):
    with child.stdin as sink:
        native.write_audio(sink, x)
    with child.stdout as stream:
        reply = native.read_audio(stream, (len(SIGNALS),2,x.shape[-1]-skip))
    if child.wait():
        raise ChildProcessError("Native playback failed")
    return reply


def measured(plan, path, digest, dry):
    _cpu()
    jobs, children = [], []
    with ExitStack() as pool:
        workers = pool.enter_context(ThreadPoolExecutor(max_workers=2))
        try:
            package = str(Path(__file__).resolve().parents[1])
            env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None,[package, os.getenv("PYTHONPATH")])))
            for skip in swaps.ORIGINS[1:]:
                allowed(plan)
                x = np.pad(dry, ((0,0),(skip,0)))
                command = [sys.executable, "-Bu", "-m", "stemgenrt.shifted_playback_sources",
                           "--plan", str(path), "--sha256", digest, "--frames", str(x.shape[-1]),
                           "--audio", native.digest(x), "--skip", str(skip)]
                proc = subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
                children.append(proc)
                jobs.append(workers.submit(exchange, proc, x, skip))
            stems, extras = source.unshifted(plan, dry)
            first = pack(stems, extras, 0)
            return dict(zip(PAYLOAD, [first, *(t.result() for t in jobs)], strict=True))
        finally:
            for proc in children:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()


def prepare(plan, path, digest, index):
    expected = validate(plan,digest,path)
    if type(index) is not int or not 0 <= index < len(CASES):
        raise ValueError("Unexpected paired input")
    row,_ = expected[index]
    dry = source.get_audio(plan, *CASES[index])
    if native.digest(dry) != row["input_sha256"]:
        raise ArithmeticError("Physical input differs from the earlier recording")
    values = measured(plan, path, digest, dry)
    allowed(plan)
    verify_native(dry, values, row)
    return values, manifest(row["frames"], values)


def worker(path, digest, frames, audio, skip):
    _cpu()
    if skip not in swaps.ORIGINS[1:] or type(skip) is not int or frames <= skip:
        raise ValueError("Unregistered playback start")
    if hasattr(os, "nice"):
        os.nice(8)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    plan = read(path)
    cases = validate(plan,digest,path)
    if frames-skip not in {v["frames"] for v,_ in cases}:
        raise ValueError("Unregistered recording length")
    x = native.read_audio(sys.stdin.buffer, (2,frames))
    if (native.digest(x) != audio or np.any(x[:,:skip])
            or native.digest(x[:,skip:]) not in {row["input_sha256"] for row,_ in cases}):
        raise ValueError("Wrong physical view")
    stems, extras = source.unshifted(plan, x)
    allowed(plan)
    native.write_audio(sys.stdout.buffer, pack(stems, extras, skip))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--frames", required=True, type=int)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--skip", required=True, type=int)
    args = parser.parse_args()
    worker(args.plan, args.sha256, args.frames, args.audio, args.skip)
