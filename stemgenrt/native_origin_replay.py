"""Run the four independent, reset ONNX passes in isolated CPU processes.

Each pass keeps the original two-hop stream and order. Transfer float32
samples through pipes. No model fitting, resampling or intermediate WAVs.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from . import accompaniment_invariant_vocals as joint
from . import concurrent_origins as origins
from . import inward_protected_full_songs as full
from . import offline_ensemble_playback as playback
from .peer_readout_training import allowed, read, sha

NATIVE = ("original", "released", "raw", "inward")
LENGTHS = dict(zip(full.PANELS, (190463, 131137, 196735), strict=True))
WIDTH = 1024


def digest(wave):
    return hashlib.sha256(np.ascontiguousarray(wave)).hexdigest()


def stereo(stems):
    return {role: digest(y) for role, y in zip(full.pilot.ROLES, stems, strict=True)}


def read_audio(pipe, shape):
    values = np.empty(shape, dtype=np.float32)
    view = memoryview(values).cast("B")
    while view:
        count = pipe.readinto(view)
        if not count:
            raise EOFError("Incomplete native waveform")
        view = view[count:]
    if pipe.read(1):
        raise ValueError("Unexpected bytes after native waveform")
    if not np.isfinite(values).all():
        raise ArithmeticError("Nonfinite native waveform")
    return values


def write_audio(pipe, audio):
    if audio.dtype != np.float32:
        raise TypeError("Expected float32 samples")
    view = memoryview(np.ascontiguousarray(audio)).cast("B")
    while view:
        count = pipe.write(view)
        if not count:
            raise BrokenPipeError("Incomplete waveform transfer")
        view = view[count:]
    pipe.flush()


def session(plan):
    source = plan["target_source"]
    if sha(source["plan"]) != source["plan_sha256"]:
        raise ValueError("Changed native donor plan")
    donor = read(source["plan"])["continued_source"]
    graph = plan["native_graph"]
    return joint.streaming_session(
        donor["plan"], donor["plan_sha256"], donor["checkpoint"], donor["checkpoint_sha256"],
        donor["arm"], graph["path"], graph["sha256"], refine_roundoff=True,
    )


def worker(path, expected, frames, audio_hash):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or torch.cuda.is_available():
        raise RuntimeError("Native verification requires a CUDA-hidden worker")
    if frames < 1 or sha(path) != expected:
        raise ValueError("Invalid native input or changed plan")
    if hasattr(os, "nice"):
        os.nice(8)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    plan = read(path)
    allowed(plan)
    dry = read_audio(sys.stdin.buffer, (2, frames))
    if digest(dry) != audio_hash:
        raise ValueError("Wrong origin at the native worker")
    with session(plan) as host:
        out = playback.stream(host, dry)
    allowed(plan)
    write_audio(sys.stdout.buffer, out)


def exchange(child, wave):
    with child.stdin as sink:
        write_audio(sink, wave)
    with child.stdout as source:
        y = read_audio(source, (4, *wave.shape))
    code = child.wait()
    if code:
        raise ChildProcessError(f"Native worker failed with status {code}")
    return y


def render_many(waves, path, expected):
    """Reassemble results by origin even if the reverse pass finishes first."""
    if len(waves) != 4:
        raise ValueError("Four native origins are required")
    results = [None] * len(waves)
    children = []
    with ExitStack() as stack:
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=len(waves)))
        tasks = {}
        try:
            for i, wave in enumerate(waves):
                full.rate_shift_ensemble.checked_mix(wave)
                cmd = [sys.executable, "-Bu", "-m", "stemgenrt.native_origin_replay",
                       "--plan", str(path), "--sha256", expected,
                       "--frames", str(wave.shape[-1]), "--audio", digest(wave)]
                child = subprocess.Popen(
                    cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    env=os.environ | {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
                                      "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
                )
                children.append(child)
                tasks[pool.submit(exchange, child, wave)] = i
            for task in as_completed(tasks):
                results[tasks[task]] = task.result()
        finally:
            for proc in children:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
    return results


def verify_bounds(dry, base, output, certificate):
    """Recompute all four distances to both zero and the dry signal per block."""
    n = dry.shape[-1]
    count = (n + WIDTH - 1) // WIDTH
    if (certificate["blocks"] != count or certificate["source_inequalities"] != 8 * count
            or certificate["violations"] or not 0 <= certificate["changed_blocks"] <= count):
        raise ArithmeticError("Incomplete native guard certificate")
    for at in range(0, n, WIDTH):
        part = slice(at, at + WIDTH)
        before = base[..., part].astype(np.float64)
        after = output[..., part].astype(np.float64)
        mix = dry[:, part].astype(np.float64)
        for center in (np.zeros_like(mix), mix):
            old = np.square(before - center).sum((1, 2))
            new = np.square(after - center).sum((1, 2))
            if not np.all(new <= old + 1.e-12 * np.maximum(1., old)):
                raise ArithmeticError("An isolated or missing source bound failed")
    return 8 * count


def stems(dry, single, released, reverse, weights):
    raw = full.fusion.blend(dry, released, reverse, weights)
    result = dict(original=single, released=released, raw=raw)
    counts = {}
    args = tuple(torch.from_numpy(x) for x in (dry, released, raw))
    for arm, module in (("inward", full.inward), ("legacy", full.protected)):
        output, proof = module.protect(*args)
        result[arm] = output.numpy()
        counts[arm] = verify_bounds(dry, released, result[arm], proof)
    for y in result.values():
        full.rate_shift_ensemble.checked_render(dry, lambda _, value=y: value)
    return result, counts


def render(dry, path, expected):
    p = read(path)
    if sha(path) != expected:
        raise ValueError("Incorrect native plan digest")
    allowed(p)
    ref = p["reverse_endpoint"]
    weights = full.read_weights(ref["path"], ref["sha256"], ref["plan_sha256"], "reverse")
    waves = origins.origins(dry)
    outputs = render_many(waves, path, expected)
    allowed(p)
    members = origins.combine(dry, waves, outputs)
    del outputs, waves
    return stems(dry, *members, weights)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--audio", required=True)
    args = parser.parse_args()
    worker(args.plan, args.sha256, args.frames, args.audio)


if __name__ == "__main__":
    main()
