"""Recover matching native controls and observe the unshifted separator's inputs.

All PCM data stays on the local machine. The paired evaluator consumes the
full recordings from an ordered pipe, without loading a model on the host
for training or serializing full renders to disk.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import torch

from . import concurrent_origins as streams
from . import data, native_origin_replay as native
from . import playback_differences as differences
from .peer_readout_training import allowed, read, sha

SCHEMA = "paired-playback-trace-v1"
CASES = (("studio","vocals_solo"), ("studio","bass_solo"), ("commercial","natural"), ("studio","natural"))
INTERNAL = ("first_bass", "second_bass", "first_vocals", "residual_vocals")
PAYLOAD = (*INTERNAL, "original", "released", "raw")
FULL = native.full
DETAIL = dict(inputs=[list(v) for v in CASES], internal=list(INTERNAL), scalar_atol=differences.ABSOLUTE,
              scalar_rtol=differences.RELATIVE, samples_per_block=1024, saved_regions=8, hop_samples=128,
              channels=2, complete_arms=list(differences.ARMS), same_input=list(differences.CONTRASTS))


def _bound(reference):
    path = Path(reference["path"])
    if sha(path) != reference["sha256"]:
        raise ValueError("A required upstream observation changed")
    return read(path)


def validate(plan, digest, path):
    if (sha(path) != digest or read(path) != plan or plan["schema"] != SCHEMA or plan["objective"] != DETAIL
            or plan["optimizer_updates"] or plan["analytic_fits"] or plan["fit_device"] is not None
            or plan["score_device"] != "cuda" or len(plan["observations"]) != len(CASES)):
        raise ValueError("Changed numerical protocol")
    allowed(plan)
    prior = _bound(plan["prior_catalogue"])
    fields = ("target_source","reverse_endpoint","native_graph","gpu_uuid","training_runtime","assessments",
              "manifest","peers","models","teacher_gain","whole_song_schedule","seed")
    if (any(plan[k] != prior[k] for k in fields) or not set(prior["stop_files"]) <= set(plan["stop_files"])
            or prior["objective"]["tolerance"] != [differences.ABSOLUTE, differences.RELATIVE]):
        raise ValueError("Changed recording or separator")
    expected = []
    for (group, kind), source in zip(CASES, plan["observations"], strict=True):
        row = _bound(source["native"])
        signed = _bound(source["cuda"])
        if (row["panel"] != group or row["kind"] != kind or row["index"] != 0
                or row["device"] != "cuda:0" or row["native_device"] != "cpu"
                or row["optimizer_updates"] or not row["exact_residual"] or not row["repeat_matched"]
                or row["plan_sha256"] != plan["prior_catalogue"]["sha256"]
                or row["source_sha256"] != signed["plan_sha256"] or signed["plan_sha256"] != plan["whole_song_schedule"]["sha256"]
                or signed["device"] != "cuda:0" or row["scored_sha256"] != source["cuda"]["sha256"]
                or row["frames"] != signed["views"][kind]["frames"] or not signed["views"][kind]["exact_residual"]):
            raise ValueError("Mismatched complete recording")
        expected.append((row, signed["views"][kind]))
    if plan["transport_bytes"] != sum(nbytes(v["frames"]) for v,_ in expected):
        raise ValueError("Incorrect reference size")
    return expected


def nbytes(n):
    if type(n) is not int or n < 1:
        raise ValueError("Expected at least one frame")
    return (2*len(INTERNAL) + 3*4*2) * n * 4


def _shape(name, n):
    return (2,n) if name in INTERNAL else (4,2,n)


def manifest(frames, values):
    if tuple(values) != PAYLOAD:
        raise ValueError("Incorrect order of paired signals")
    out = {}
    for k, v in values.items():
        if v.shape != _shape(k, frames) or v.dtype != np.float32 or not np.isfinite(v).all():
            raise ValueError("Incomplete or nonfinite local waveform")
        out[k] = native.digest(v)
    if sum(v.nbytes for v in values.values()) != nbytes(frames):
        raise ValueError("Incorrect payload size")
    return dict(frames=frames, bytes=nbytes(frames), signals=out)


def receive(pipe, descriptor):
    n = descriptor["frames"]
    if descriptor["bytes"] != nbytes(n):
        raise ValueError("Inconsistent transport size")
    values = {}
    for k in PAYLOAD:
        array = np.empty(_shape(k,n), np.float32)
        part = memoryview(array).cast("B")
        while part:
            count = pipe.readinto(part)
            if not count:
                raise EOFError("Short playback payload")
            part = part[count:]
        values[k] = array
    if manifest(n, values) != descriptor:
        raise ValueError("A reference signal changed in transport")
    return values


def get_audio(plan, group, kind, tracks=None):
    """Use the identical authenticated recording and physical intervention."""
    allowed(plan)
    song = plan["assessments"][group]["songs"][0]
    if tracks is None and group == "studio":
        source = plan["manifest"]
        dataset = data.load_manifest(source["path"], expected_sha256=source["sha256"], verify_audio_hashes=False)
        tracks = {t.track_id:t for t in dataset.tracks}
    material = FULL.material(plan, group, song, SimpleNamespace(tracks=tracks))
    wave, _ = FULL.physical(material, kind)
    return np.ascontiguousarray(wave.numpy())


class _Last:
    """Observe a branch return after its future joins. Its state and samples are untouched."""
    def __init__(self, branch):
        self.branch = branch
        self.last = None

    def reset(self):
        self.last = None
        self.branch.reset()

    def run(self, audio):
        self.last = self.branch.run(audio)
        return self.last


class Observation:
    """Read first-stage estimates from the delayed hop and the matching two second passes."""
    def __init__(self, session, dry):
        self.host = session
        self.dry = dry
        self.graph_alignment_samples = session.graph_alignment_samples
        self.flush_hops = session.flush_hops
        self.extras = {k:np.empty_like(dry) for k in INTERNAL}
        self.at = 0

    def __enter__(self):
        self.children = self.host.bass, self.host.donor
        self.host.bass, self.host.donor = map(_Last, self.children)
        return self

    def __exit__(self, *exc):
        self.host.bass, self.host.donor = self.children

    def reset(self):
        self.host.reset()
        self.at = 0

    def step(self, block, valid):
        old = self.host.pending
        output = self.host.step(block, valid)
        if old is None or not old[-1]:
            if np.any(output):
                raise ValueError("Unexpected output during alignment")
            return output
        mix, drums, bass, vocals, _, n = old
        sl = slice(self.at, self.at+n)
        if (not np.array_equal(mix[0,:,:n],self.dry[:,sl])
                or not np.array_equal(drums[0,:,:n],output[0,0,:,:n])):
            raise ArithmeticError("Trace lost alignment with the physical hop")
        signals = (bass[0], self.host.bass.last[0,0], vocals[0], self.host.donor.last[0,0])
        for name, values in zip(INTERNAL, signals, strict=True):
            self.extras[name][:,sl] = values[:,:n]
        self.at += n
        return output


def unshifted(plan, dry):
    with native.session(plan) as session, Observation(session, dry) as tapped:
        separated = native.playback.stream(tapped, dry)
        if tapped.at != dry.shape[-1]:
            raise ArithmeticError("Trace did not consume all samples")
        return separated, tapped.extras


def measured_origins(plan, path, digest, wave):
    """Use the existing independent CPU worker for each remaining view."""
    if torch.cuda.is_available() or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Native tracing requires hidden CUDA")
    waves = streams.origins(wave)
    jobs, processes = [], []
    with ExitStack() as pool:
        workers = pool.enter_context(ThreadPoolExecutor(max_workers=3))
        try:
            for x in waves[1:]:
                allowed(plan)
                command = [sys.executable, "-Bu", "-m", "stemgenrt.native_origin_replay",
                           "--plan", str(path), "--sha256", digest,
                           "--frames", str(x.shape[-1]), "--audio", native.digest(x)]
                package = str(Path(__file__).resolve().parents[1])
                paths = [package, *filter(None, os.getenv("PYTHONPATH", "").split(os.pathsep))]
                proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        env=dict(os.environ, PYTHONPATH=os.pathsep.join(paths)))
                processes.append(proc)
                jobs.append(workers.submit(native.exchange, proc, x))
            original, extras = unshifted(plan, wave)
            outputs = [original, *(t.result() for t in jobs)]
        finally:
            for proc in processes:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
    return streams.combine(wave, waves, outputs), extras


def verify_native(arms, reference):
    for name,value in arms.items():
        if native.stereo(value) != reference["native_sha256"][name]:
            raise ArithmeticError("An observed native recording changed")


def prepare(plan, path, digest, index):
    expected = validate(plan, digest, path)
    if type(index) is not int or not 0 <= index < len(CASES):
        raise ValueError("Unregistered playback case")
    row, _ = expected[index]
    dry = get_audio(plan,*CASES[index])
    if native.digest(dry) != row["input_sha256"]:
        raise ValueError("Changed physical input")
    base, extra = measured_origins(plan, path, digest, dry)
    allowed(plan)
    endpoint = plan["reverse_endpoint"]
    weights = FULL.read_weights(endpoint["path"],endpoint["sha256"],endpoint["plan_sha256"],"reverse")
    native_arms, proof = native.stems(dry,*base,weights)
    verify_native(native_arms, row)
    if proof != row["bounds"]:
        raise ArithmeticError("Changed native protection evidence")
    payload = extra | {key:native_arms[key] for key in PAYLOAD if key not in INTERNAL}
    return payload, manifest(row["frames"], payload)
