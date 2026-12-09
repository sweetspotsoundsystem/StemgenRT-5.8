"""Run the trained residual vocal caller in parallel with conditioned Bass."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from . import bounded_residual_vocals as bounds, drum_conditioned_bass as cascade
from . import residual_vocal, vocal_correction_shrinkage as shrink
from .peer_readout_training import read, sha

SCHEMA = "parallel-residual-vocals-v1"
ARMS = ("serial", "parallel")
HOP = cascade.HOP


def load_settings(p, path, digest, device):
    ref = p["shrinkage"]
    if sha(ref["plan"]) != ref["plan_sha256"] or digest != ref["checkpoint_sha256"]:
        raise ValueError("Changed calibrated vocal source")
    upstream = read(ref["plan"])
    if p["schema"] != SCHEMA or any(p[k] != upstream[k] for k in ("teacher", "peers", "projected_reference", "correction_gain", "teacher_gain")):
        raise ValueError("The early and serial callers must share the same trained specialists")
    knots = shrink.load(upstream, path, digest, ref["plan_sha256"], device)["constant"]
    if knots.tolist() != [.75, .75, .75] or p["correction_gain"] != .7:
        raise ValueError("Unexpected fixed post-projection gain")
    return knots


def correction(mix, voice, extra, fraction, knots, *, refine_roundoff=False):
    projected = bounds.project(mix, voice, extra, "nearest_waveform", .7, refine_roundoff=refine_roundoff)
    return shrink.estimate(mix, voice, projected, fraction, knots[None])[0]


@torch.inference_mode()
def signals(peers, mix, device, bass_gain, donor, knots, arms=ARMS, *, refine_roundoff=False, block=None):
    if not arms or not set(arms) <= set(ARMS) or len(set(arms)) != len(arms):
        raise ValueError("Choose distinct residual vocal schedules")
    options = {} if block is None else {"block": block}
    return scheduled_signals(peers, mix, device, bass_gain, knots, {a:(a,donor) for a in arms}, refine_roundoff=refine_roundoff, **options)


@torch.inference_mode()
def scheduled_signals(peers, mix, device, bass_gain, knots, callers, *, refine_roundoff=False, block=None):
    if not callers or any(schedule not in ARMS for schedule,_ in callers.values()):
        raise ValueError("Choose a registered input schedule for each vocal donor")
    options = {} if block is None else {"block": block}
    drums, first, bass, voice, serial = residual_vocal.base_signals(peers, mix, device, bass_gain, **options)
    inputs = {"serial": serial, "parallel": mix - ((drums + first) + voice)}
    scores, certificates = {}, {}
    for arm,(schedule,donor) in callers.items():
        extra = cascade.stream(donor, inputs[schedule], device, **options)
        result = torch.empty_like(voice)
        maxima = torch.zeros((len(mix), 3, 2), dtype=torch.float64, device=device)
        history = torch.zeros((len(mix), 2, shrink.WINDOW-1), dtype=torch.float64, device=device)
        for left in range(0, mix.shape[-1], cascade.BLOCK):
            sl = slice(left, left+cascade.BLOCK)
            m, v, x = (t[..., sl].to(device) for t in (mix, voice, extra))
            fraction, history = shrink.activity(m, v, history)
            corrected = correction(m, v, x, fraction, knots, refine_roundoff=refine_roundoff)
            result[..., sl] = corrected.cpu()
            if not certificates:
                for k, wave in enumerate((drums, bass)):
                    stem = wave[..., sl].to(device)
                    maxima[:, k] = torch.maximum(maxima[:, k], bounds.bound_ratios(m, stem, stem))
            maxima[:, 2] = torch.maximum(maxima[:, 2], bounds.bound_ratios(m, v, corrected))
        if certificates:
            maxima[:, :2] = next(iter(certificates.values()))[:, :2]
        scores[arm], certificates[arm] = result, maxima
    return (drums, first, bass, voice, {}), scores, certificates


@torch.inference_mode()
def render(peers, mix, device, bass_gain, donor, knots, arm, *, refine_roundoff=False, block=None):
    options = {} if block is None else {"block": block}
    (d, _, b, _, _), stems, _ = signals(peers, mix, device, bass_gain, donor, knots, (arm,), refine_roundoff=refine_roundoff, **options)
    v = stems[arm]
    return torch.stack((d, b, v, mix-((d+b)+v)), 1)


class _Branch:
    def __init__(self, session):
        self.session = session
        self.inputs = session.get_inputs()
        self.reset()

    def reset(self):
        self.state = [np.zeros(node.shape, np.float32) for node in self.inputs[1:]]

    def run(self, wave):
        inputs = dict(zip((n.name for n in self.inputs), (wave, *self.state), strict=True))
        output, *self.state = self.session.run(None, inputs)
        return output


class ParallelSession:
    """Own three ONNX sessions and emit physical hop t after receiving hop t+2."""
    graph_alignment_samples = 2 * HOP
    flush_hops = 2
    worker_count = 2

    @classmethod
    def from_plan(cls, plan_path, plan_sha256, *, trace=None):
        if sha(plan_path) != plan_sha256:
            raise ValueError("Changed parallel caller plan")
        p = read(plan_path)
        knots = load_settings(p, p["shrinkage"]["checkpoint"], p["shrinkage"]["checkpoint_sha256"], "cpu")
        ref = p["projected_reference"]
        expected = dict(arm="projected_objective",plan_sha256=ref["plan_sha256"],checkpoint_sha256=ref["checkpoint_sha256"])
        return cls.from_graphs(p["parallel_graphs"],p["teacher_gain"],knots,"projected_vocal_expert",expected,trace=trace)

    @classmethod
    def from_graphs(cls,paths,bass_gain,knots,origin_key,expected,*,trace=None,refine_roundoff=False):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.add_session_config_entry("mlas.disable_kleidiai", "1")
        def session(role):
            entry = paths[role]
            graph = Path(entry["path"]).read_bytes()
            if hashlib.sha256(graph).hexdigest() != entry["sha256"]:
                raise ValueError("Changed " + role + " ONNX graph")
            return ort.InferenceSession(graph, opts, providers=["CPUExecutionProvider"])
        parent, bass, donor = (session(role) for role in ("parent", "bass", "donor"))
        details = lambda sess, key: json.loads(sess.get_modelmeta().custom_metadata_map[key])
        base = details(parent, "stemgenrt.experimental")
        part = details(bass, "stemgenrt_partition")
        voc = details(donor, "stemgenrt.experimental")
        origin = voc["provenance"].get(origin_key,{})
        if (part["parent_sha256"] != paths["parent"]["sha256"] or part["source"] != "bass"
                or origin.get("parents") != base["child_weight_sha256"] or any(origin.get(k)!=v for k,v in expected.items())
                or base["architecture"]["graph_alignment_samples"] != HOP or voc["architecture"]["graph_alignment_samples"] != HOP):
            raise ValueError("Incompatible first-stage or second-stage ONNX graphs")
        session = cls(parent, bass, donor, bass_gain, knots, trace=trace)
        session.refine_roundoff = refine_roundoff
        return session

    def __init__(self, parent, bass, donor, bass_gain, knots, *, trace=None):
        self.parent, self.bass, self.donor = (_Branch(s) for s in (parent, bass, donor))
        self.bass_gain, self.knots, self.trace = bass_gain, knots, trace
        self.refine_roundoff = False
        self.fade = (.5-.5*np.cos(np.arange(HOP)*np.pi/(HOP-1))).astype(np.float32)
        self.workers = ThreadPoolExecutor(max_workers=self.worker_count)
        self.reset()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.workers.shutdown(wait=True)

    def reset(self):
        for branch in (self.parent, self.bass, self.donor):
            branch.reset()
        self.previous = self.pending = None
        self.power = np.zeros((3, 16), dtype=np.float64)
        self.last_gate = np.float32(0.)
        self.history = torch.zeros((1, 2, shrink.WINDOW-1), dtype=torch.float64)

    def _envelope(self, mix, bass):
        rm, rb, rr = np.sqrt(self.power.mean(-1))
        den = max(float(rm), 1e-8)
        ramp = lambda r: np.clip((r-.02)/.08, 0., 1.)
        gate = np.float32(ramp(rb/den)*ramp(rr/den)*np.clip((rm-.002)/.008, 0., 1.))
        envelope = self.last_gate + (gate-self.last_gate)*self.fade
        self.last_gate = gate
        self.power[:, :-1] = self.power[:, 1:]
        self.power[:, -1] = np.square(np.stack((mix, bass, mix-bass)), dtype=np.float64).mean((1, 2, 3))
        return envelope

    def _call(self, name, branch, audio):
        if self.trace is None:
            return branch.run(audio)
        start = perf_counter_ns()
        result = branch.run(audio)
        self.trace(name, start, perf_counter_ns())
        return result

    def submit_vocals(self, early, voice):
        return (self.workers.submit(self._call, "vocals", self.donor, early),)

    def vocal_residual(self, estimates, voice):
        return estimates[0]

    def vocal_output(self, mix, voice, extra):
        fraction, self.history = shrink.activity(mix, voice, self.history)
        return correction(mix, voice, extra, fraction, self.knots, refine_roundoff=self.refine_roundoff)

    def step(self, chunk, valid=HOP):
        if chunk.shape != (1, 2, HOP) or chunk.dtype != np.float32 or type(valid) is not int or not 0 <= valid <= HOP:
            raise ValueError("Expected a stereo float32 hop with a valid sample count")
        raw = chunk.copy()
        raw[..., valid:] = 0
        current = self.parent.run(raw)
        previous = self.previous
        self.previous = (raw, valid)
        result = np.zeros((1, 4, 2, HOP), dtype=np.float32)
        if previous is None:
            return result
        mix, length = previous
        current[..., length:] = 0
        drums, first, voice, early = (current[:, i] for i in range(4))
        bass_task = self.workers.submit(self._call, "bass", self.bass, mix-drums)
        vocal_tasks = self.submit_vocals(early, voice)
        next_pending = (mix, drums, first, voice, self._envelope(mix, first), length)
        second = bass_task.result()[:, 0]
        estimates = tuple(task.result()[:, 0] for task in vocal_tasks)
        delayed, self.pending = self.pending, next_pending
        if delayed is None:
            return result
        m, d, b, v, gate, n = delayed
        if n:
            trimmed = slice(0, n)
            refined = b[..., trimmed] + self.bass_gain*(gate[trimmed]*(second[..., trimmed]-b[..., trimmed]))
            extra = self.vocal_residual(estimates, v)
            mt, vt, xt = (torch.from_numpy(x[..., trimmed]) for x in (m, v, extra))
            predicted = self.vocal_output(mt, vt, xt).numpy()
            result[:, 0, :, trimmed] = d[..., trimmed]
            result[:, 1, :, trimmed] = refined
            result[:, 2, :, trimmed] = predicted
            result[:, 3, :, trimmed] = m[..., trimmed] - ((d[..., trimmed]+refined)+predicted)
        return result
