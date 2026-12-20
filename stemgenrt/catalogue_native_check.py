"""Overlap frozen CPU playback with a single approved CUDA evaluation.

Continue the registered commercial and external recordings. Keep one native
input in flight. The same GPU owner also repeats each registered comparison
between inputs, avoiding competing GPU processes and preserving all hashes.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime, timezone
import os
from pathlib import Path
from time import monotonic

from . import continue_full_songs as continuation
from . import verify_native_catalogue as check
from . import postprocessing_trial as timed
from .peer_readout_training import allowed, read, record_lock, save, sha
from .rhythm_frozen import configure_gpu

full = check.full
native = check.native
SCHEMA = "catalogue-native-overlap-v1"
COUNTS = dict(studio=40, commercial=64, external=53)


def schedule():
    """Make both first recordings available early, preserving order in each catalogue."""
    groups = ("commercial", "external")
    return ([(name, 0) for name in groups] +
            [(name, i) for name in groups for i in range(1, COUNTS[name])])


def validate(p, path, digest):
    info = p["replay"]
    prior = read(info["plan"])
    source = check.trial.validate(prior, info["plan"], info["sha256"])
    rule = p["objective"]
    if (sha(path) != digest or p["schema"] != SCHEMA or p["fit_device"] is not None
            or p["optimizer_updates"] or p["analytic_fits"] or p["score_device"] != "cuda"
            or p["workers"] != 1 or p["batch_size"] != 1
            or rule["schema"] != SCHEMA or rule["counts"] != COUNTS
            or rule["postprocessing"] != timed.protocol()
            or rule["lengths"] != native.LENGTHS or rule["width"] != native.WIDTH
            or rule["protocol"] != "all_first_physical_inputs" or rule["native_cpu_only"] is not True
            or rule["host_cpus"] != p["host_cpus"] or rule["serial_references"] != p["serial_references"]
            or rule["tolerance"] != [2.e-5, 2.e-4] or rule["physical"] != list(full.pilot.KINDS)
            or rule["required"] != list(native.NATIVE)
            or rule["order"] != [list(row) for row in schedule()]
            or rule["replay_sha256"] != info["sha256"] or rule["proof"] != info["proof_sha256"]
            or rule["source_sha256"] != prior["whole_song_schedule"]["sha256"]
            or any(p[k] != prior[k] for k in ("whole_song_schedule", "assessments", "reverse_endpoint",
                     "target_source", "native_graph", "seed", "gpu_uuid", "training_runtime"))
            or any(p[k] != source[k] for k in ("target_source", "native_graph", "assessments"))
            or any(len(p["assessments"][k]["songs"]) != count for k, count in COUNTS.items())
            or not set(prior["stop_files"]).issubset(p["stop_files"])):
        raise ValueError("Unregistered native replay or changed recording schedule")
    allowed(p)
    for f, h in (p["source_bindings"] | p["input_bindings"]).items():
        if sha(f) != h:
            raise ValueError("Changed source or evidence " + str(f))
    for key in full.PANELS:
        check.reference(p["serial_references"][key], key)
    mode = continuation.approval(prior, info["sha256"], Path(info["evidence"]),
                                 info["proof"], info["proof_sha256"])
    if mode != "four":
        raise ValueError("This protocol requires the verified four-stream schedule")
    return prior


def prepare(dry, path, digest, cpus):
    """Only this thread and its fixed native children use the optional host affinity."""
    if cpus:
        os.sched_setaffinity(0, cpus)
    t = monotonic()
    estimates, bounds = native.render(dry, path, digest)
    hashes = {k: native.stereo(v) for k, v in estimates.items()}
    return estimates, bounds, hashes, monotonic() - t


class Comparison:
    """The GPU owner polls a single pending native input between physical views."""

    def __init__(self, plan, path, digest, folder, output, actor, weights, pool):
        self.p, self.path, self.digest = plan, path, digest
        self.folder, self.output, self.actor, self.weights = folder, output, actor, weights
        self.pool = pool
        self.queue = [(d, kind) for d in full.PANELS for kind in check.ALL]
        self.pending = self.media = self.label = None

    @property
    def source(self):
        return self.actor.source

    @property
    def key(self):
        return self.actor.key

    def timed(self, *args, **options):
        self.poll()
        return self.actor.timed(*args, **options)

    def launch(self, label, kind):
        allowed(self.p)
        scored = self.folder / label / "000.json"
        if not scored.exists():
            return False
        ref = self.p["serial_references"][label]
        target = self.output / label / (kind + ".json")
        target.parent.mkdir(exist_ok=True, parents=True)
        expected = check.identity(self.p, self.digest, label, kind, scored, ref)
        reference = check.reference(ref, label)
        if target.exists():
            check.validate(read(target), expected, reference)
            return True
        song = self.p["assessments"][label]["songs"][0]
        if self.label != label:
            self.media = None
            self.media = full.material(self.p, label, song, self.source)
            self.label = label
        if kind == check.FIXTURE:
            start = song["offsets"][0]
            wave = self.media["mixture"][:, start:start + expected["frames"]].contiguous()
            truth = None
        else:
            wave, truth = full.physical(self.media, kind)
        if tuple(wave.shape) != (2, expected["frames"]):
            raise ValueError("Incomplete replay audio")
        dry = wave.numpy()
        audio_hash = native.digest(dry)
        if kind == check.FIXTURE and audio_hash != reference["fixture"]:
            raise ArithmeticError("Unexpected reference waveform")
        print(datetime.now(timezone.utc).isoformat(), "native-start", label, kind, flush=True)
        job = self.pool.submit(prepare, dry, self.path, self.digest, self.p["host_cpus"])
        self.pending = (job, wave, truth, audio_hash, scored, target, expected, reference)
        return True

    def finish(self):
        job, wave, truth, audio_hash, scored, target, expected, reference = self.pending
        estimates, bounds, hashes, seconds = job.result()
        allowed(self.p)
        if sha(scored) != expected["scored_sha256"] or native.digest(wave.numpy()) != audio_hash:
            raise ArithmeticError("Changed recording during native replay")
        kind = expected["kind"]
        reference_path = self.actor.original() if isinstance(self.actor, timed.fast.Engine) else nullcontext(self.actor)
        with reference_path as original:
            if kind == check.FIXTURE:
                result = check.fixture(wave.numpy(), estimates, self.weights, original, reference)
            else:
                control = read(scored)["views"][kind]
                result = check.whole(wave, truth, estimates, self.weights, original, control)
        row = expected | dict(input_sha256=audio_hash, native_sha256=hashes, seconds=seconds,
                              comparison=result, bounds=bounds, exact_residual=True, repeat_matched=True)
        check.validate(row, expected, reference)
        if target.exists():
            raise FileExistsError(target)
        save(target, row)
        if read(target) != row:
            raise ArithmeticError("Native result changed during save")
        print(datetime.now(timezone.utc).isoformat(), "native-done", expected["panel"],
              kind, round(seconds, 2), {k: v["outside"] for k, v in result.items()}, flush=True)
        self.pending = None

    def poll(self, *, wait=False):
        allowed(self.p)
        if self.pending:
            if not wait and not self.pending[0].done():
                return
            self.finish()
        while self.queue and self.pending is None:
            if not self.launch(*self.queue[0]):
                if wait:
                    raise ValueError("Missing first recording for comparison")
                return
            self.queue.pop(0)
        if not self.queue and self.pending is None:
            self.media = None

    def drain(self):
        while self.queue or self.pending:
            self.poll(wait=True)


def run(p, prior, path, digest, output, proof, proof_sha):
    """Existing recording and replay proofs remain immutable. Save the extra audit separately."""
    info = p["replay"]
    root = Path(p["whole_song_schedule"]["plan"]).parent
    folder = root / "records"
    selection = timed.approval(p, prior, digest, output / "postprocessing", proof, proof_sha)
    configure_gpu(p)
    renderer = full.direction.Renderer(prior)
    if selection == timed.fast.KEY:
        actor = timed.fast.Engine(renderer)
        actor.choose(selection)
        execution, replay_proof = digest, proof_sha
    else:
        actor = check.trial.replay.Engine(renderer, "four")
        execution, replay_proof = info["sha256"], info["proof_sha256"]
    print("Approved recording method", selection, execution, flush=True)
    weights = full.load_weights(prior)
    completed = {}
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            audit = Comparison(p, path, digest, folder, output, actor, weights, pool)
            audit.poll()
            for label, index in schedule():
                allowed(p)
                continuation.recording(prior, execution, replay_proof, label,
                                       index, audit, weights, folder)
                name = f"{label}/{index:03}.json"
                completed[name] = sha(folder / name)
            audit.drain()
        except BaseException as error:
            # Allow a supervisor to terminate all workers during a CUDA failure
            # even if the pending native pass has not returned from its host.
            save(output / "interrupted.json", dict(plan_sha256=digest, reason=type(error).__name__))
            raise
    allowed(p)
    native_result = check.summary(p, digest, folder, output)
    save(output / "result.json", dict(plan_sha256=digest, replay_plan_sha256=info["sha256"],
         source_sha256=p["whole_song_schedule"]["sha256"], proof_sha256=info["proof_sha256"],
         recordings=completed, native=native_result, optimizer_updates=0, method=selection,
         execution_plan_sha256=execution, replay_proof_sha256=replay_proof, postprocessing_sha256=proof_sha,
         deployment_qualified=False))
    print("Checked", len(completed), "recordings and", native_result["views"], "repeats", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("trial", "score"))
    parser.add_argument("--proof", type=Path)
    parser.add_argument("--proof-sha256")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    p = read(args.plan)
    root = Path(p["whole_song_schedule"]["plan"]).parent
    args.output.mkdir(exist_ok=True, parents=True)
    with record_lock(root / "run.lock"):
        prior = validate(p, args.plan, args.sha256)
        if args.stage == "trial":
            timed.measure(p, prior, args.sha256, args.output / "postprocessing")
        elif args.proof is None or not args.proof_sha256:
            raise ValueError("Scoring requires the independent timing proof")
        else:
            run(p, prior, args.plan, args.sha256, args.output, args.proof, args.proof_sha256)


if __name__ == "__main__":
    main()
