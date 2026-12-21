"""Replay a complete CUDA ensemble and cross selected ONNX states on the 43-sample start."""
import argparse
from pathlib import Path

import numpy as np
import torch

from . import bass_state_crossover as cross
from . import shifted_playback_diagnostic as playback
from .peer_readout_training import allowed, read, record_lock, save, sha
from .rhythm_frozen import configure_gpu

SCHEMA = "bass-state-crossover-v1"
PROTOCOL = "04aa94e0f0d69a30f0d27a5ff55cd719da3eaceb285f52377ea2b3999dcfa58c"
ORIGINAL = "8bde987d778a4ef244d4293db7bbe0423bba970966275432ad0cee611d755535"
RESULT = "32d82f1e6778ab9cb507d7f8c9fca3a66ada6ef9e1825888f5ca6c876e855a0a"
METHOD = "8b8314c3b8de1074d184c0c8f46081d37b7223bead985885fee506b37f22d594"
STATES = "f9e9d5c562642eb686d9ce80aae3fbd13ae60cfd387a41f1119b002c73ba3495"
RULE = dict(version=SCHEMA, original_plan=ORIGINAL, original_result=RESULT, native_method=METHOD,
            native_states=STATES, cases=[list(case) for case in playback.samples.CASES],
            offset=cross.OFFSET, signal="first_bass", paired="second_bass", block=cross.BLOCK,
            prime=cross.PRIME, target=[cross.LEFT, cross.RIGHT], leads=list(cross.LEADS), panels=2,
            order=list(cross.ORDER), masks=list(cross.MASKS), primary_mask=15, primary_lead=0,
            thresholds=dict(absolute=cross.ABSOLUTE, relative=cross.RELATIVE, reference="unchanged_cuda"),
            decision=dict(minimum_net_percent=90, maximum_introduced_percent=1, control_outside=0),
            training=False, optimizer_updates=0, analytic_fits=0, deployment_qualified=False)
REGION = slice(cross.LEFT + cross.OFFSET, cross.RIGHT + cross.OFFSET)
LENGTH = cross.END + cross.PRIME
digest_wave = playback.native.digest
streams = playback.source.streams


def reference(plan, name, fixed):
    info = plan[name]
    path = Path(info["path"])
    if (info["sha256"] != fixed or plan["input_bindings"].get(str(path)) != fixed
            or sha(path) != fixed):
        raise ValueError("Changed crossover reference " + name)
    return path, read(path)


def validate(plan, path, digest):
    if (sha(path) != digest or read(path) != plan or plan["schema"] != SCHEMA or plan["objective"] != RULE
            or plan["score_device"] != "cuda" or plan["fit_device"] is not None or plan["optimizer_updates"]
            or plan["analytic_fits"] or cross.BLOCK != streams.BLOCK or cross.PRIME != streams.HOP
            or playback.samples.PAYLOAD[1] != "start_43"
            or tuple(playback.samples.SIGNALS[4:6]) != ("first_bass", "second_bass")):
        raise ValueError("Changed crossover design, device or playback geometry")
    allowed(plan)
    _, protocol = reference(plan, "crossover_protocol", PROTOCOL)
    prev_path, prev = reference(plan, "origin_plan", ORIGINAL)
    result_path, result = reference(plan, "origin_result", RESULT)
    _, method = reference(plan, "anchors_protocol", METHOD)
    receipts, report = reference(plan, "anchors", STATES)
    fixed = protocol["inputs"]
    if (protocol["rule"] != RULE or protocol["interventions_completed"] != 0
            or any(plan["input_bindings"].get(k) != v or sha(k) != v for k, v in fixed.items())
            or result["plan_sha256"] != ORIGINAL or method["plan"] != ORIGINAL
            or report["protocol"] != METHOD or report["restores"] != len(report["records"]) or report["restores"] != 12
            or method["state_names"] != list(cross.NAMES) or method["target_with_padding"] != [REGION.start, REGION.stop]
            or any(plan[key] != prev[key] for key in ("target_source", "reverse_endpoint", "native_graph",
                   "gpu_uuid", "training_runtime", "assessments", "manifest", "peers", "models",
                   "teacher_gain", "whole_song_schedule", "seed", "observations"))
            or not set(prev["stop_files"]).issubset(plan["stop_files"])):
        raise ValueError("Unmatched Bass state or original input")
    views = playback.samples.validate(prev, ORIGINAL, prev_path)
    cases = []
    for i, (panel, kind) in enumerate(playback.samples.CASES):
        item = method["panels"][i]
        f = result_path.parent / f"case-{i}.json"
        old = read(f)
        native, signed = views[i]
        target = Path(plan["targets"][panel])
        if (sha(f) != fixed[str(f)] or result["files"][f.name] != sha(f) or old["plan_sha256"] != ORIGINAL
                or old["input_sha256"] != native["input_sha256"] or old["frames"] != native["frames"]
                or (old["index"], old["panel"], old["kind"]) != (i, panel, kind) or old["frames"] < LENGTH
                or item["record_sha256"] != sha(f) or old["host"]["signals"]["start_43"] != item["expected"]
                or fixed.get(str(target)) != sha(target) or target.name != panel + "-target.npy"):
            raise ValueError("Changed paired recording or target")
        refs = []
        for j, lead in enumerate(cross.LEADS):
            rec = report["records"][i*len(cross.LEADS)+j]
            start, hop = cross.boundary(lead)
            file = receipts.parent / rec["file"]
            if (rec["panel"] != panel or rec["lead"] != lead or rec["hop"] != hop or rec["emitted_start"] != start
                    or rec["protocol"] != METHOD or rec["file"] != f"{panel}-{lead:02d}.npz"
                    or fixed.get(str(file)) != rec["sha256"] or sha(file) != rec["sha256"]):
                raise ValueError("Incorrect state boundary")
            refs.append((file, rec))
        cases.append((old, signed, target, refs))
    return cases


class Capture(playback.Observed):
    """Retain two full block-aligned prefixes without changing the original scheduler."""
    def group(self, name, inputs):
        outputs = super().group(name, inputs)
        if name == "bass":
            if getattr(self, "pair", None) is not None or len(inputs) != 4:
                raise ArithmeticError("Unexpected Bass schedule")
            self.pair = tuple(t[..., :LENGTH].contiguous().clone() for t in (inputs[1], outputs[1]))
        return outputs


def original(actor, dry, old, signed):
    actor.pair = None
    gpu, released = actor.capture(dry)
    wave, output = actor.pair
    actor.pair = None
    manifest = playback.samples.manifest(old["frames"], gpu)
    if (manifest != old["cuda"]
            or playback.diagnostic.channel_hashes(gpu["start_0"][:4]) != signed["hashes"]["original"]
            or playback.diagnostic.channel_hashes(released) != signed["hashes"]["released"]
            or any(v.shape != (2, 2, LENGTH) or v.dtype != torch.float32
                   or v.device.type != "cpu" or not torch.isfinite(v).all() for v in (wave, output))
            or digest_wave(wave[0].numpy()) != digest_wave(np.pad(
                dry[:, :LENGTH-cross.OFFSET], ((0,0),(cross.OFFSET,0))))
            or digest_wave(output[..., cross.OFFSET:].numpy()) != digest_wave(
                gpu["start_43"][4:6, :, :LENGTH-cross.OFFSET])):
        raise ArithmeticError("The original complete CUDA playback changed")
    return wave, output


def advance(task, plan, snapshots=None):
    if task.next % cross.BLOCK or task.next >= cross.END:
        raise ValueError("Invalid prefix length")
    while task.next < cross.END:
        if task.next % (cross.BLOCK * 16) == 0:
            allowed(plan)
        task.step()
        if snapshots is not None and task.next in snapshots:
            cross.validate_state(task.state, 2, task.result.device)
            snapshots[task.next] = cross.clone(task.state)
    if task.next != cross.END or not bool(task.ok):
        raise ArithmeticError("Lost alignment in a replayed suffix")


def check_scores(native, ref, trial, stats):
    """Independently check every exception and both scalar error measurements."""
    host, baseline, candidate = (x.cpu().numpy().astype(np.float64) for x in (native, ref, trial))
    limit = 0.00002 + np.abs(baseline) * 0.0002
    e = np.abs(candidate-host)
    expected = e > limit
    old = np.abs(baseline-host) > limit
    if (stats["peak"] != e.max() or not np.array_equal(expected, cross.unpack(stats["locations"]))
            or not np.isclose((e*e).sum(), stats["squared_error"], rtol=1.e-12, atol=0.)
            or stats["outside"] != expected.sum() or stats["original"] != old.sum()
            or stats["retained"] != np.count_nonzero(expected & old)
            or stats["introduced"] != np.count_nonzero(expected & ~old)
            or stats["cleared"] != np.count_nonzero(~expected & old)):
        raise ArithmeticError("Device and host comparisons disagree")


def one_boundary(task, plan, initial, native, target, baseline, lead):
    start, hop = cross.boundary(lead)
    ref = baseline[0, :, REGION]
    trials, no_tail = [], []
    for mask in cross.MASKS:
        allowed(plan)
        task.state = cross.replace(initial, native, mask)
        task.ok.fill_(True)
        task.next = start
        advance(task, plan)
        suffix = task.result[0, :, start:cross.END]
        if (not cross.identical(task.result[1, :, start:cross.END], baseline[1, :, start:cross.END])
                or (mask == 0 and not cross.identical(suffix, baseline[0, :, start:cross.END]))
                or not torch.isfinite(suffix).all()):
            raise ArithmeticError("A paired or identity playback changed")
        # Hash each entire suffix after the first emitted hop. Retain no audio on disk.
        following = digest_wave(suffix[:, cross.PRIME:].cpu().numpy())
        if mask < 16:
            no_tail.append(following)
        elif following != no_tail[mask-16]:
            raise ArithmeticError("The overlap tail changed a later sample")
        out = task.result[0, :, REGION]
        stats = cross.compare(target, ref, out)
        check_scores(target, ref, out, stats)
        trials.append(dict(mask=mask, output_sha256=digest_wave(out.cpu().numpy()),
                           after_tail_sha256=following, **stats))
    return dict(lead=lead, start=start, hop=hop, state_errors=cross.state_errors(initial, native),
                paired_repeats=len(trials), tail_pairs=len(no_tail), trials=trials,
                effects=cross.contributions([v["outside"] for v in trials]))


def replay(actor, plan, wave, output, target, refs):
    stream, child = actor.streams[1], actor.models[1]["bass"]
    bounds = []
    stream.wait_stream(actor.owner)
    with torch.cuda.stream(stream):
        task = streams.Sweep(child, wave.to("cuda"))
        snapshots = {cross.boundary(lead)[0]: None for lead in cross.LEADS}
        advance(task, plan, snapshots)
        baseline = task.result[..., :cross.END].contiguous().clone()
        if (not cross.identical(baseline, output[..., :cross.END].to("cuda"))
                or any(s is None for s in snapshots.values())):
            raise ArithmeticError("Paired sweep did not reproduce the original waveform")
        expected = torch.from_numpy(target).to("cuda")
        for lead, (file, rec) in zip(cross.LEADS, refs, strict=True):
            allowed(plan)
            native = cross.read_state(file, rec["state_sha256"], "cuda")
            initial = snapshots[cross.boundary(lead)[0]]
            bounds.append(one_boundary(task, plan, initial, native, expected, baseline, lead))
            print(file.stem, "complete", len(bounds), flush=True)
    actor.owner.wait_stream(stream)
    return bounds


@torch.inference_mode()
def score(plan, digest, index, actor, case):
    allowed(plan)
    old, signed, target_file, refs = case
    dry = playback.source.get_audio(plan, old["panel"], old["kind"], actor.source.tracks)
    if digest_wave(dry) != old["input_sha256"]:
        raise ArithmeticError("The recording changed")
    wave, output = original(actor, dry, old, signed)
    bank = np.load(target_file, allow_pickle=False)
    if (bank.shape != (8, 2, cross.RIGHT-cross.LEFT) or bank.dtype != np.float32
            or not np.isfinite(bank).all()
            or any(digest_wave(bank[4]) != record["target_sha256"] for _, record in refs)):
        raise ValueError("Changed native target")
    rows = replay(actor, plan, wave, output, bank[4], refs)
    archived = old["origins"]["start_43"]["branches"]["first_bass"]
    initial = rows[0]["trials"][0]
    def same_target(baseline):
        return all(baseline[k] == v for k, v in initial.items() if k != "after_tail_sha256")

    if (any(not same_target(row["trials"][0]) for row in rows)
            or initial["outside"] > archived["outside"] or initial["peak"] > archived["peak"]
            or (index == 0 and (initial["peak"] != archived["peak"] or initial["outside"] <= 0))
            or (index == 1 and initial["outside"] != 0)):
        raise ArithmeticError("The original discrepancy did not repeat")
    return dict(plan_sha256=digest, panel=old["panel"], kind=old["kind"], index=index, frames=old["frames"],
                input_sha256=old["input_sha256"], cuda=old["cuda"], prefix_sha256=digest_wave(wave.numpy()),
                output_sha256=digest_wave(output.numpy()), target_sha256=digest_wave(bank[4]),
                device="cuda:0", optimizer_updates=0, analytic_fits=0, complete_replay=True, rows=rows)


def summarize(cases):
    if (len(cases) != 2 or [r["panel"] for r in cases] != ["commercial", "studio"]
            or any([s["lead"] for s in r["rows"]] != list(cross.LEADS) for r in cases)
            or any([x["mask"] for x in s["trials"]] != list(cross.MASKS) for r in cases for s in r["rows"])):
        raise ValueError("Incomplete crossover")
    main, control = (r["rows"][0]["trials"][15] for r in cases)
    return dict(complete_inputs=2, cases=12, trials=384, primary_original=main["original"],
                primary_outside=main["outside"], primary_introduced=main["introduced"],
                studio_outside=control["outside"],
                recurrent_sufficient=cross.sufficient(main["original"], main["outside"],
                                                      main["introduced"], control["outside"]))


def run(path, digest, out):
    plan = read(path)
    cases = validate(plan, path, digest)
    if plan.get("identity_check_only"):
        raise ValueError("A preflight plan cannot run the experiment")
    configure_gpu(plan)
    actor = Capture(playback.source.FULL.direction.Renderer(plan))
    rows, files = [], {}
    for i, case in enumerate(cases):
        f = out / f"case-{i}.json"
        with record_lock(f.with_suffix(".lock")):
            if f.exists():
                raise FileExistsError("Refusing to replace an existing measurement")
            row = score(plan, digest, i, actor, case)
            save(f, row)
            files[f.name] = sha(f)
            rows.append(row)
    allowed(plan)
    save(out / "result.json", dict(plan_sha256=digest, files=files, statistics=summarize(rows),
         counters=actor.counters(), optimizer_updates=0, analytic_fits=0, deployment_qualified=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "output"):
        parser.add_argument("--"+key, required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    run(args.plan, args.sha256, args.output)


if __name__ == "__main__":
    main()
