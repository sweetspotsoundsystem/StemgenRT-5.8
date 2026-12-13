"""Trace three complete playback starts and intervene on individual estimates.

The original and averaged endpoints must repeat both of the saved complete
renderings exactly. Intermediate outputs are compared on aligned samples.
Every intervention is scored against the same recorded CUDA ensemble.
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

import torch

from . import shifted_playback_sources as samples
from . import paired_playback_diagnostic as diagnostic
from .peer_readout_training import allowed, read, save, sha, record_lock
from .rhythm_frozen import configure_gpu

source = samples.source
swaps = samples.swaps
native = samples.native
delta = swaps.diff


class Observed(source.streams.Concurrent):
    """Keep the native four-stream schedule, with the reverse stream as a control."""
    def capture(self, wave):
        self._bank = []
        self._seen = 0
        try:
            single, released, _ = self.members(wave)
            if self._seen != 4 or len(self._bank) != 3:
                raise ArithmeticError("Incomplete four-stream replay")
            estimates = dict(zip(samples.PAYLOAD,self._bank,strict=True))
            if (native.digest(single) != native.digest(self._bank[0][:4])
                    or native.digest(released) != native.digest(swaps.reconstruct(wave,[y[:4] for y in self._bank]))):
                raise ArithmeticError("Playback estimates were collected out of order")
            return estimates, released
        finally:
            self._bank = None

    def finish(self, dry, drums, voice, first, second, extra):
        separated = super().finish(dry, drums, voice, first, second, extra)
        if self._seen < len(swaps.ORIGINS):
            signals = (first,second,voice,extra)
            observations = {k:v[0].numpy() for k,v in zip(source.INTERNAL,signals,strict=True)}
            self._bank.append(samples.pack(separated, observations, swaps.ORIGINS[self._seen]))
        self._seen += 1
        return separated


def combine_scores(outcome):
    results = []
    for index in swaps.REPLACEMENTS:
        parts = [outcome["replacements"][stem]["swaps"][index] for stem in delta.STEMS]
        summary = {key:sum(q[key] for q in parts) for key in ("outside","retained","corrected","introduced")}
        results.append(dict(mask=index, cuda_starts=parts[0]["cuda_starts"], peak=max(q["peak"] for q in parts),**summary))
    return results


def matched(host, gpu, reference):
    summary = delta.stems(host, gpu)
    if {k:summary[k] for k in ("samples","peak","outside")} != reference:
        raise ArithmeticError("Changed original playback discrepancy")
    return summary


def calculate(dry, host, gpu, released, row, signed):
    """Check the recorded endpoints before examining any intermediate output."""
    samples.verify_native(dry,host,row)
    for key, estimate in (("original",gpu[samples.PAYLOAD[0]][:4]), ("released",released)):
        if diagnostic.channel_hashes(estimate) != signed["hashes"][key]:
            raise ArithmeticError("Changed CUDA output")
    original = [v[:4] for v in host.values()]
    control = [v[:4] for v in gpu.values()]
    if native.digest(swaps.reconstruct(dry, control)) != native.digest(released):
        raise ArithmeticError("Unmatched CUDA ensemble")
    host_manifest = samples.manifest(row["frames"],host)
    cuda_manifest = samples.manifest(row["frames"],gpu)
    origins = {}
    for j, name in enumerate(samples.PAYLOAD):
        native_stems = original[j]
        cuda_stems = control[j]
        if j == 0:
            output = matched(native_stems, cuda_stems, row["comparison"]["original"])
        else:
            output = delta.stems(native_stems, cuda_stems)
        branches = {label:delta.stereo(a,b)
                    for label,a,b in zip(source.INTERNAL, host[name][4:],gpu[name][4:], strict=True)}
        origins[name] = dict(skip=swaps.ORIGINS[j], stems=output, branches=branches)
    outcome = swaps.paired(dry, original, control)
    if {k:outcome["comparison"][k] for k in ("samples","peak","outside")} != row["comparison"]["released"]:
        raise ArithmeticError("Changed released playback discrepancy")
    return dict(host=host_manifest, cuda=cuda_manifest, origins=origins, paired=outcome, totals=combine_scores(outcome))


@torch.inference_mode()
def score(plan, digest, index, actor, host, expected):
    allowed(plan)
    row, signed = expected[index]
    label, kind = samples.CASES[index]
    dry = source.get_audio(plan,label,kind,actor.source.tracks)
    if native.digest(dry) != row["input_sha256"]:
        raise ValueError("Changed physical input")
    samples.verify_native(dry,host,row)
    gpu, released = actor.capture(dry)
    allowed(plan)
    measures = calculate(dry,host,gpu,released,row,signed)
    return dict(plan_sha256=digest, panel=label, kind=kind, index=index, frames=row["frames"],
                input_sha256=row["input_sha256"], device="cuda:0", exact_residual=True,
                optimizer_updates=0, analytic_fits=0, **measures)


def summarize(rows):
    if len(rows) != len(samples.CASES):
        raise ValueError("Incomplete paired cases")
    for i,(label,kind) in enumerate(samples.CASES):
        row=rows[i]
        if (row["index"] != i or row["panel"] != label or row["kind"] != kind or not row["exact_residual"]
                or row["device"] != "cuda:0" or row["analytic_fits"] or row["optimizer_updates"]
                or len(row["totals"]) != 8 or row["totals"][7]["outside"] or row["totals"][7]["peak"]):
            raise ValueError("Unmatched paired playback or failed all-CUDA control")
    return dict(complete_inputs=len(rows), samples=sum(r["frames"]*8 for r in rows),
                originals=[r["origins"]["start_0"]["stems"]["outside"] for r in rows],
                swaps=[[s["outside"] for s in r["totals"]] for r in rows])


def run(path, digest, receipt, receipt_sha, out):
    plan = read(path)
    expected = samples.validate(plan,digest,path)
    ready = read(receipt)
    if (sha(receipt) != receipt_sha or ready["plan_sha256"] != digest
            or len(ready["payloads"]) != len(expected) or ready["bytes"] != plan["transport_bytes"]):
        raise ValueError("Invalid native receipt")
    configure_gpu(plan)
    actor = Observed(source.FULL.direction.Renderer(plan))
    rows, files = [], {}
    for i, descriptor in enumerate(ready["payloads"]):
        allowed(plan)
        if descriptor["frames"] != expected[i][0]["frames"]:
            raise ValueError("Wrong recording length")
        f = out/f"case-{i}.json"
        with record_lock(f.with_suffix(".lock")):
            if f.exists():
                raise FileExistsError("Refusing to replace a playback measurement")
            host = samples.receive(sys.stdin.buffer,descriptor)
            row = score(plan,digest,i,actor,host,expected)
            del host
            save(f,row)
            files[f.name] = sha(f)
            rows.append(row)
        print(datetime.now(timezone.utc).isoformat(), row["panel"], [entry["outside"] for entry in row["totals"]], flush=True)
    if sys.stdin.buffer.read(1):
        raise ValueError("Trailing native waveform data")
    allowed(plan)
    stats = summarize(rows)
    save(out/"result.json",dict(plan_sha256=digest,native_receipt_sha256=receipt_sha,files=files,
                                statistics=stats,counters=actor.counters(),optimizer_updates=0,
                                analytic_fits=0,deployment_qualified=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("plan","receipt","output"):
        parser.add_argument("--"+key, required=True, type=Path)
    for key in ("sha256","receipt-sha256"):
        parser.add_argument("--"+key, required=True)
    args = parser.parse_args()
    run(args.plan, args.sha256, args.receipt, args.receipt_sha256, args.output)


if __name__ == "__main__":
    main()
