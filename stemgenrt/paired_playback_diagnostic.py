"""Localize tolerance failures with matched complete renders and factorial replays.

This is an engineering diagnostic on deliberately selected recordings.
The crossovers keep the observed inputs fixed when changing arithmetic,
or keep the arithmetic fixed when changing inputs. No fit takes place.
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
import torch

from . import parallel_residual_vocals as vocals
from . import playback_trace_sources as source
from . import playback_differences as delta
from .peer_readout_training import allowed, read, save, sha, record_lock
from .rhythm_frozen import configure_gpu

full = source.FULL
native = source.native
CASCADE = source.streams.cascade


class ObservedOrigins(source.streams.Concurrent):
    """Copy only the unpadded first view after the CUDA branches finish."""
    def observed(self, dry):
        self._capture = None
        outputs = self.members(dry)
        if self._capture is None:
            raise ArithmeticError("Missing unshifted intermediate estimates")
        values, self._capture = self._capture, None
        return outputs, values

    def finish(self, dry, drums, voice, first, second, extra):
        result = super().finish(dry, drums, voice, first, second, extra)
        if self._capture is None:
            signals = (first, second, voice, extra)
            self._capture = {k:v[0].numpy() for k,v in zip(source.INTERNAL,signals,strict=True)}
        return result


@torch.inference_mode()
def voice(dry, signals, device):
    """Replay the published nearest feasible Vocal estimate and constant post-gain."""
    if any(signals[k].shape != dry.shape for k in ("first_vocals","residual_vocals")):
        raise ValueError("Unaligned Vocal estimate")
    knots = torch.full((3,), .75, device=device, dtype=torch.float64)
    history = torch.zeros((1,2,vocals.shrink.WINDOW-1), dtype=torch.float64, device=device)
    out = np.empty_like(dry)
    for start in range(0,dry.shape[-1],CASCADE.BLOCK):
        part = slice(start,start+CASCADE.BLOCK)
        mix, base, extra = [torch.from_numpy(x[:,part])[None].to(device)
                            for x in (dry,signals["first_vocals"],signals["residual_vocals"])]
        fraction, history = vocals.shrink.activity(mix,base,history)
        value = vocals.correction(mix,base,extra,fraction,knots,refine_roundoff=True)
        out[:,part] = value[0].cpu().numpy()
    return out


@torch.inference_mode()
def protect(dry, signals, device):
    """Apply only the final four-stem protection rule on the chosen device."""
    tensors = [torch.from_numpy(x).to(device) for x in (dry,signals["released"],signals["raw"])]
    y, proof = full.inward.protect(*tensors)
    result = y.cpu().numpy()
    native.verify_bounds(dry, signals["released"], result, proof)
    full.rate_shift_ensemble.checked_render(dry, lambda _:result)
    return result


def channel_hashes(y):
    return [[native.digest(x) for x in stem] for stem in y]


def gpu_values(actor, dry, weights, expected):
    (single,released,reverse), signals = actor.observed(dry)
    parts = {key:np.empty_like(single) for key in ("raw","inward")}
    for start,end,ys,_ in full.slices(dry,single,released,reverse,weights):
        for key, out in parts.items():
            out[...,start:end] = ys[key].cpu().numpy()
    values = dict(original=single,released=released,**parts)
    for name, y in values.items():
        if channel_hashes(y) != expected["hashes"][name]:
            raise ArithmeticError(f"Changed CUDA replay of {name}")
    return signals | values


def observed_comparisons(host, gpu, reference):
    results = {}
    for k in delta.ARMS:
        details = delta.stems(host[k], gpu[k])
        if {key:details[key] for key in ("samples","peak","outside")} != reference["comparison"][k]:
            raise ArithmeticError(f"Changed native or CUDA difference for {k}")
        results[k] = details
    return results


def same_inputs(dry, host, gpu):
    """For each matched pair, vary one of the two factors at a time."""
    # Recompute on identical-size chunks. Retain any discrepancy with the real
    # per-hop native caller as a separate result rather than suppressing it.
    hh = voice(dry,host,"cpu")
    hg = voice(dry,host,"cuda")
    gh = voice(dry,gpu,"cpu")
    gg = voice(dry,gpu,"cuda")
    actual = dict(native=delta.stereo(hh,host["original"][2]),
                  cuda=delta.stereo(gg,gpu["original"][2]))
    corrections = delta.crossover(hh,hg,gh,gg)
    del hh, hg, gh, gg
    hg = protect(dry,host,"cuda")
    gh = protect(dry,gpu,"cpu")
    guards = delta.crossover(host["inward"],hg,gh,gpu["inward"])
    return dict(vocal_chunk_comparison=actual, vocals=corrections, protection=guards)


def selection(host, gpu):
    """Take up to four first-pass and four protected regions, then fill any spare slots."""
    first = delta.select_regions(host["original"],gpu["original"],8)
    final = delta.select_regions(host["inward"],gpu["inward"],8)
    unique = list(dict.fromkeys(at for at,_ in first[:4]+final[:4]+first[4:]+final[4:]))
    return dict(original=first, inward=final, selected=unique[:8])


def capture(path, dry, host, gpu, pick):
    """Retain a bounded local set of affected intervals for targeted follow-up."""
    if not pick["selected"]:
        return None
    waves = {"input": dry}
    for prefix, bank in (("native",host),("cuda",gpu)):
        waves.update({prefix+"_"+k:bank[k] for k in (*delta.ARMS,*source.INTERNAL)})
    payload = delta.window_set(waves,pick["selected"])
    if path.exists():
        raise FileExistsError("An earlier diagnostic fixture exists")
    save(path, payload, binary=True)
    indices = list(pick["selected"])
    with np.load(path,allow_pickle=False) as archive:
        if (set(archive.files) != set(payload)
                or not all(np.array_equal(archive[k],v) for k,v in payload.items())):
            raise ArithmeticError("Local interval archive changed")
    return dict(sha256=sha(path),bytes=path.stat().st_size,starts=indices,
                valid=[min(delta.REGION,dry.shape[-1]-b) for b in indices])


def check_limits(host, gpu, results, cross):
    """Verify that the observed differences match the registered comparison."""
    if any(tuple(bank[k].shape[:2]) != (4,2) for bank in (host,gpu) for k in delta.ARMS):
        raise ValueError("Unexpected physical channel geometry")
    actual = cross["protection"]["actual"]
    if any(actual[k] != results["inward"][k] for k in ("samples","peak","outside")):
        raise ArithmeticError("The protection comparison changed")
    if any(v["outside"] for v in cross["vocal_chunk_comparison"].values()):
        # These controls remain informative, but a batched operation would no
        # longer be a proxy for the measured on-device operation.
        return False
    return True


@torch.inference_mode()
def score(plan, digest, index, actor, weights, host, expected, output):
    allowed(plan)
    native_reference, recorded = expected[index]
    label, kind = source.CASES[index]
    dry = source.get_audio(plan,label,kind,actor.source.tracks)
    if native.digest(dry) != native_reference["input_sha256"]:
        raise ValueError("Changed recording samples")
    for arm in ("original","released","raw"):
        full.rate_shift_ensemble.checked_render(dry,lambda _,k=arm:host[k])
    host["inward"] = protect(dry,host,"cpu")
    source.verify_native({k:host[k] for k in delta.ARMS},native_reference)
    gpu = gpu_values(actor,dry,weights,recorded)
    allowed(plan)
    differences = observed_comparisons(host,gpu,native_reference)
    internal = {k:delta.stereo(host[k],gpu[k]) for k in source.INTERNAL}
    cross = same_inputs(dry,host,gpu)
    equivalent = check_limits(host,gpu,differences,cross)
    pick = selection(host,gpu)
    fixture = capture(output/f"case-{index}.npz",dry,host,gpu,pick)
    allowed(plan)
    return dict(index=index,plan_sha256=digest,panel=label,kind=kind,frames=dry.shape[-1],
                dry_sha256=native.digest(dry),source=plan["observations"][index],
                replayed_stereo_hashes=16,replayed_channel_hashes=32,exact_residual=True,
                measurements=differences,internal=internal,crossover=cross,comparable_vocal_chunks=equivalent,
                regions=pick,fixture=fixture,device="cuda:0",optimizer_updates=0)


def summarize(rows):
    if len(rows) != len(source.CASES):
        raise ValueError("Missing localization case")
    for i, (label,kind) in enumerate(source.CASES):
        row = rows[i]
        if (row["index"] != i or row["panel"] != label or row["kind"] != kind or not row["exact_residual"]
                or row["optimizer_updates"] or row["device"] != "cuda:0"):
            raise ValueError("Wrong input order or model update")
    stats = {}
    for key in delta.ARMS:
        values = [r["measurements"][key] for r in rows]
        stats[key] = dict(samples=sum(x["samples"] for x in values),outside=sum(x["outside"] for x in values),
                          peak=max(t["peak"] for t in values))
    traces = {k:sum(x["internal"][k]["outside"] for x in rows) for k in source.INTERNAL}
    return dict(complete_inputs=len(rows),outside_by_intermediate=traces,systems=stats,
                fixture_regions=sum(len(r["regions"]["selected"]) for r in rows),
                all_vocal_chunks_comparable=all(r["comparable_vocal_chunks"] for r in rows))


def run(path, digest, receipt, receipt_sha, out):
    p = read(path)
    expected = source.validate(p,digest,path)
    ready = read(receipt)
    if (sha(receipt) != receipt_sha or ready["plan_sha256"] != digest
            or len(ready["payloads"]) != len(expected) or ready["bytes"] != p["transport_bytes"]):
        raise ValueError("Invalid native transport receipt")
    configure_gpu(p)
    actor = ObservedOrigins(full.direction.Renderer(p))
    weights = full.load_weights(p)
    rows, files = [], {}
    for i, descriptor in enumerate(ready["payloads"]):
        allowed(p)
        if descriptor["frames"] != expected[i][0]["frames"]:
            raise ValueError("Wrong paired recording length")
        f = out/f"case-{i}.json"
        with record_lock(f.with_suffix(".lock")):
            if f.exists():
                raise FileExistsError("Refusing to replace a diagnostic result")
            host = source.receive(sys.stdin.buffer,descriptor)
            row = score(p,digest,i,actor,weights,host,expected,out)
            del host
            save(f,row)
            files[f.name] = sha(f)
            rows.append(row)
        print(datetime.now(timezone.utc).isoformat(),row["panel"],row["kind"],
              row["crossover"]["protection"],flush=True)
    if sys.stdin.buffer.read(1):
        raise ValueError("Trailing native waveform bytes")
    allowed(p)
    result = summarize(rows)
    save(out/"result.json",dict(plan_sha256=digest,native_receipt_sha256=receipt_sha,
                                files=files,statistics=result,counters=actor.counters(),optimizer_updates=0,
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
