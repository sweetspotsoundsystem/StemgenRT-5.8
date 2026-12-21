# Comparing two training catalogues

Use this procedure to separate a reference timing repair from a change in the music used for training. It leaves the released model and plugin unchanged. The [catalogue design](artist-breadth.md) describes the wider roster. [Reference timing](paired-reference-timing.md) explains the evidence required to shift an individual training target.

## Register the same treatment in both stages

Keep both original runs and their signed-off SHA-256 values locally. Use separate output directories for each comparison, each with an `attention` and a `balance` subdirectory. Create an empty `records` directory for each stage. Inputs are private, including the paths in the plans. Never add plans, receipts or audio to the package.

The Python helper `stemgenrt.paired_registration.stage` reconstructs the schedule and the retained example hashes. The caller supplies the local protocol, source bindings and stop files. Each entry in `references` and the separate `prior_attention` argument has an absolute `path` and a verified `sha256`.

| Input | Meaning |
| --- | --- |
| `prior_attention` | Original attention plan used to authenticate the first four feature receipts |
| `original` | Original joint plan with the same specialist parents, batch order, schedule and runtime |
| `earlier` | Preceding schedule identified by the original joint plan |
| `enrollment` | The additional recordings under `additional` and the per-recording source, size, fingerprint and cut hashes under `proofs` |
| `repair` | Evidence for one verified change in reference timing, including all retained offsets |

The control has an empty `additional` list. The wider experiment supplies 96 new recordings. Keep the same repair file in both. Both controls use the same three frozen specialist checkpoints. The original attention and joint **feature receipts** verify unchanged examples. Only the newly finished attention run supplies the joint warm start.

```python
import json
from stemgenrt import aligned_balance, paired_registration
from stemgenrt.peer_readout_training import sha

# The caller supplies these local paths, hashes and protocol fields.
plan = paired_registration.stage(
    plan_path, references=references, prior_attention=prior_attention,
    source_bindings=source_bindings, protocol=protocol, stop_files=stop_files,
)
with plan_path.open("x") as out:
    json.dump(plan, out, indent=2, allow_nan=False)
    out.write("\n")
pin = sha(plan_path)
aligned_balance.validate(json.loads(plan_path.read_bytes()), plan_path, pin)
```

Keep the insertion order of the specialist roles. Review the resulting plan and hash before starting a fit. Run each stage on its registered CUDA device with its approved runtime. Preserve the last complete checkpoint on interruption. Wait for authorization before resuming. The joint plan can only be registered after its own attention stage passes endpoint and replay validation.

```sh
python -m stemgenrt.aligned_balance check --plan "$PLAN" --sha256 "$PLAN_SHA256"
python -m stemgenrt.aligned_balance fit --plan "$PLAN" --sha256 "$PLAN_SHA256"
```

After both stages, export only the fixed final joint moving average. Use the SHA-256 of `balance/records/endpoint.json` and a fresh destination.

```sh
python -m stemgenrt.aligned_balance export --plan "$PLAN" --sha256 "$PLAN_SHA256" \
  --endpoint-sha256 "$ENDPOINT_SHA256" --output "$DESTINATION"
```

## Compare outputs

Use one stereo stream, 128-sample hops and 127 samples of embedded alignment at 44.1 kHz. Validate the 255-sample combined delay and the output length. Use the same input and reference hashes in each pair. Compare the corrected control with the original model, then the wider roster with the corrected control. Report the direct comparison of the wider roster with the original as well.

`stemgenrt.paired_evaluation` returns only aggregate measurements. A positive change favors the candidate. Order the energy columns as Drums, Bass, Vocals, Other.

* `songs(control, candidate)` takes the 50 raw records from each run of [the full-song benchmark](../scripts/benchmark_full_songs.py) using authenticated ONNX graphs. It pairs by song, checks inputs and uses 10,000 paired song resamples. Median museval SDR takes the median across one-second frames and then songs for each source before averaging the four sources. Mean waveform SDR averages the four whole-song scores and weights songs equally. Pooled waveform SDR sums signal and error energy before converting to dB.
* `continuous(reference, control, candidate, phases, four_active)` takes 720 rows of reference energy and squared error per second. Reset only at the start of the set. Label 632 seconds as ordinary music, 40 as fades, 12 as the first two seconds after cuts and 36 as the following six seconds. Supply the four-source activity mask computed from the references. The analysis reports sensitivity to omitting each minute in turn. Consecutive minutes share playback state.
* `artists(control, candidate, groups)` takes a 48 by 4 error array for each system. Use one 20-second excerpt per reserved artist, reset once per excerpt, skip four seconds for warm-up and sum squared errors over both channels of the final 16 seconds. Supply 24 `low` and 24 `mid` vocal activity labels in matching order. The estimator resamples artists within each group 50,000 times. The mean gives every artist equal weight. Pooled error gives louder sections more influence.

A comparison with estimated references measures agreement with the separator that supplied those references. Use independent studio stems as a separate check. The paired intervals describe variability across evaluation items for one pair of trained models. They exclude variation between training seeds. An offline replay cannot qualify real-time host deadlines.
