# Balanced release guide

The release uses the `balance` arm of the stereo separation experiment.
[Training code](../stemgenrt/stem_balance_training.py),
[objectives](../stemgenrt/stem_balance.py),
[evaluation](../stemgenrt/stem_balance_evaluation.py) and
[export](../stemgenrt/stem_balance_export.py) travel together. The full
[training recipe](training.md#balancing-music-and-physical-controls)
describes the matching assignment control, parent model identities,
intervention examples, multi-source loss, cache checks and exact recovery.

## Run identity

| Item | Identifier |
| --- | --- |
| Training code | `a96ea6fd36e22766efd1c6dce8a77dcf8b50e1b3` |
| Training plan SHA-256 | `5d1928cd6d69588a16317cc74f64b69f7c5109df3da6c1ac239b9211abb2c111` |
| Endpoint SHA-256 | `1010d314528ca5d3ab0f7d5ee0859c81ccb1ba3475acfe2ed31f20e631235040` |
| Assembled model state SHA-256 | `2999fbf921385cd1fc90b84781850055f4f23af5a6037a34a5b0b455f67be3b6` |
| Native manifest SHA-256 | `755ea53b6071a20a5acdb2164cd4e2b2b7bef2942c3fa792882ac869f49bcd8b` |

The endpoint followed 2,240 CUDA optimizer updates. Four exact update
replays verified recovery. The plan references private data, earlier
training runs, immutable source files and recovery artifacts. Public
source includes the implementations, without these recordings or local
machine paths. Reproducing the fitted weights requires that material.

## Rebuild from the original endpoint

Use a fresh destination. Set `PLAN`, `DIGEST` and `ENDPOINT_DIGEST` to the
matching local plan path and verified digests above. Install PyTorch 2.8
and the training, streaming, ONNX and test extras. This procedure only
exports a completed model.

```bash
python -m stemgenrt.stem_balance_export \
  --plan "$PLAN" --sha256 "$DIGEST" --endpoint-sha256 "$ENDPOINT_DIGEST" \
  --arm balance --destination balanced.onnx
python -m stemgenrt.stem_balance_export \
  --plan "$PLAN" --sha256 "$DIGEST" --endpoint-sha256 "$ENDPOINT_DIGEST" \
  --arm balance --destination native --native
python scripts/package_balanced_native.py native balanced-native.zip
python scripts/build_balanced_fixture.py \
  --plan "$PLAN" --sha256 "$DIGEST" --endpoint-sha256 "$ENDPOINT_DIGEST" \
  --destination regenerated
```

The fixture generator uses the original synthetic test inputs and
independent CPU PyTorch estimates. Compare the binary with
`tests/fixtures/balanced-pytorch.bin`. The release metadata records the
[ONNX download](../stemgenrt/streaming_models.json) and
[native archive](../stemgenrt/balanced_native.json). Verify permissions in
the [weights notice](../WEIGHTS-LICENSE.md) before distributing either.

## Integrate the native host

Authenticate the manifest and both payloads before construction with
`stemgenrt.fused_specialists.verify_bundle`. Open `network.dat` and
`head.dat` as binary streams. Construct a C++20
[`stemgenrt::fused::Chain`](../stemgenrt/fused_chain.h) off the audio thread.
Use 32 for FP32 weights. The 16 setting requires an AVX2, FMA and F16C host,
packs selected matrices and keeps FP32 arithmetic and state. The two paths
can produce slightly different waveforms.

Pass separate arrays of 256 input and 1,024 output floats to `process`.
Audio is planar, with 128 left samples followed by 128 right samples for
each source. The source order is Drums, Bass, Vocals, Other. Supply the
exact same unmodified hop to all three workers. `join` applies the output
correction and commits one state transition. Invoke it once per hop.

A low-latency host may construct a `Chain::Job` for each helper at setup.
Stage a private input and state copy while the job is exclusively owned
by the callback. Hand ownership to the worker to call `compute`. Only
reacquire a completed job. Call `resolve(job, input, ready)` on the audio
thread with a nonblocking, non-throwing ownership test. It starts the same
calculation locally if necessary. At fixed points in the calculation it
can accept a complete result, replacing all local samples and state together.
If the helper is still busy or the input or generation differs, the local
calculation finishes without waiting. The simpler `accept` interface is also
available to check once before calling `branch`. A reset or committed hop
invalidates every earlier job. Stop and join the worker threads before
destroying the parent chain. The [C++ probe](../tests/fused_chain_probe.cpp)
compares the serial, parallel and late-helper paths sample for sample,
including all 30,688 recurrent values.

Run the retained interface and inference tests with verified copies of
the Balanced and v0.7.0 models. See [contributing](../CONTRIBUTING.md)
for the full test and build procedure. The [model card](../MODEL_CARD.md)
keeps model quality, native approximation and playback timing separate.
