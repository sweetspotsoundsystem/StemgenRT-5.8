# Contributing

StemgenRT 0.9.0 uses Balanced by default. It preserves one stereo input,
128-sample hops, 44.1 kHz and residual Other. The model has fifteen
persistent states. Keep all matching model, training, loss, data, recovery,
evaluation and export support together. Retain the earlier thirteen-state
and eight-state APIs. See the [Balanced release guide](docs/balanced.md).

## Development setup

Use Python 3.12 or later. Install PyTorch 2.8.0 for your CPU or CUDA environment,
then install the development dependencies:

```bash
python -m pip install -e '.[streaming,training,onnx,studio-eval,test]' build
python scripts/download_streaming_model.py
python scripts/download_streaming_model.py --release v0.7.0
```

Data augmentation tests require FFmpeg with the `rubberband` filter. Check it
with `ffmpeg -hide_banner -h filter=rubberband`.

## Checks

On Linux x86-64 hosts with AVX2 support, reproduce the CI math settings
by exporting these variables before starting the CPU test process.

```bash
export OPENBLAS_CORETYPE=Haswell ATEN_CPU_CAPABILITY=avx2
export ONEDNN_MAX_CPU_ISA=AVX2 MKL_ENABLE_INSTRUCTIONS=AVX2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

Different vector kernels can change the last bits of bootstrap percentiles
and small waveform residuals. These settings keep the same numerical checks
across hosted runners. They apply only to the Linux CPU test job.

Run the CPU suite and build both distributions:

```bash
python scripts/run_cpu_tests.py -q --basetemp=/path/to/allocated/test-directory
python -m build
```

Tests cover streaming state and audio alignment, training objectives and
gradients, deterministic data augmentation, complete Adam/EMA/RNG recovery,
ONNX export, and waveform agreement with independent PyTorch fixtures. Update
the relevant tests when changing these behaviors. A passing CPU suite does not
measure separation quality or real-time plugin performance.

The exact v0.6.2 waveform parity test runs only when an existing local copy is
present at `models/hop128-v0.6.2.onnx`; otherwise it reports a skip. Legacy weights
have been withdrawn from the downloader and are not fetched by CI. The legacy
model, training, recovery and export tests still run using initialized parameters.

Keep checkpoints, datasets, generated model files and local experiment records
out of source distributions. For a released model update, update the immutable
download URL, checksum and matching waveform fixtures together.

Describe the user-visible change and validation in the pull request. Use a
squash merge for a focused release change. Python package versions are separate
from the model's 5.8 ms latency suffix; version 0.9.0 matches plugin v0.9.0.


## Comparing a research update

Use a separate publication checkout while a monitored research run is active.
Preserve its bound source files and frozen inputs. Keep matching model,
training, loss, data, recovery, evaluation and export changes in the same review.

Record the current research and production-helper inventory with the actual
active plan. The comparison hashes working files, including uncommitted source;
it does not copy private experiments into the package:

```bash
python scripts/sync_research.py --write \
  --source-root /path/to/live-research \
  --production-root /path/to/production-helpers \
  --active-plan /path/to/live-research/active-plan.json \
  --manifest /allocated/local-review/source-comparison.json
```

Inspect that local manifest, run the current research CPU integration suite and
the retained public training/export/inference checks, then repeat the command
without `--write` immediately before pushing. Include any selected unbound
helper with `--extra-source`; never rewrite the active plan to add later code.
Keep this machine-specific inventory outside the public checkout.

When test files share the monitored artifact allocation, use
`scripts/run_cpu_tests.py` with a real temporary directory inside that allocation.
It suppresses pytest's optional current-directory symlinks before fixture
creation, so a concurrent storage audit cannot observe them. Remove the completed
test directory after the process exits. Source hashes and CPU checks do not
replace saved-model quality evaluation or M4/M4 Pro runtime qualification.
