# Training, recovery and evaluation

The released model contains independently trained Vocals, Bass and Drums.
Install PyTorch 2.8.0 for your CPU/CUDA environment, then
`python -m pip install -e '.[training,onnx,test]'`. Audio augmentation requires
FFmpeg with the `rubberband` filter (`ffmpeg -hide_banner -h filter=rubberband`).

## Audio manifests

Prepare native stereo WAVs without resampling or normalization. Each song
folder contains `mixture.wav`, `drums.wav`, `bass.wav`, `vocals.wav` and
`other.wav`. A root may contain nested song folders. MoisesDB material must
first be prepared in this four-source layout; this tool does not map its
original instrument taxonomy.

Build a held-out inventory first, then exclude it from training:

```bash
python scripts/build_streaming_manifest.py \
  --root heldout=data/valid --split valid --output data/valid.json
python scripts/build_streaming_manifest.py \
  --root musdb18hq_train=data/musdb18hq/train \
  --root moisesdb_train=data/moisesdb/train \
  --weight musdb18hq_train=0.5 --weight moisesdb_train=0.5 \
  --split train --exclude-manifest data/valid.json --output data/train.json
```

The builder records file hashes, frame counts, source order and vocal activity
anchors, with roots relative to the manifest. It rejects duplicate mixture
bytes and excludes exact paths/bytes in held-out manifests. Keep different
encodings or related versions of a recording in the same split yourself.
`--exclude-name` can exclude song folder names explicitly. Training verifies
the audio inventory before starting; a provided validation inventory is also
checked for overlap. It is a split guard, not an automatic evaluation schedule.


## Source-specific recipes

Use `configs/vocals-independent.json`, `configs/bass-specialist.json` and
`configs/drums-specialist.json`. Each specifies its model geometry and target.
The release uses each final 40,000-update parameter EMA.

| Setting | Value |
| --- | --- |
| Input context | 88,064 warmup + 176,512 scored samples |
| Batch | 16 addressed ordinary crops |
| Ordinary / auxiliary microbatch | 4 / 2 |
| Root weights | 0.5 MUSDB18-HQ / 0.5 prepared MoisesDB |
| Sampling | Uniform tracks; vocal-active probability 0.85 |
| Pitch/tempo selection | 20%; expanded 300,672-sample context |
| Pitch / tempo | ±2 semitones; normal 5%, clamped to ±12% |
| Learning rate | 500-update warmup to 3e-4; cosine to 3e-5 at update 40,000 |
| Optimizer / gradient clipping | Adam / 5.0 |
| Parameter EMA | Decay 0.995 |
| Precision / teacher | FP32 / disabled |
| First absolute crop address | 8,000,000 |
| Checkpoint interval | 250 updates |

The sampler's vocal activity bias is retained for all three released recipes.
Reproducing input bytes requires the same ordered, checksum-bound manifests,
root order, seeds, augmentation dependencies and crop addresses. The configs
alone do not provide the licensed corpus. Warmup advances recurrent state with
a detached gradient graph; scored audio retains continuous state and its
physical output alignment.

### Objectives

Waveform, complex-STFT, active-window SDR, raw-output anchors and absence terms
select the model's single target. Source-specific reduction does not divide
that output's loss by four. The default extra ordinary primary-SDR weight 0.2
adds to the base 0.2. Absence coefficient is 0.1; relative raw-head anchor is 0.01.
Auxiliary view 0 removes the target and view 1 keeps only that target, including
the full warmup context. Their weights are `[1,0.25]` with outer coefficient 0.1.
The grouped implementation retains complete-group example/window denominators
and replays output derivatives before one Adam and EMA update.

### Start and resume

```sh
python train_streaming.py --config configs/vocals-independent.json \
  --manifest data/train.json --validation-manifest data/valid.json \
  --scratch --output runs/vocals
```

Run the bass and drums configurations separately. Constructors start untrained.
For a fresh stage from an authenticated native endpoint, replace `--scratch`
with `--checkpoint checkpoint.pt --sha256 CHECKPOINT_SHA256 --role ema`.
This initializes fresh Adam/EMA. To restore the complete original run:

```sh
python train_streaming.py --config configs/vocals-independent.json \
  --manifest data/train.json --validation-manifest data/valid.json \
  --resume runs/vocals/checkpoint.pt --sha256 RECOVERY_SHA256 \
  --output runs/vocals-resumed
```

Every run requires a new output directory. Checkpoints contain raw weights,
Adam, EMA, RNG streams, completed updates, absolute crop cursor, configuration
and input identity. Writes are atomic. SIGINT/SIGTERM completes the current
update and saves it. `--stop-after` retains the original learning-rate horizon.
Exact resume requires the original model/config/data identities, device family
and PyTorch build; preserve decoding, FFmpeg/Rubber Band and GPU environment too.

Following a crash, the checkpoint's completed update and cursor are authoritative.
If committed journal rows extend beyond that checkpoint, add
`--replay-journal runs/vocals/metrics.jsonl --replay-sha256 JOURNAL_SHA256`.
Every repeated update is checked against its losses, gradients, input and weight
hashes before it is committed. A mismatch stops continuation. Keep original
journals/checkpoints intact. A changed dataset or objective requires a fresh
stage, not `--resume`.

## Export

Use [the combined exporter](independent-stems.md#export-the-combined-graph) with
all three checkpoint hashes. Individual `band_export` and `specialist_export`
interfaces remain available. New graphs have their own hashes. Native models,
streaming inference and independent PyTorch fixtures validate numerical behavior;
quality and physical host timing need separate measurements.

## Evaluate

Evaluation uses a separate, explicit excerpt manifest. Paths are relative to
that JSON file. For example:

```json
{
  "schema_version": 1,
  "sample_rate": 44100,
  "source_order": ["drums", "bass", "vocals", "other"],
  "tracks": [{
    "name": "held-out-song",
    "mixture": "valid/song/mixture.wav",
    "sources": {
      "drums": "valid/song/drums.wav",
      "bass": "valid/song/bass.wav",
      "vocals": "valid/song/vocals.wav",
      "other": "valid/song/other.wav"
    },
    "excerpts": [{"start_seconds": 30, "duration_seconds": 15}]
  }]
}
```


```sh
python scripts/evaluate_streaming_model.py --manifest data/evaluation.json \
  --onnx models/independent.onnx --sha256 EXPECTED_ONNX_SHA256 \
  --output runs/onnx-scores.json
```

For native combined evaluation, load each checkpoint with `checkpoint.load_model`
and its digest/EMA role, construct `IndependentStems`, and pass it through
`NativeRenderer` to `evaluate_manifest`. Rendering begins at sample zero and
carries all state through prefixes and gaps. Only true EOF is zero-flushed.
Scores use physically aligned intervals. `source_views` provides continuous
target-absent and target-only leakage/preservation checks.

## Legacy support

`StemgenRT58`, `configs/current-training.json`, teacher supervision and
`scripts/export_streaming_model.py` retain the v0.6.2 eight-state training and
export path. Existing compact, joint and integer interfaces remain for checkpoint
compatibility and regression tests; they are not the 0.7.0 deployment model.


### Bass waveform continuation experiment

`configs/bass-control-finetune.json` and `configs/bass-waveform-finetune.json`
define a matched 8,000-update continuation from the released 40,000-update bass
EMA. Both use fresh Adam and EMA, FP32, the same ordered training examples,
augmentation and ordinary/auxiliary objectives, and a 3e-4 to 3e-5 learning-rate
schedule. The waveform arm adds 128 basis channels to the existing specialist.
The trainer copies the original tensors and initializes the new decoder to zero,
so the initial bass audio is unchanged. Exact resume restores the saved model,
Adam, EMA, data cursor and RNG; it does not repeat the conversion.

The optional bass branch has five streaming states and produces a fourteen-state
combined graph. The released model remains thirteen-state. The candidate system
has 8,018,252 parameters and 13,404,224 dense MACs per 128-sample hop, excluding
FFT and elementwise work. Its intended 256-sample latency is unchanged.
Architecture support and arithmetic counts do not establish improved separation
or M4/M4 Pro runtime performance.

The bounded comparison uses final EMA checkpoints, fixed released drums and
vocals, and physical residual Other. Qualification requires at least +0.1 dB in
bass full-band SDR, bass 20–250 Hz SDR and Other SDR, positive paired median
bass/Other gains, and retained SIR, absence and bass-only preservation limits.
Attribution to the added branch additionally requires +0.05 dB bass SDR over
matched continuation and the declared protection checks. These configurations
are experimental; they do not replace released weights.


### Drums longer-analysis comparison

`configs/drums-control-finetune.json` and
`configs/drums-long-analysis-finetune.json` define matched 8,000-update stages
starting from the same released 40,000-update drums EMA. Both use fresh Adam and
EMA, FP32, the same ordered data and augmentation, unchanged source-view
objectives, and a 3e-4 to 3e-5 cosine learning rate with 100-update warmup. The
candidate adds zero-initialized 4096-point trailing analysis projections. The
existing waveform branch, carrier and output timing are retained.

```sh
python train_streaming.py --config configs/drums-long-analysis-finetune.json \
  --manifest /path/to/train.json --validation-manifest /path/to/valid.json \
  --checkpoint /path/to/drums.pt --sha256 DRUMS_SHA256 --role ema \
  --output /path/to/new-drums-run
```

The bounded research comparison retains complete Adam/EMA/RNG checkpoints every
1,000 updates and scores fixed training and validation crops. Only final EMA
endpoints are eligible for selection. Bass and vocals stay fixed, and Other is
the physical mixture residual. Release gates require at least +0.1 dB each in
drums full-band SDR, drums 20–250 Hz SDR and Other SDR, positive paired drums/Other
track medians, and the existing SIR, absence and drums-only preservation limits.
Attribution to longer analysis additionally requires +0.05 dB drums SDR over
matched continuation with the same protection checks. No test set or automatic
budget extension is used. These recipes do not replace released weights.

When exporting a qualifying final endpoint with the released bass and vocals,
pass `--drums-updates 8000 --drums-parent-updates 40000` to
`scripts/export_independent_model.py`, keeping `--expected-updates 40000` for the
fixed stems. Export validates each stem's ancestry and interface independently.

## Bass continuation with residual Other supervision

`configs/bass-residual-other-finetune.json` starts an 8,000-update stage from
the released Bass EMA. Use the release Drums and Vocals EMA checkpoints as fixed
training inputs. The configuration authenticates their SHA-256 digests. Supply
their paths on both fresh and resumed invocations.

```sh
python train_streaming.py --config configs/bass-residual-other-finetune.json \
  --manifest data/train.json --validation-manifest data/valid.json \
  --checkpoint /path/to/bass.pt --sha256 a75137f77e4c9be4868fc6fe3320cf784410519ff6bf4baeb281342eb99524c7 \
  --drums-checkpoint /path/to/drums.pt --vocals-checkpoint /path/to/vocals.pt \
  --output runs/bass-residual-other
```

The ordinary loss includes the error of the physical residual against the
recorded, augmented Other reference. Each frozen peer processes the same
remixed crop as Bass, with its full warmup, carried state and aligned synthesis
flush. Compute Other as `mixture - ((drums + bass) + vocals)`. For each crop,
divide the mean squared stereo Other error by the scored mixture's mean square,
floored at `1e-6`. Average the 16 crop losses, multiply by
`7.2794127729967615`, and add to the ordinary Bass loss before grouped gradient
replay. Only Bass takes an optimizer step. The existing source-absent and
source-only views use their original objective.

The coefficient is 0.2 times the median ratio of the ordinary Bass parameter
gradient norm to the unweighted Other gradient norm at initialization. The
calibration used eight complete training groups with start addresses
`7993856 + 272*i` for `i=0..7`, the control augmentation, and zero optimizer
updates. The matched control is `configs/bass-control-finetune.json`.
Both use the continuation addresses 8,640,000 through 8,767,999.

Score the final EMA on the 14-track development panel with released Drums and
Vocals. Require at least +0.10 dB over the release for Bass, 20–250 Hz Bass,
and Other, positive paired Bass and Other medians, and higher Other than the
matched continuation. Apply the Bass SIR, source-absent leakage and solo Bass
preservation checks. The standard combined exporter accepts the final Bass
checkpoint with `--bass-updates 8000 --bass-parent-updates 40000`.

## Bass continuation with release-relative leakage and preservation penalties

`configs/bass-release-margin-finetune.json` adds one term to the residual
Other recipe. The released Bass EMA provides a reference output on the same
augmented input, including warmup and synthesis alignment. Supply its path
on both fresh and resumed runs. The example starts fresh Adam and EMA from
the released Bass weights.

```sh
python train_streaming.py --config configs/bass-release-margin-finetune.json \
  --manifest data/train.json --validation-manifest data/valid.json \
  --checkpoint /path/to/bass.pt --sha256 a75137f77e4c9be4868fc6fe3320cf784410519ff6bf4baeb281342eb99524c7 --role ema \
  --drums-checkpoint /path/to/drums.pt --vocals-checkpoint /path/to/vocals.pt \
  --bass-release-checkpoint /path/to/bass.pt --output /path/to/new-run
```

| Condition during training | Per-window degradation relative to the released Bass EMA | Tolerance |
|---|---|---:|
| Ordinary mix, Bass reference at or below −50 dBFS | Rise in Bass output dBFS | 0.50 dB |
| Bass removed, input above −50 dBFS | Rise in Bass output/input dB | 0.50 dB |
| Bass alone, reference above −50 dBFS | Loss of scale-dependent Bass SDR | 0.10 dB |

For each condition, average the positive excess above tolerance over all
eligible one-second stereo windows. An empty condition contributes zero.
The three means receive equal weight. The coefficient of their average is
`0.003270580966293747`. It was set on eight preselected training groups by
measuring gradients at the completed residual-Other EMA. The weight is 0.20
times the median ratio of the full existing objective's gradient norm to the
unit-weight penalty's gradient norm. All eight groups had a nonzero penalty
gradient. Only the student Bass model receives updates.

The matched comparison uses the same 8,000 updates and addressed crops as
`configs/bass-residual-other-finetune.json`. Each checkpoint authenticates the
frozen Bass reference and loss specification. The final EMA is evaluated on
ordinary mixes, Bass-removed inputs and isolated Bass with the original
development criteria. The frozen reference runs only during training.

## Released inventory and reconstruction limits

The [model card](../MODEL_CARD.md) identifies the three missing MUSDB songs,
MoisesDB, the duplicate exclusion, and the separate baseline lineage. The
[portable inventory](../configs/released-training-inventory.json) preserves all
301 selected recordings and prepared-file identities. The [reference Moises
converter](benchmark.md) is new code with an explicit conversion policy; the
historical raw conversion script is not available, so it is not a claim of
byte-identical data reproduction. Native training checkpoints are not distributed.

### Interpolating a Bass continuation with its parent

The released Bass specialist is the 40,000-update EMA. The
`configs/bass-release-margin-finetune.json` recipe initializes from that EMA
and trains for another 8,000 updates with fixed Drums and Vocals. Keep both
authenticated checkpoints to reproduce an interpolation of their Bass parameters.
The continuation checkpoint also contains its matching raw, Adam, EMA and RNG
recovery state.

With the ordinary independent export arguments, use the continuation for
`--bass-checkpoint` and `--bass-sha256`. Set `--expected-updates 40000`,
`--bass-updates 8000` and `--bass-parent-updates 40000`. Add
`--bass-blend-parent` with the release checkpoint path,
`--bass-blend-parent-sha256` with its digest and `--bass-trained-fraction` with
the selected fraction between 0 and 1. Zero reproduces the parent and one
reproduces the continuation. The exporter checks the continuation's
initialization fingerprint, interpolates each learned tensor in FP64 on CPU,
and rounds once to FP32. Both endpoints must have identical fixed buffers.

The graph runs a single Bass model. Its manifest records both source
checkpoints, the fraction and the reconstructed state fingerprint. The
interpolation performs zero further optimizer updates. Drums, Vocals and the
physical residual calculation use the same training and deployment definitions
as the source endpoints.

For training-only calibration, pass the training tracks, the released combined
model and a mapping of fractions to authenticated Bass models to
`stemgenrt.bass_interpolation_eval.score_bass_interpolation_track`. Include
the released model at fraction zero. The scorer streams each track from its
origin on the ordinary mix, isolated Bass and the mix with Bass removed.
Aggregate each fraction's tracks with `summarize_bass_tracks` and select
with `select_bass_fraction`. In this experiment the candidates are 0.125,
0.25, 0.5 and 0.75. SIR, solo projection level and solo SDR tolerate a loss
of 0.10 dB. Both leakage measures tolerate a rise of 0.50 dB. Among fractions
within all five limits, selection maximizes the smallest gain in Bass, Other
and low-Bass SDR. If every fraction exceeds a limit, the smallest worst excess
relative to its tolerance takes priority. Exact ties favor the smaller fraction.
Score only the selected setting on development.

### Bass-only preservation weight

`configs/bass-solo-margin-finetune.json` repeats the 8,000-update
release-margin continuation with `release_margin_solo_multiplier` set to 4.
Run the same training entry point with the same Bass release and fixed Drums
and Vocals checkpoints used by `configs/bass-release-margin-finetune.json`.
Each condition averages its excess over all its eligible one-second windows.
The objective sums the ordinary quiet excess, the Bass-removed excess and
four times the Bass-only SDR excess, then divides by three and applies
`release_margin_weight`. This preserves the absolute coefficients on both
leakage terms. A multiplier of one reproduces the original recipe.
The optimizer journal records the multiplier and each condition's unweighted
mean excess. Training snapshots bind the multiplier to the objective for
recovery and EMA evaluation.

### Lower-rate Bass release-margin continuation

`configs/bass-margin-low-lr-finetune.json` starts from the released
40,000-update Bass EMA and uses the equal-weight Bass release-margin objective.
Its 100-update warmup reaches a peak learning rate of 0.0001, followed by the
same cosine decay to 0.00001 at update 8,000. Both rates are one third of
those in `configs/bass-release-margin-finetune.json`. Use the same
training entry point, authenticated Bass release and fixed Drums and Vocals
checkpoints. The sampling addresses, optimizer settings other than the
learning rate, and EMA decay are identical. Recovery uses the configuration
stored with this training run.

### Sampling difficult isolated Bass

`configs/bass-hard-solo-finetune.json` uses the lower-rate continuation and
changes how the trainer chooses its single Bass-only source view. Odd updates
use the original batch index 15. On even updates the frozen released Bass EMA
renders all 16 isolated, augmented Bass crops from the beginning of their
warmup. Each crop needs at least two complete active one-second windows.
The trainer chooses the lowest mean bounded SDR below 50 dB. It prefers
index 15 in a tie, then the lowest index. If no crop qualifies, it uses 15.

The trainer uses the selected crop for both the existing auxiliary Bass-only
loss and its release margin. The 16 ordinary mixtures, Bass-removed view at
index 14, per-view weights and number of optimizer updates use the same
recipe. The journal records the selected index, window counts and release
scores for each screened group. Checkpoint recovery validates the sampler and
its release fingerprint. Inference uses the trained Bass specialist directly.

### Repeat the matched Bass sampling experiment

`configs/bass-low-lr-repeat.json` and `configs/bass-hard-solo-repeat.json`
start at crop address 8,768,000, immediately after the original 8,000-update
experiments. Both consume 128,000 new crop addresses from the same training
recordings. Use the released Bass EMA as the starting checkpoint and release
reference for each run, with the same frozen Drums and Vocals peers described
above. Give each run a separate output directory and a fresh optimizer.

The first recipe uses the fixed Bass-only view. The second uses the alternating
hard-solo sampler. Compare their final EMAs on the same evaluation excerpts
at the original levels. The journal records the crop addresses, audio hashes
before and after remixing, learning rates, and selected views.

### Screen the Bass-only view every fourth update

Use `configs/bass-quarter-rate-solo.json` with the training command, released
Bass initialization and frozen reference checkpoints from the matched sampling
experiment. This continuation uses the same 8,000 updates and crop addresses
as `configs/bass-hard-solo-repeat.json`. It screens the 16 isolated Bass crops
on one-based updates 4, 8, 12 and every fourth update thereafter. On other
updates the trainer uses crop 15 for the Bass-only view. It records the
selected index on every update and the release scores for each screened batch.

The checkpoint records the screening schedule and the frozen Bass fingerprint.
Resume with the same recipe. Use the final Bass EMA with the independent model
exporter and the released Drums and Vocals checkpoints.

Evaluate all three final EMAs on the same excerpts using the released peers.
Pass the per-song results from `score_bass_interpolation_track` to
`stemgenrt.bass_sampling_eval.compare_sampling_runs(fixed, alternating, candidate)`.
The report pairs songs by name and excerpt, combines ordinary Bass and Other
SDR gains with equal weight, and measures how much of the alternating sampler's
isolated-Bass gain over fixed sampling the candidate retains. The default
95% percentile intervals use 20,000 paired song resamples.

To repeat the quarter-rate schedule on the original stream, pass
`configs/bass-quarter-rate-original-stream.json` to the same training command.
It starts at crop address 8,640,000 and ends just before 8,768,000. Its matched
controls use `configs/bass-margin-low-lr-finetune.json` for fixed sampling and
`configs/bass-hard-solo-finetune.json` for alternating sampling. Use a separate
output directory for each run and its original config for checkpoint recovery.

Call `stemgenrt.bass_sampling_eval.compare_sampling_streams(original, repeat)`
with a mapping from `fixed`, `alternating` and `candidate` to each stream's
ordinary and controlled per-song records. The function averages the two
quarter-rate effects within each song before bootstrapping songs. It also
reports the original-stream effect minus the repeat-stream effect and the
isolated-Bass gain retained on each stream. The intervals describe variation
across songs for these two training streams.

### Train Bass with active-window residual Other SDR

Use `configs/bass-residual-window-sdr.json` with the same released Bass EMA,
frozen Drums and Vocals checkpoints, and training command as the hard-solo
repeat. Both recipes use 8,000 updates and the same 128,000 crop addresses.

On each of the 16 ordinary mixtures, compute Other from the aligned stereo
waveforms as `mixture - ((drums + bass) + vocals)`. The recipe weights the
mixture-normalized Other error by 3.6397063864983807. It also weights negative
Other SDR in dB by 0.043483909366881006. Both coefficients come from gradient
norms on eight training batches at the released Bass weights.

The SDR term uses complete one-second windows whose recorded Other reference
is above −50 dBFS. It uses stereo signal and error energies, a ratio epsilon
of 1e-12, and bounds of −60 to +60 dB. Average the eligible windows within
each crop, then average the eligible crops equally. A group with no eligible
crops contributes zero SDR loss and zero SDR gradient. The mixture-normalized
term still covers every crop. The trainer computes both terms from a single
render of each frozen peer and applies them to the ordinary group once. The
journal records the two losses and the active window and crop counts.
Checkpoints bind both coefficients, the metric settings and the peer hashes
for recovery. A zero or omitted `residual_other_sdr_weight` uses the original
residual Other recipe.

### Averaging two matched Bass training runs

Train the two Bass continuations independently from the released 40,000-update
Bass EMA. Use `train_streaming.py` with `configs/bass-hard-solo-finetune.json`
for the first run and `configs/bass-hard-solo-repeat.json` for the second. Each
run uses its own output directory and the same recorded training and validation
manifests, frozen Drums and Vocals checkpoints, and Bass release checkpoint for
the preservation objective. The first recipe starts at crop address 8,640,000,
the second at 8,768,000. Each performs 8,000 optimizer updates with 16 crops per
update. Keep both complete training checkpoints and their SHA-256 digests.

With the usual `scripts/export_independent_model.py` arguments, pass one
continuation as `--bass-checkpoint` with its `--bass-sha256`. Pass the other as
`--bass-replicate-checkpoint` with its `--bass-replicate-sha256`. Set
`--expected-updates 40000 --bass-updates 8000 --bass-parent-updates 40000`.
The exporter checks the common initialization, matching training recipes and
dataset identities, disjoint crop addresses, and fixed buffers. It averages the
two final EMA parameter tensors in FP64 and rounds each mean once to FP32.

The exported graph runs one Bass specialist. The export manifest records both
checkpoint hashes, the crop ranges, each EMA fingerprint, and the resulting
state fingerprint. The original checkpoints retain the optimizer and RNG states
needed to recover each individual training run.

### Average the fixed and alternating Bass runs on two streams

Train all four Bass continuations from the same released Bass EMA, with the
same frozen Drums and Vocals peers and release reference used in the matched
sampling experiment. Use a separate output directory, optimizer and EMA for
each run. Resume an interrupted parent with its own config and checkpoint.

| Training stream | Fixed Bass-only crop | Alternating hard Bass-only crop |
| --- | --- | --- |
| Original | `configs/bass-margin-low-lr-finetune.json` | `configs/bass-hard-solo-finetune.json` |
| Repeat | `configs/bass-low-lr-repeat.json` | `configs/bass-hard-solo-repeat.json` |

Each recipe runs 8,000 updates. Verify each final full training checkpoint and
its SHA-256. In the independent exporter, supply the original fixed checkpoint
with `--bass-checkpoint` and `--bass-sha256`. Add the other three checkpoints
with one `--bass-sampling-parent CHECKPOINT SHA256` per checkpoint. Use
`--expected-updates 40000 --bass-updates 8000 --bass-parent-updates 40000`
and the released Drums and Vocals checkpoints. The exporter checks both
training schedules on both stream ranges, their common initialization, data,
training settings and complete Adam and EMA state. It averages the four final
EMA parameters with equal weights in FP64 and rounds once to FP32. The exported
graph runs one Bass specialist. Its checkpoint report records all four parent
digests, sampling schedules and crop ranges.

For evaluation, export each pair separately with `--bass-replicate-checkpoint`
and its digest. Pass the fixed-pair, alternating-pair and four-parent per-song
records to `stemgenrt.bass_sampling_eval.compare_bass_sampling_averages`.
It reports each paired difference and the gain over the mean of the two
within-schedule scores. Its joint score gives equal weight to ordinary Bass
and residual Other SDR within each song.

## Fitting the drum waveform decoder

The drum specialist adds 256 gated waveform basis functions to its spectral estimate. A calibration can learn a gain between 0.5 and 1.5 on each decoder column. The matched control learns one shared gain. The fitted gains are folded into the existing decoder weights, so the streaming model keeps its learned recurrent states, hop size and overlap synthesis.

Use `scripts/train_drum_waveform_gains.py` with the registered plan, its SHA-256 and an allocated output directory. Run `statistics` on the fitting artists, then `fit`. Each fitting record stores checksummed sufficient statistics for resumption. Both fits minimize the same artist- and corpus-balanced regularized squared-error objective on ordinary Drums, physical Other, quiet backing, isolated Drums and absent Drums. One addressed sample per hop and both channels contribute to fitting. The scoring stages use the full waveforms.

Run `score --panel transfer` and `score --panel development`, then `report`. The plan contains artist-disjoint panels, authenticated source and data paths, the original Drums and Vocals, and the fitted Bass peer. Supply `--drum-waveform-gains WEIGHTS SHA256 basis` or `scalar` to the independent model exporter with the same three starting peers and filtered Bass configuration.

## Training Bass and Vocals together

The paired residual experiment starts from the same three streaming peers in both arms and trains the final complex mask weights and biases of Bass and Vocals. Drums and the fitted Bass filter remain fixed. One arm optimizes squared physical Other error with both learned contributions present. Its matched control removes the cross-product of the Bass and Vocal waveform changes. Both share the same first update, trainable parameters and supervision for each individual source.

Use `scripts/train_bass_vocal_pair.py fit` with `--plan`, `--sha256` and `--output` to train the registered fit. Each fitting excerpt contributes its natural mixture and a second mixture with a vocal from another artist in the same corpus. Supervision includes ordinary mixtures, quiet backing, isolated sources and missing sources. Each arm uses 192 Adam updates at a learning rate of 0.00003. The public schedule constructor records the exact source, offset, donor and auxiliary view for each update.

Training and optimizer replay require one visible CUDA GPU and a plan with `fit_device` set to `cuda`. The plan binds the PyTorch, CUDA and cuDNN versions, device, deterministic flags and cuBLAS workspace. Every trainable weight, gradient and Adam tensor stays on that GPU. New comparisons start both arms from the same original streaming parents. The `score_device` field selects where to measure their saved endpoints.

A partial `fit --stop-after 1` and a subsequent `fit` exercise real resume through the normal trainer. `replay` verifies the next update and both Adam states after fitting. Run `score --panel transfer`, `score --panel development` and `report` with the same plan, digest and directory. For streaming export, supply `--bass-vocal-coupling CHECKPOINT SHA256 coupled` or `separate` to the independent model exporter, with the starting three peers and filtered Bass configuration from training.

## Fitting a bounded Bass and Vocal output correction

The shared and subband readouts process each emitted stereo hop in seven levels of the Haar transform. Both predict separate weights for receiving and removing energy. The shared readout learns four coefficients. The subband readout learns 32. The original three separators stay frozen. A taper makes the correction exactly zero at the first and last sample of each hop.

The correction norm is bounded by the smaller of the allowed change relative to the original source and the allowed change relative to its difference from the physical mixture. By the triangle inequality, the isolated-source SDR loss is at most 0.08 dB and the absent-source level increase is at most 0.20 dB up to FP32 rounding. The bounds apply on every hop. The held-artist report also checks quiet backing, boundary error and high-frequency error.

Use `scripts/train_bounded_readout.py` with `--plan`, `--sha256` and `--output`. Run `fit --stop-after 1` followed by `fit` and `replay` on the registered CUDA GPU. Score `transfer`, `development` and `fresh` using `score --panel`, then run `report`. The fresh panel consists of training-corpus artists excluded from this fit and the other two panels. Export either trained arm using `--bounded-readout CHECKPOINT SHA256 shared` or `subband` with its original three peers. The combined graph performs the correction on the aligned physical hop and adds no recurrent state.

### Learning the correction direction from causal context

`scripts/train_context_readout.py` fits two matched waveform regressors on CUDA. Each uses normalized stereo waveforms from the current mixture, Drums, Bass and Vocals. The context arm also reads the mixture three and six emitted hops earlier. The native and ONNX paths take these samples from the Vocal separator's existing input history. Each source correction has zero endpoints and retains the isolated and absent-source bounds described above.

The registered training plan supplies 24 physical crops per artist across two corpora. Its 576 originals and 576 distinct-artist Vocal remixes are paired across both models. Training combines a supervised error-direction target with the physical waveform loss. The target is built only while training, using the recorded stems. Both optimizers, parameters, RNG and update addresses are saved together. Use the `fit`, `replay`, `score --panel` and `report` stages with the bound plan, its SHA-256 and a shared output directory. Scoring includes the previous frequency-specific model on the identical physical waveforms.

For export, pass `--context-readout CHECKPOINT SHA256 context` to `scripts/export_independent_model.py` with the three matching specialists and embedded filtered Bass. The `current` arm uses the same model dimensions with the three mixture observations all taken from the present hop. Use the combined streaming graph for both arms.

### Estimating complex source-spectrum corrections

`scripts/train_spectral_readout.py` compares two CUDA-trained models on the same 576 original crop addresses and 576 distinct-artist Vocal remixes. The originals are excerpts drawn from 130 recordings by 24 artists. Both models analyze the four estimated source spectra in a 1,024-sample frame ending at the current emitted hop. A shared network uses stereo energy, coherence and neighboring harmonics to estimate how much of each source to reassign to Bass and Vocals. The `gain` model learns signed real coefficients. The `phase` model also learns their imaginary parts. Both use the same per-hop edge taper, isolated-source and absent-source limits, and compute Other by physical subtraction.

Each of the 1,152 paired Adam updates uses 32 time-stratified scored hops of the native, quiet-backing and isolated or absent-source views. The objective weights the normalized complex-spectrum error at 85% and the protected waveform loss at 15%. The plan fixes the crop order, remixes, hop-selection seed, optimizer settings, input hashes and assessment panels. Use `fit --stop-after 1`, `fit` and `replay` with the same `--plan`, `--sha256` and `--output`. Run `score --panel` for each of `transfer`, `development` and `fresh`, followed by `report`. The report includes simultaneous artist-bootstrap intervals for both models, the parent and two earlier protected corrections.

For export, supply `--spectral-readout CHECKPOINT SHA256 phase` or `gain` to `scripts/export_independent_model.py` with the matching three specialists and embedded filtered Bass. The combined 16-state graph appends one FP32 tensor of shape `[1, 4, 2, 896]` for the previous aligned mixture, Drums, Bass and Vocals. This adds 28,672 bytes of persistent state. The graph still accepts one 128-sample stereo hop at a time.

### Learning when a spectral correction should reverse

The signed confidence model reads the final recurrent layer of the Drums, Bass and Vocal specialists on each emitted hop. It combines those 544 values with 24 stereo power, high-frequency energy and correlation measurements of the waveforms. A small network returns one factor each for Bass and Vocals. Both factors start at one. The positive control can mute or attenuate the pretrained real-gain correction. The signed model can also reverse it. Both retain the original per-hop isolation and absence limits, 128-sample output alignment and 16-state streaming interface.

Use `scripts/train_spectral_confidence.py` with the plan, SHA-256 and output directory for the `fit`, `replay`, `score --panel` and `report` stages. The registered real-gain checkpoint joins the three specialist weights as a required training input. Each CUDA update uses 128 time-stratified hops on the same ordinary, quiet and guard waveforms in both arms. It combines a sign-prediction objective weighted by the change in source error with the coupled physical waveform loss. The checkpoint stores both Adam states, the recorded audio addresses, the selected hops and random state.

Add `--spectral-confidence CHECKPOINT SHA256 signed` or `positive` to the combined export with `--spectral-readout GAIN_CHECKPOINT GAIN_SHA256 gain`. The exporter checks all four parent identities. The one-hop graph reads the specialists' existing updated recurrent states.


## Bass fader null experiment

Run `scripts/screen_fader_null.py --plan PLAN --sha256 DIGEST --output DIRECTORY` on the registered GPU to measure the original separator and save labeled difference audio. Use genuine aligned stereo Bass and Drums references to locate a bass onset overlapping a low-frequency drum transient. Apply a 3 dB Bass fader with a 256-sample half-cosine at each end. The dry and edited mixes and their source targets share one peak-protection gain. `scripts/prepare_fader_events.py` selects reproducible, non-overlapping training notes and excludes the diagnostic excerpts.

`scripts/train_fader_null.py` accepts the registered plan and its SHA-256 for the fit, replay, score and report stages. Two CUDA fits start from the same filtered-Bass specialist system. Both receive ordinary dry, edited and isolated or absent source supervision. The difference arm also matches the known four-stem change. Each checkpoint contains both sets of trained output weights, optimizer moments, cursor and RNG state. Verify the second update in a fresh process using the replay stage.

Evaluation carries the state through entire untouched songs on held-out artists. It separately measures fader spill and isolated, absent and quiet-backing performance. `scripts/export_independent_model.py --fader-null CHECKPOINT SHA256 ARM` exports either completed arm with the original 15 streaming states. Supply the original three specialists, Bass sampling parents and filtered agreement gate. Every render uses the 128-sample hop and computes Other from the delayed mixture.

## Causal kick memory

The same-song kick comparison uses the original frozen Drums, filtered Bass and Vocals specialists. Their training and authenticated checkpoint loaders are included in this package. The experiment performs zero optimizer updates. A fixed C++17 postprocessor takes the already-emitted stereo Drums and Bass hop and returns equal-and-opposite low-frequency corrections. It stores up to eight earlier drum-dominant attack and decay profiles and abstains when the current prefix or source balance gives insufficient evidence. The external-song comparison admits a level-matched external template at exactly the same times. A new session starts with an empty bank.

Build the shared library with `stemgenrt.kick_memory.build_library(output)` and open it with `stemgenrt.kick_memory.library(output)`. Call `KickMemory(lib, external_profiles).process(drums, bass)` with aligned 128-sample stereo hops. The first correction is for same-song memory and the second for the external-song control. Add a correction to Drums, subtract it from Bass and compute Other from the aligned mix. The original ONNX specialist graph provides the three unmodified estimates.

`scripts/evaluate_kick_memory.py` runs the donors, development, transfer and report stages of a registered comparison. Supply the plan, its SHA-256, the output directory and the compiled library for inference. The assessment checks every original song sample against the preceding full-song baseline and reports matched artist intervals, cold-start coverage, isolated-source losses and the Bass fader null.


### Paired Bass and Drums swaps

To measure how the frozen separator responds when only one instrument changes, run `python -m stemgenrt.stem_swap_evaluation score --plan <plan.json> --sha256 <digest> --output <directory>` with the registered CUDA device. Use the same arguments with `report` to summarize the saved artist measurements. The evaluation uses the existing specialist weights and performs zero optimizer updates.

Each group crosses two real Bass passages with two Drums passages over the same backing. Both passages serve in turn as the original backing. The four mixes and an identical-input control share warmup, a gain and the streaming delay. Reference measurements identify low drum attacks and stable Bass sections. The reported leakage is the change in the held instrument estimate relative to the known change in the other instrument. It is measured in dB, with more negative values indicating better isolation. Artist-paired confidence intervals compare the two directions.


### Prospective sustained-Bass comparison

Run `python -m stemgenrt.sustain_replication score --plan <plan.json> --sha256 <digest> --output <directory>` on the registered CUDA device, then run the `report` stage. Selection uses isolated recorded stems before separator inference. Disjoint passage pairs are chosen on reference activity and natural level difference. The louder changing instrument is attenuated uniformly across both performances and both backings so its change energy equals that of the other instrument during sustained bass. All four mixes and the original-input sham share the same streaming state history before the edit. The report compares both leakage directions with paired artist intervals and records the realized level mismatch in dB.


### Independent studio recordings

Install the `training` and `studio-eval` extras to run `python -m stemgenrt.studio_sustain score --plan <plan.json> --sha256 <digest> --output <directory>`. Use the same arguments with `report` to obtain the primary artist contrast. The source is a pinned RawStems archive revision. The evaluator authenticates individual FLAC members and their decoded PCM, constructs a fixed mix from a kick microphone, an overhead microphone, Bass and backing, and matches the two source interventions during recorded sustained-Bass regions. All artists and reference-only choices are committed before separator inference. Metadata, checksums and scores are retained. The original source audio is used locally and stays out of distributions. An effect on these constructed mixes measures interference sensitivity. Estimating full-song separation gains requires evaluation on untouched music.

## Paired Bass source consistency

Create the reference-only training schedule using `python -m stemgenrt.source_consistency_schedule --discovery <fit-panel-plan.json> --full-song <assessment-plan.json> --output <addresses.json>`. Every artist, stem exchange and polarity address is fixed before either arm trains.

From a registered study plan, run `python -m stemgenrt.source_consistency_training fit --plan <plan.json> --sha256 <digest> --output <directory>` on the selected CUDA device. The `replay` stage checks the exact second optimizer update from the first checkpoint. Run `score` twice with `--panel development` and `--panel transfer`, then use `report` for the paired artist estimates.

Both fitted arms begin at the same filtered Bass checkpoint and update only its mask output heads. The control receives the full supervised target on every transformation and an isolated or absent Bass guard. The second arm adds a penalty on the part of the output that violates an exactly known source relationship. The registered method selects either matched Drums exchanges during a held Bass note or independent changes of Drums and Bass polarity on a real recording. For the polarity method, the four views have the same backing and the true Bass must change sign exactly when the input Bass does. The penalty suppresses the three inconsistent sign combinations. Every fit, gradient, Adam update and recovery replay runs on CUDA. The deployment helper reconstructs the fitted head on the verified original streaming model.

The full-song assessment carries each model from the first sample through the last partial hop. It compares the two fits and their common parent, measures the same transformation on separate artists, and also checks isolated and absent Bass and the residual Other output. The paired checkpoint retains both arms, Adam state, history and RNG state.

Use the public independent exporter with the original three parents, the filtered Bass agreement gate, and `--source-consistency <checkpoint> <sha256> <supervised|difference>`. Its model description records the fitted Bass checksum, trained transformation, parent states, and exact update count.

For independent polarity flips, the held-artist report also gives the energy of the constant response, the response with Drums sign, and the response with the product of Drums and Bass signs. It separately measures waveform error in the retained Bass-sign component. These four measurements distinguish suppressing unwanted spill from losing the intended Bass. Every component uses the same four physical inputs and saved artist-level comparisons.

## Past-cycle Bass feasibility study

The cycle evaluator asks whether the Bass specialist's own recent waveform can preserve a pitched note while a drum competes with it. It compares the frozen output, attenuation of the low band, and replacement of the same amount of low-band audio by a past cycle. Each method uses the same estimated Bass and Drums. The fixed gate measures past stereo periodicity and the increase in low drum energy. Both correction paths crossfade at hop boundaries. The processor retains 4,096 samples of each input across blocks and needs no future hop.

Use `python -m stemgenrt.bass_cycle_evaluation score --plan <plan.json> --sha256 <digest> --output <directory>` with the registered CUDA device. Use `report` to aggregate the per-artist measurements. The study scores original recorded excerpts, a physical +3 dB change of the recorded Drums, and isolated and absent Bass. Other receives the opposite correction to keep the mix sum exact. The protocol makes zero optimizer updates. A positive excerpt result would motivate a trained and timed streaming candidate.

## Drum-conditioned Bass teacher

This experiment runs the frozen Bass specialist on the original mixture and on the same audio after the frozen Drums estimate has been subtracted. The candidate blends the two aligned Bass estimates. A control subtracts Drums directly from the first Bass output. A diagnostic supplies the true drum track on labelled recordings to measure the effect of better drum removal. All three calibrations use the same causal gate, fitting artists and normalized Bass and Other objective. The gate bypasses nearly isolated or absent Bass and quiet mixtures. Drums and Vocals stay fixed and Other is computed from the original mixture.

Run `python -m stemgenrt.drum_conditioned_training fit --plan <plan.json> --sha256 <digest> --output <records>` on the registered GPU. The fitting stage saves the original error energies and cross-products by artist. It solves the bounded scalar calibration on CUDA and saves each coefficient, parent checksums and input identities. Re-running `replay` verifies exact recovery from those artist records. Use `score --panel development` and `score --panel transfer` with the same plan and records, then `report` for whole-song, isolated and absent Bass comparisons.

For offline inference, run `python -m stemgenrt.drum_conditioned_render --plan <plan.json> --plan-sha256 <digest> --checkpoint <calibration.pt> --checkpoint-sha256 <digest> --audio <stereo.wav> --output <new-directory>`. The default path uses only estimated Drums and writes four aligned 44.1 kHz stems. The extra Bass pass is a teacher candidate. A single-pass student or real-time deployment requires its own quality and timing assessment.

## One-pass student of drum-conditioned Bass

The student runs each original specialist once. It adds a bounded-by-activity, causal correction to the Bass output and subtracts that correction from Other. The 150 learned coefficients combine five source bands with stereo mid and side waveforms and five level features. The bands come from Bass, Drums and the remaining mixture. The history consists of 2,560 samples of the mixture and the two estimates. Block boundaries and the final partial hop preserve physical alignment.

Run `python -m stemgenrt.single_pass_bass_training fit --plan <plan.json> --sha256 <digest> --output <records>` on the registered CUDA GPU. For each training artist the fit saves the normal equations and both target vectors. An ordinary supervised student and a matched teacher student use the same stereo inputs, regularization, eight sample phases across passages and isolation guards. The teacher student combines ordinary supervision with the registered second-pass correction. A reference-drum teacher may supply training labels when selected in the plan. The student always renders new audio from the unlabelled mixture. The `replay`, `score --panel development`, `score --panel transfer`, and `report` stages verify exact coefficient recovery and whole-song transfer.

The same public file renderer accepts the student plan and `student.pt` checkpoint with `--arm distilled` or `--arm supervised`. Its default for a student plan is the distilled arm. One-pass refers to specialist invocation count. Runtime, listening and final independent quality confirmation require separate measurement.

## Independent full-song confirmation

A qualifying drum-conditioned teacher and at most one qualifying single-pass student can be assessed on test artists outside the original separator training and the readout design panels. The registration fixes identity exclusions, audio checksums, model weights, artist resampling, and decision thresholds before the first recording is scored. When both students qualified earlier, a positive lower bound for the paired distillation gain is required to select the distilled student. Every candidate uses only the mixture for inference.

Run `python -m stemgenrt.conditioned_bass_confirmation score --plan <plan.json> --sha256 <digest> --output <records>` on the registered CUDA GPU. It carries specialist and correction state through complete songs and the final partial hop. The `report` stage uses equal corpus weights and a central 97.5% interval on paired artist gains for each of at most two prespecified comparisons. The report includes Bass, Other, the four-stem mean and isolated and absent Bass. Historical benchmark use of these catalogues is recorded separately from their first use for these candidates.

## Partial removal of Drums at the Bass input

The Drums and Vocals specialists each process the original mixture. The Bass specialist processes the mixture after a learned fraction of predicted Drums has been removed. A causal gate uses recent levels of predicted Drums, the mixture and their residual. The system runs each specialist once and forms Other from the physical input and the three estimated sources. Drums must be available before Bass can process the corresponding samples.

Use `python -m stemgenrt.partial_drum_training fit --plan <plan.json> --sha256 <digest> --output <records>`. The CUDA calibration tests five fixed suppression values and selects one from artist-balanced Bass and Other errors on ordinary mixtures and isolated and absent Bass examples. The checkpoint saves the selected gain, the five objective values, per-artist record checksums and frozen parent identities. The `replay` stage verifies exact recovery. The two `score --panel` stages and `report` measure full songs against the original model and the calibrated two-pass teacher.

The public `stemgenrt.drum_conditioned_render` command accepts the input-conditioned plan and its `input.pt` checkpoint. It renders four original-length WAVs using only the mixture. Reducing the number of Bass evaluations and meeting an audio-device scheduling deadline are separate measurements.

## Hop-by-hop conditioned export

Export a frozen two-pass or partial-input Bass checkpoint using `python -m stemgenrt.conditioned_streaming_export --plan <fit-plan> --plan-sha256 <digest> --checkpoint <checkpoint> --checkpoint-sha256 <digest> --output <new-graph.onnx>`. The graph includes each specialist, causal gate, pending audio, independent recurrent state for every Bass pass, and the physical Other residual. Its metadata identifies the training plan and fitted weights.

One inference call takes a stereo 128-sample hop, a one-element float32 valid-sample count and the complete prior state. Use 128 for continuous audio. On a partial last hop, pad with zeros and supply its true length. Feed two zero hops with zero valid samples to flush, remove the first two output hops, then trim to the physical recording length. All state starts at zero and a transport reset clears every tensor. The last two source-processing stages give 256 samples of graph alignment, compared with 128 for the original separator. Host and device buffering contribute additional latency.

The companion `stemgenrt.conditioned_streaming_evaluation` command takes a registered deployment plan, SHA-256 and output directory. The `export`, `verify`, `timing` and `report` stages export all selected graphs, compare complete real-audio outputs with literal GPU hops, and measure one-thread ONNX Runtime host calls on a pinned local Linux core. The public graph uses an explicit state and valid-count interface. An existing plugin host must implement that interface before it can use this graph.

## Bass readout with frozen source memories

The earlier fixed one-pass Bass filter supplies a shared starting estimate. A 48-unit network takes the normalized Bass and Drums recurrent memories for the currently emitted physical hop and the levels of four source waveforms. It predicts 30 bounded gains for gated stereo filter bands. The correction tapers to zero at both hop boundaries. Each frozen source specialist processes the original recording once. The additional network has no future-hop input. Residual Other carries the opposite change.

Fit using `python -m stemgenrt.memory_bass_training fit --plan <plan.json> --sha256 <digest> --output <records>`. Paired supervised and distilled heads start with identical zero output. The fitting stage saves 48 sampled physical hops per training excerpt and their per-hop waveform normal equations. Each AdamW step runs on the registered GPU. The checkpoint retains both heads, both optimizers and the complete fitting cache identities. The `replay` stage repeats the last 32 updates from the saved step-736 anchor. Score complete songs with `score --panel development` and `score --panel transfer` and run `report` for comparisons with the original Bass model, the shared static filter and the matched alternative.

Use the public `stemgenrt.drum_conditioned_render` command with the memory plan, its `student.pt` and `--arm supervised` or `--arm distilled` for real stereo files. The recorded drum-conditioned teacher supplies labels during training only. Target-device timing requires an export and measurement for these learned heads.

## Bounded two-pass blends by frequency and stereo component

The two Bass estimates come from the original mixture and from that mixture after removing estimated Drums. Both candidates start with the previously calibrated global blend. Five complementary 512-tap causal bands divide the difference between estimates into stereo mid and side. One candidate learns ten bounded band gains. The other learns four interpolation corners per band/component, driven by past drum share and the coherence between Drums and the removed signal. All original specialist weights and the solo bypass are retained, and Other is the physical mixture residual.

Use `python -m stemgenrt.bandwise_drum_training fit --plan <plan> --sha256 <digest> --output <records>` for GPU fitting. Each artist supplies a normalized quadratic objective. A bounded regularized solver chooses gains between zero and one. The snapshot includes both weight vectors, the original teacher, source checksums and per-artist statistics. The `replay` stage reproduces the fit, and `score --panel development`, `score --panel transfer` and `report` compare both models with the frozen global model and the original Bass separator. The two main Bass comparisons use intervals adjusted for testing two candidates.

The public `stemgenrt.drum_conditioned_render` command uses the bandwise plan and `blend.pt` with `--arm bands` or `--arm context`. It emits the four aligned original-length stems. This file renderer and its causal features require a separate target-host timing measurement.

## Reciprocal Drums and Bass re-separation

The reciprocal experiment keeps the established Bass estimate from a mix with estimated Drums removed. A second Drums pass processes the mix with the original Bass estimate removed. The drum-only arm assigns the full complement of the Drum correction to Other. The reciprocal arm can return part to Bass. Both use the previously observed 16-hop activity in the estimated Drums and the remaining mixture. The two conditioned specialists use independent states and can follow the first-stage specialists concurrently.

Run `python -m stemgenrt.reciprocal_training` with a stage of `fit`, `replay`, `score` or `report`, plus `--plan`, `--sha256` and `--output`. Scoring also takes `--panel development` or `--panel transfer`. Calibration constructs two constrained, float64 least-squares objectives on the registered GPU. Isolated and muted Drums and Bass accompany the ordinary mixtures. Each completed artist has a recoverable record. Replay verifies the exact fitted checkpoint before full-song evaluation. Use `python -m stemgenrt.drum_conditioned_render` with the plan, checkpoint, their SHA-256 values, and a stereo 44.1 kHz recording. Select `--arm drums_only` or `--arm reciprocal` to write the four float WAVs.

## Stereo and mono confirmation of reciprocal separation

Use `python -m stemgenrt.reciprocal_confirmation` with `score` or `report`, the registered plan and digest, and the output directory. Each complete source recording is evaluated in stereo and after the same left/right fold-down has been applied to the mixture and all references. A sealed result for the original two-pass Bass model provides the stereo comparison. Each eligible Drum candidate also runs with independently fitted weights. All four isolated and muted controls use the same recording offsets in both channel conditions. The resulting differences are paired by artist and stratified by corpus.

## Distillation into the native Bass mask heads

This comparison changes only the Bass specialist's existing complex mask projections. A student learns the waveform change produced by the frozen two-pass Bass model. The matched control learns on the same source references and is anchored to the original one-pass estimate. The ordinary, isolated and muted examples come from 32 training artists. Both networks keep the existing recurrent state geometry and need one specialist pass per stem.

Use `python -m stemgenrt.native_mask_distillation` with `fit`, `replay`, `score` or `report`, the plan path and SHA-256, and an output directory. The two CUDA Adam fits use the same registered 256 passages and persist their parameters, optimizer moments, RNG and input cursor. Replay checks the second update against the saved state. The score stage uses `--panel development` or `--panel transfer` and verifies each archived comparison against the same reference audio and original waveform errors. The export stage accepts `--arm supervised` or `--arm distilled` and `--onnx` with a new destination. The public four-stem WAV renderer also accepts the trained checkpoint.

## Instrument-conditioned Vocals

This experiment applies a second Vocal pass to a mixture with estimated Drums removed, or to a mixture with estimated Drums and original Bass removed. Each configuration uses the confirmed two-pass Bass estimate and preserves the original Drums. The final Vocal estimate blends the original and second-pass results with a calibrated scalar and a causal, smooth activity gate. Other is reconstructed from the physical stereo mixture. Each candidate needs five specialist passes.

Run `python -m stemgenrt.instrument_vocal_training` with the `fit`, `replay`, `score` or `report` stage, a plan and SHA-256, and the output directory. GPU calibration uses 24 artists and equal artist weights. Ordinary excerpts are accompanied by isolated and muted Vocals and Bass. Replay reconstructs the frozen coefficients. Scoring requires `--panel development` or `--panel transfer`. The source and software stack support both models and the WAV renderer accepts `--arm remove_drums` or `--arm remove_drums_bass`.

## Protecting Bass in the Drum signal used for subtraction

The established Bass cascade subtracts estimated Drums before running the second Bass pass. This variant first estimates the component shared by the Bass and Drums predictions. In each of five causal bands and the stereo mid and side components, it uses the preceding 32 hops to predict the Drum waveform from Bass. The model adds a learned amount of that predicted waveform back to the second-pass input. The original Bass output blend, activity gate and four-specialist pass count are preserved.

Use `python -m stemgenrt.protected_drum_training` with `fit`, `replay`, `score` or `report`, the registered plan and SHA-256, and an output directory. The donor arm fits the accuracy of the subtraction signal against labelled Drums. The downstream arm chooses the strength using the final Bass and residual Other predictions. All fitting occurs on the GPU. Both can recover from completed artist records and replay their final coefficients. Scoring supports `--panel development` and `--panel transfer`. The public WAV renderer accepts `--arm donor` or `--arm downstream`.

## Full-song commercial catalogue transfer

The RecordPool evaluation compares the frozen original and two-pass Bass systems on a registered panel drawn from a historically curated collection. The catalogue was screened for content in earlier research. The confirmation plan excludes overlapping artists, titles and recording identities. The original training pipeline and deployable renderer for the two-pass system are described above. Donor-protection models enter the comparison only after satisfying the preceding full-song transfer criteria.

Run `python -m stemgenrt.recordpool_cascade_evaluation` with the `score` or `report` stage, `--plan`, `--sha256` and `--output`. The scorer checks each recording hash, evaluates the common physical length at the native stereo level, and saves whole-song and isolated/muted Bass errors on the registered GPU. It can resume at a completed song. Reporting uses paired artist gains with bootstrap resampling within the vocal-rich and instrumental groups at their observed artist weights. Each metric includes its own count of active references. The three-instrument score averages Drums, Bass and Other on each eligible song. This evaluation applies frozen checkpoints and makes zero optimizer updates. Commercial audio stays local.

## Bounding isolated Bass error on each physical hop

An isolated Bass input is also the exact reference Bass waveform. This experiment constrains the two-pass Bass estimate relative to the physical input. Within each stereo 128-sample hop, the strict model projects its proposal onto the ball centred on the mixture whose radius is the distance from original Bass to that mixture. The relaxed model increases that radius enough to allow up to 0.05 dB isolated-source error growth. The final partial hop uses its physical samples. Both consume the original mixture and model predictions. Their effect on mixed recordings is evaluated separately.

Use `python -m stemgenrt.hopwise_solo_training` with `fit`, `replay`, `score` or `report`, the registered plan, its SHA-256 and an output directory. The fit scores five correction strengths for each constraint and selects both strengths on the GPU using 24 training artists. Replay recovers the full training curves from completed artist records. Select `--panel development` or `--panel transfer` when scoring. The four-stem WAV renderer supports `--arm strict` and `--arm relaxed`. Other remains the residual of the physical mixture.

The projection also verifies the actual float32 output against the radius computed in float64. If rounding puts a hop outside the ball, each component moves one representable step toward the physical mixture. The original Bass hop supplies an exactly feasible fallback. The fitter, evaluator and renderer all use this operation.

## Independent artists in NI stem containers

The additional commercial-artist evaluation ranks the source recording IDs independently of model scores. It excludes previous artists, titles and recording identities, including the earlier 200-track selection. Source activity defines the two strata. The catalogue retains the historical inventory's technical and activity screens. The results therefore describe the registered NI stem collection and its supplied part assignments.

Run `python -m stemgenrt.fresh_commercial_evaluation` with `score` or `report`, `--plan`, `--sha256` and `--output`. FFmpeg decodes the five stereo ALAC streams at native level. The scorer checks the container digest and physical frame counts, evaluates the shared length on the registered GPU, and saves each complete song and its fixed isolated and muted Bass checks. The original and established two-pass models run on every artist. Hop-projected models participate when they pass the preceding transfer decision. The report lists the full panel and a prespecified subset with at least 20 dB mixture reconstruction SNR. Neither panel updates model parameters. The dataset stays local.

## Bounding isolated and muted Bass together

When Bass is isolated its reference equals the mixture. When Bass is muted its reference equals zero. The dual-bound model projects the proposed Bass waveform onto the intersection of two balls centred on these two references within each stereo 128-sample hop. Each radius comes from the original Bass model's distance to that centre. It tests each single-ball solution and, when both constraints are active, uses the nearest point on their common boundary. A float32 feasibility check also covers the final partial hop.

Run `python -m stemgenrt.dual_bound_bass` with the `fit`, `replay`, `score` or `report` stage, the registered plan and checksum, and an output directory. Both grid calibrations run on the GPU. The complete-song comparisons include the original, the established two-pass system and each matched single-ball control. Select `--panel development` or `--panel transfer` for scoring. The WAV renderer reads the plan and accepts `--arm strict` or `--arm relaxed`.

## Detecting isolated Bass before applying a projection

This router interpolates between established two-pass Bass and its strict mixture-centred projection. A causal detector uses the relative levels of original Bass, the original residual, Drums, Vocals and residual Other over 1, 16 and 128 physical output hops. It can respond to genuine Bass solos while passing mixed songs through the established model. The final gain uses a one-hop crossfade.

Use `python -m stemgenrt.solo_evidence_training` with `fit`, `replay`, `score` or `report`, the registered plan, its SHA-256 and an output directory. Sixteen training artists supply a shrinkage linear discriminant. Eight different artists set the operating points for that detector and a relative-level control. Both fits run on the GPU. Training contrasts isolated Bass with the original, quiet backing and muted Bass. Scoring supports `--panel development` and `--panel transfer` and reports detector activity alongside source separation. The public WAV renderer accepts `--arm ratio` or `--arm discriminant`.

## Repeating the solo-routing comparison across three catalogues

This evaluation revisits the curated commercial collection, the separately ranked commercial collection and the external MUSDB18-HQ/MoisesDB recordings. All three have earlier baseline results. It uses complete physical stereo recordings, including their existing solo and muted Bass checks. The unconditional strict projection and the established two-pass system run alongside each eligible router.

Run `python -m stemgenrt.solo_routing_catalogues` with `score` or `report`, `--plan`, `--sha256` and `--output`. For scoring, select `--panel curated`, `additional` or `external`. The registered models and source inputs are verified before scoring. Each commercial panel weights by observed artist counts. The external panel balances its two catalogues. Reports include per-artist paired intervals, active-reference counts, solo routing activity and criterion-level decisions.

## Spending earlier Bass error reductions on later hops

The causal budget model keeps a balance of earlier reductions in squared distance to the physical input. When the two-pass proposal is closer to the mixture than the original Bass, it earns credit. A later hop can use that credit to accept more of its proposed correction. If the available radius is exceeded, the model projects the proposal and checks float32 feasibility. The balance resets after 16 or 172 hops. Every prefix beginning at a reset retains an isolated-source error budget, including a final partial hop. These horizons describe past evidence. No future audio is used.

Run `python -m stemgenrt.causal_budget_training` with `fit`, `replay`, `score` or `report`, a registered plan and SHA-256, and an output directory. Both strength calibrations run only on CUDA. Whole-song and guard assessments use `--panel development` or `--panel transfer` and report how many additional proposals were accepted by using earlier credit. The public four-stem WAV renderer takes `--arm short` or `--arm half_second`.

### Task-trained Drums conditioning

The two-pass Bass path first estimates Bass and Drums from the mixture. A second pass of the same frozen Bass specialist receives the mixture with the estimated Drums removed. This experiment updates the native Drums complex-mask heads and waveform decoder. Both the Drums output and the signal subtracted before the second Bass pass use those updated weights.

Two matched CUDA Adam fits use 256 paired passages from 32 artists. The reference fit follows the recorded Drums. The cascade fit adds the gradient of the final Bass and residual Other errors through the frozen second Bass pass. Each step uses the ordinary mix and one of four physical guard views. Each arm keeps the original Bass and Vocals weights, blend, activity rule and streaming state topology.

Run the `fit`, `replay`, `score` and `report` stages of `python -m stemgenrt.task_trained_drums` with the registered plan, its SHA-256 and an output directory. Scoring takes `--panel development` or `--panel transfer`. The `export` stage accepts `--arm reference` or `--arm cascade` plus `--onnx FILE` and writes the full stateful four-output graph. The conditioned WAV renderer accepts either trained arm and an authenticated paired checkpoint. Recovery restores the Drums weights, both Adam states, the exact crop and guard cursor and the CUDA random state.

### Stereo symmetry of the complete cascade

Swapping the stereo channels or changing both channels' polarity gives four exact, self-inverse orientations of a stereo mixture. Each orientation runs through the existing two-pass cascade with independent state. After undoing the orientation of each output, a fitted scalar blends the ordinary prediction with the average of a two-member or four-member group. The renderer recomputes Other from the physical mixture after blending Drums, Bass and Vocals.

`python -m stemgenrt.stereo_symmetry_training` accepts `fit`, `replay`, `score` and `report` with the registered plan, SHA-256 and output directory. Each group fits one bounded coefficient on CUDA using ordinary recordings and isolated or muted source views. Evaluation uses complete songs from artists held out of the fit. The public WAV renderer accepts `--arm swap`, `--arm polarity` or `--arm group`.

`StereoSymmetrySession` in `stemgenrt.stereo_symmetry_cascade` runs the authenticated established second-pass ONNX graph and its interface with the selected group and fitted strength. Supply a [1, 2, 128] float32 hop and a valid count, then flush two zero hops after the last input. Reset transport state between recordings. All orientations share the same graph and weights and each keeps its own recurrent state. The paired groups perform two cascade evaluations per hop and the complete group performs four. Graph alignment is 256 samples.

### Reusing the existing Bass pass at opposite polarity

The polarity-reuse models keep one ordinary Bass estimate, one second Bass estimate, and the original Drums and Vocals outputs. The flipped-donor arm reverses the second input and restores its output polarity inside the established activity-weighted blend. The two reuse arms move the activity envelope to the amount of Drums removed before the second pass. Even when that envelope is zero, the second pass then measures the full mixture, enabling a polarity complement on exposed Bass.

Both ordinary-polarity controls and flipped arms fit the original Bass and residual Other objective on 24 artists. The CUDA fit and replay use the same real passages and closed-form bounded coefficients as the established model. Run `python -m stemgenrt.polarity_reuse_training` with `fit`, `replay`, `score`, `report` or `export`, the registered plan and its SHA-256, and the records directory. Scoring takes the named panel. Export accepts the fitted `--arm` and `--onnx` destination. The public conditioned WAV renderer accepts the same arm and authenticated checkpoint.

Every exported graph performs four specialist calls and aligns physical outputs by 256 samples. It carries both Bass states and flushes the last partial hop. The isolated and muted Bass quality comparisons use recordings held out of this calibration.

### Vocal removal before Bass re-separation

This experiment uses the existing Drums, Bass and Vocals predictions to build the second Bass input. It subtracts Drums and a fitted fraction of estimated Vocals. The two candidates use either the complete vocal waveform or its upper component above a causal 150 Hz low-pass estimate. The second call to the original Bass specialist then refines the full-song output. The published Drums and Vocals remain the first-pass estimates, and Other is the residual of the physical mixture.

The 24-artist CUDA calibration fits an output blend at each of five removal fractions and chooses the smallest normalized error within each candidate. The matched Drums-only and Vocals-only controls use the same passages and objective. The clean-vocal control serves as a diagnostic during scoring. The deployable model requires only the stereo mixture.

Run `python -m stemgenrt.vocal_cleared_training` with `fit`, `replay`, `score`, `report` or `export`, the plan, SHA-256 and output directory. The parent calibration and final selection each have a checkpoint. Pass the authenticated selection checkpoint to the conditioned WAV renderer. Streaming export supports both candidates and the reference-free controls. It carries vocal filter history when the upper-component removal fraction is positive. All practical arms have four specialist calls and a 256-sample graph alignment.

### Where the rejected Bass waveform goes

The two-pass Bass estimate can reject energy that the first Bass estimate included. With a fixed Drums output, that change goes into residual Other. This experiment calibrates a transfer between Drums and Other from the difference of the two Bass estimates. One candidate uses a single signed fraction. The second adds two waveform components predicted from the previous 16 physical hops of estimated Drums and Other. Each predicted component is limited to the rejected Bass energy on the current physical hop, including the last partial hop.

The CUDA fit uses 24 artists and source-labelled ordinary, isolated and muted views. Both bounded quadratic problems target Drums and Other. Bass and Vocals retain the established samples. The `fit`, `replay`, `score`, `report` and `export` stages of `python -m stemgenrt.rejected_bass_training` take the registered plan and SHA-256 and a records directory. Export takes `--arm constant` or `--arm projected` and `--onnx FILE`. The checked WAV renderer accepts the same arm. Both graphs use the four existing specialist calls. The projected arm adds two state tensors for the causal regression.

### Mining the residual Other waveform

The established cascade estimates Drums, Bass and Vocals and obtains Other by subtraction. A second group of the independent specialists receives this Other estimate as input. Each predicted source correction can add a missed signal or cancel an oversubtracted one. The raw arm uses those estimates directly. The odd arm averages the estimates obtained on the two opposite input polarities after undoing the sign. The clean-Other response is an offline diagnostic used to examine false attribution on genuine Other instruments.

The CUDA fit jointly calibrates three bounded gains per arm on 24 artists. It optimizes all four residual-coupled source errors and replays the saved fitting statistics. Run the `fit`, `replay`, `score` and `report` stages of `python -m stemgenrt.residual_mining_training` with the registered plan, SHA-256 and records directory. The conditioned WAV renderer accepts the fitted `raw` and `odd` arms.

`ResidualMiningSession` composes the authenticated established second-pass ONNX graph with the original independent specialist graph. Residual branches share the graph weights and keep separate state. Supply 128 stereo float32 samples per call and the valid count. After the last input, flush three zero hops. Graph alignment is 384 samples. The raw arm performs seven specialist evaluations per hop and the odd arm performs ten.

## Vocal recovery from residual Other

The residual-vocal-only experiment adds one evaluation of the existing Vocals
specialist on the established model's estimated Other. It adds the resulting
waveform to Vocals and recomputes Other from the original mixture. Drums and Bass
retain their original samples. The activity arm scales the correction using
the previous 16 hops of mixture and vocal power with a single-hop crossfade.

Run `python -m stemgenrt.residual_vocal_training` with stages `fit`, `replay`,
`score --panel development`, `score --panel transfer` and `report`. Supply
`--plan`, `--sha256` and `--output` for every stage. Each artist supplies eight
ordinary passages and two interventions each for isolated and muted Vocals.
The fit evaluates a 21-point grid on CUDA and maximizes equal-weight ordinary
Vocal and Other artist-mean improvement. The isolated and muted vocal means
must each reach −0.05 dB and their 10th percentiles must reach −0.50 dB. Corpus
means receive equal weight. The percentile interpolates between ordered artist
values at their cumulative probability midpoints, assigning equal total mass
to each corpus. A third control retains the frozen vocal gain from the earlier
three-source residual fit. All fits retain per-artist moments and replayable
gain curves.

`stemgenrt.drum_conditioned_render` supports the fitted and frozen arms.
`stemgenrt.residual_vocal.ResidualVocalSession` composes the two-pass graph with
the existing standalone Vocals ONNX partition. Supply the verified partition
record, original parent graph metadata and the matching two-pass graph. The
host uses five specialist evaluations per physical hop and returns all four
aligned stems after three 128-sample hops at 44.1 kHz. Flush the final partial
hop with three valid-zero callbacks and reset between unrelated recordings.

## Training a specialist on the missing vocal waveform

The residual vocal expert fine-tunes a separate copy of the native Vocals
complex mask heads on the established cascade's Other output. The original
three specialists and the two-pass Bass gain stay frozen. The trained copy
predicts a correction to the original vocal estimate. Its output uses the
fixed vocal coefficient from the earlier three-source residual calibration.

The training entry point is `python -m stemgenrt.residual_vocal_expert`.
Use `fit`, `replay`, `score --panel development`, `score --panel transfer`
and `report`, passing the registered `--plan`, `--sha256` and `--output`.
Each of the two matched arms takes 1,024 Adam updates on CUDA with learning
rate 0.0001. Each update uses an original stereo mix, a known vocal fader
change and a vocal solo or mute. Both arms minimize errors in Vocals and
physical Other. The fader-difference arm gives 25% weight to error on the
known change in vocal level between mixes. Store the scheduled source files,
crop offsets, fader gains, intervention labels, optimizer states and RNG.
The public schedule builder excludes assessment artist aliases, titles and
registered mixture digests and balances the two training corpora.

Use `export --arm reference --onnx PATH` or the `fader_difference` arm to
write a four-state expert and its metadata. The public WAV renderer uses the
original cascade and the chosen trained second vocal model. The corresponding
`ResidualExpertSession` composes both graphs with 384 samples of physical
alignment. It accepts 128-sample stereo hops, masks the final partial hop and
flushes with three zero-valid callbacks. No model weights or audio are bundled.

## Bounded residual vocal recovery

After the additional Vocals specialist runs on residual Other, both models
compare the proposed vocal waveform with the original Vocals on every
128-sample stereo hop. They bound vocal-output energy relative to the original
and squared distance to the physical mixture relative to the original. Both
bounds allow 0.05 dB. The ray model takes the longest admissible step along the
correction. The nearest-waveform model projects onto the intersection of the
two balls. Each method checks the rounded float32 samples and handles a
partial last hop using only its physical samples.

Use `python -m stemgenrt.bounded_residual_vocal_training` with stages `fit`,
`replay`, `score --panel development`, `score --panel transfer` and `report`.
Every stage takes `--plan`, `--sha256` and `--output`. The fit renders five
strengths per geometry on CUDA and chooses their equal-weight Vocal and Other
artist-mean improvement across two recording corpora. Scores retain the maximum
per-hop energy ratios, the original branch errors and a frozen unbounded control.
The WAV renderer accepts `along_correction` and `nearest_waveform`.
`BoundedVocalSession` composes the existing two-pass model and the standalone
vocal partition with the same host projections at 384 samples of alignment.

## Causal stereo Wiener refinement

The power-mask control estimates each source's share of the current frequency
bin from its two-channel spectral power. The stereo Wiener method uses the same
source powers and estimates a complex two-by-two covariance matrix from the
preceding 16 hops of each source. It shrinks each trace-normalized matrix 10%
toward equal channel power. The matrices distribute the observed stereo
mixture between sources, using both channel level and phase differences.

Both models use the established four specialist calls, a trailing 1,024-sample
analysis frame, and the last 128 samples of the inverse transform. They apply a
common fitted strength to the proposed Drums, Bass and Vocals changes. Each
named source is projected onto the two 0.05 dB solo/mute error bounds per hop.
Other is recomputed from the physical stereo input.

Use `python -m stemgenrt.stereo_wiener_training` with stages `fit`, `replay`,
`score --panel development`, `score --panel transfer` and `report`, supplying
`--plan`, `--sha256` and `--output` each time. The CUDA fit selects a global
strength per model by artist-balanced errors on four source outputs across two
training corpora. The held assessment includes paired full songs and six
source-specific solo and mute interventions. The public WAV renderer accepts
`power` and `spatial`. `StereoWienerSession` composes the authenticated two-pass
ONNX graph with the causal host filter at 256 samples of graph alignment.

## Invertible stereo bases

The mid/side model also separates orthonormal mid and side channels and maps
the estimates back to physical left and right. The rotation-pair model uses
two additional presentations rotated by +22.5 and −22.5 degrees and averages
their inverse-mapped estimates. Every presentation has its own complete
separator state. The canonical estimate anchors each source's admissible
0.05 dB solo and mute error bounds. A separate blend for Drums, Bass and
Vocals interpolates to the projected ensemble, and a final float32 projection
preserves those bounds. Other remains the exact physical mixture residual.

`python -m stemgenrt.rotated_basis_training` supports `fit`, `replay`,
`score --panel development`, `score --panel transfer` and `report`, with
`--plan`, `--sha256` and `--output` per stage. The CUDA fit compares 125
three-source gain tuples using artist-level error moments. It retains cross
terms between all three corrections when computing the corresponding Other
error. The held assessment renders the actual waveforms and includes the
previously fitted polarity pair for comparison. The public renderer accepts
`mid_side` or `rotation_pair`. `RotatedBasisSession` uses two or three copies
of the existing graph state at unchanged 256-sample graph alignment.

## Causal Drums and Bass exchange

The rhythm exchange head learns a stereo waveform to subtract from Drums and add to Bass. Its band-only control fits two signed gains per frequency band. The contextual head also observes the energy ratio, transients, octave support and real coherence of the two estimated sources. It uses 2,048 trailing physical samples and the previous eight power observations per bin. Both heads emit at the established 128-sample hop with the original 256-sample alignment. A common scale limits each source’s energy and squared distance to the mixture on every hop. Vocals pass through, and Other carries the physical residual.

Run `python -m stemgenrt.rhythm_exchange_training` with the stages `fit`, `replay`, `score --panel development`, `score --panel transfer` and `report`. Every stage uses the registered `--plan`, `--sha256` and `--output`. Fitting trains each head with 1,536 CUDA Adam updates on artist-disjoint stereo excerpts. The sampler, interventions, relative waveform objective, first-update checkpoint and exact second-update recovery ship in the training package.

For a real stereo file, `stemgenrt.drum_conditioned_render` accepts the fitted checkpoint, its digest and either `--arm band` or `--arm context`. The streaming equivalent is `RhythmExchangeSession` with the authenticated established ONNX graph and the corresponding head from `load_head`. Flush two hops at the end of a stream.

## Training the shared Bass recurrent model in the two-pass graph

Both experimental models keep one Bass specialist shared between the original mixture and the recording after subtracting the estimated Drums. The direct objective trains its first-pass output. The deployed objective differentiates the loss through both Bass calls and the causal activity-weighted blend. Both update the last local GRU, last global GRU and the complex mask decoder. The recording selection, polarity-reversed audio and isolated or muted Bass interventions are identical across the two fits.

`python -m stemgenrt.shared_bass_training` supports `fit`, `replay`, `score --panel development`, `score --panel transfer` and `report`, each with `--plan`, `--sha256` and `--output`. Each fit performs 2,048 CUDA Adam updates. The checkpoint carries both models, optimizer states, crop addresses and the source checksums. The recovery stage reproduces the second actual optimizer update.

Render with `stemgenrt.drum_conditioned_render` and either `--arm direct_objective` or `--arm deployed_objective`. To build a complete four-call ONNX graph and its interface metadata, run the training module's `export` stage with the same plan, output directory, arm and a new `--onnx` path. Each graph keeps the established 128-sample hop, 256-sample alignment and physical residual Other.

## Recombining recurrent and mask updates

The native Bass calibration starts from the shared two-pass specialist and the final checkpoint trained through the deployed blend. It scales the learned changes to the last local/global GRUs and to the complex mask heads. The tied model uses one scale for both sets of tensors. The separate model can choose each independently. Both preserve the original parameter count, four specialist calls, streaming states and 256-sample graph alignment.

`python -m stemgenrt.bass_interpolation_training` accepts stages `fit`, `replay`, `score --panel development`, `score --panel transfer` and `report`. Supply `--plan`, `--sha256` and `--output`. Calibration runs the real native separator for every candidate on CUDA. Its 96 passages lie in disjoint time intervals outside the upstream optimizer excerpts. The CUDA replay checks an actual passage, the complete fit surface, selected scales and native weight tensors.

Use `stemgenrt.drum_conditioned_render` with the plan, verified checkpoint and `--arm tied` or `--arm separate`. The training module's `export` stage writes a complete streaming graph and interface metadata using `--arm` and `--onnx`.

## Train the bounded residual Vocals expert

The established four specialist calls produce Drums, Bass, Vocals and residual Other. A fifth native Vocals specialist processes that Other waveform. Both matched training arms scale its proposed correction by the authenticated 0.7 coefficient and render the nearest admissible stereo vocal waveform per 128 samples. The waveform must satisfy the existing 0.05 dB bounds relative to both silence and the physical input. The final Other is the physical input minus the three estimates. The resulting streaming alignment is 384 samples.

The raw-objective arm learns on its proposed waveform. The projected-objective arm learns on the waveform listeners receive. Its forward pass uses the deployed float32 repair and its backward pass uses the continuous nearest-point derivative with frozen anchors. A singleton feasible set returns zero gradient. The two arms share the reference audio, optimizer schedule, starting checkpoint and 1,024 updates of the native vocal output masks. Each update uses the ordinary mix, one fader change and a vocal solo or mute. Known vocal and Other waveforms each carry half the loss. The frozen fifth caller provides a third, untrained comparator under the identical projection.

Use `python -m stemgenrt.projected_vocal_expert` with `fit`, `replay`, `score`, `report` or `export` and the registered plan and digest. Fitting and recovery require the registered CUDA device. The WAV renderer accepts `raw_objective` and `projected_objective`. The four-state expert ONNX graph feeds `ProjectedExpertSession` alongside the established graph. The host maintains independent recurrent states, aligns the physical input, flushes the partial tail and computes residual Other.

## Vocal-first fitting of the projected expert

Both native vocal callers start from the original frozen model and see exactly the same 1,024 training excerpts as the projected-objective study. Each uses the actual bounded stereo waveform, the registered 0.7 strength and the same CUDA Adam learning rate. The vocal-only arm minimizes the separate reference vocal error. In the vocal-tangent arm, Adam also follows only that vocal gradient. After each Adam step, the method moves in the part of the reference Other gradient orthogonal to the current vocal gradient. The auxiliary movement is capped at half the measured length of that Adam step and decreases with gradient alignment. This preserves the first-order vocal slope in real arithmetic. Training records the residual slope after float32 parameter rounding and the actual secondary descent.

Use `python -m stemgenrt.vocal_priority_training` with the same `fit`, `replay`, `score`, `report` and `export` stages as the projected expert. The renderer accepts `vocal_only` and `vocal_tangent`. Both use the four-state residual Vocals ONNX graph with `VocalPrioritySession`. Assessments render the frozen bounded caller and the preceding trained projected caller on the same recordings and interventions.

## Independent test of residual Other

The earlier native projected-objective caller gained Other on the 40 transfer artists and missed the original ordinary vocal target. The separate `stemgenrt.other_catalogue_replication` experiment fixes that exact model, its 0.7 strength and its training endpoint before measuring it on 295 different artists. The primary outcome is ordinary Other SDR. The established four-call cascade and the equally bounded frozen donor are required comparisons. The independently trained raw-objective caller measures the contribution of training through the playback projection.

All three catalogues report full-song and six named intervention scores, artist intervals and stratum estimates. The two commercial catalogues use natural artist weights. The independent multi-corpus catalogue weights each recording corpus equally. Confirmation requires an Other improvement over both registered baselines on every catalogue, a positive four-stem mean, the registered vocal noninferiority bounds and intervention safeguards.

## Select native vocal mask bands

Three native donors share every input, recurrent and hidden tensor. They differ only in the independent complex mask weights and biases. The candidates are the projected-objective expert, the vocal-only expert and the frozen caller. The calibration constructs actual native models by copying the complete output tensors of each band from one donor. The groups use FFT bins 0–15, 16–95 and 96–512, corresponding to boundaries at approximately 689 Hz and 4.13 kHz with 44.1 kHz audio. Every selected configuration deploys as one four-state residual vocal graph after the original four specialist calls.

The CUDA calibration compares three uniform donors against all 27 three-range combinations. Each candidate renders 96 excerpts from 24 artists. Every calibration interval, including warmup, is disjoint from both donor-training schedules. Both schedules share the same 1,024 addresses. Artist-weighted vocal and Other gains determine selection subject to ordinary and vocal solo/mute floors relative to the projected donor. The complete-song transfer comparison includes both selected models and all three original donors. The trained tensor checkpoint records the actual native head values and verifies their upstream identities.

Use `python -m stemgenrt.vocal_band_training` for calibration, deterministic recovery, scoring, reporting and native ONNX export. The WAV renderer accepts `one_donor` and `band_donors`. Both use `BandHeadSession` with the fixed 0.7 nearest bounded vocal correction.

## Calibrate how much bounded vocal correction reaches the output

The earlier projected Vocals expert improved Other across three catalogues and missed the vocal noninferiority criterion on the curated tracks. This follow-up freezes that native model and scales the difference between its already bounded output and the established vocal waveform. It compares a constant post-gain with a gain that depends on the vocal energy fraction over the most recent 16 stereo hops. The latter interpolates between knots at fractions 0, 0.5 and 1. One gain applies to every sample and both channels within a hop. The implementation rechecks both energy bounds after converting to float32, including on partial tails.

GPU calibration maximizes Other gain subject to ordinary vocal means by corpus, the pooled lower decile of artist vocal gains, and vocal solo and mute limits. The six excerpts per eligible calibration artist exclude the optimizer and earlier native band-selection intervals. Both models share the frozen fifth-call ONNX graph and its 384-sample alignment. The gain checkpoint and `ShrinkageSession` implement the calibrated host behavior. Use `python -m stemgenrt.vocal_shrinkage_training` for fitting, recovery, panel scoring, reporting and exporting the original donor graph. The WAV renderer accepts `constant` and `vocal_activity`.

### Catalogue confirmation of a post-projection gain

The conditional `stemgenrt.shrinkage_catalogues` assessment compares qualifying gain curves with the established four-call model, the unshrunk trained caller and the equally bounded frozen donor. The 295 recordings also appeared in the earlier Other-primary study. They are held out of all weight and gain fitting. The report applies the original Other and vocal noninferiority thresholds on each catalogue and includes the tenth percentile of artist vocal gains.

### Schedule the residual vocal expert alongside conditioned Bass

The parallel caller computes the vocal expert input from the original Drums, Bass and Vocals estimates. The conditioned Bass and projected-objective vocal ONNX sessions then accept independent inputs in the same callback. The host applies the calibrated 0.75 gain after the vocal projection and forms Other from the physical mixture, original Drums, refined Bass and corrected Vocals. It requires two hops of graph alignment at 44.1 kHz. The serial control feeds the refined Bass residual into the same trained vocal expert and requires three hops.

The native vocal weights come from the 1,024-update CUDA objective in `stemgenrt.projected_vocal_expert`. The gain comes from `stemgenrt.vocal_shrinkage_training`. Both schedules reuse the recorded checkpoint. Run `python -m stemgenrt.parallel_vocal_evaluation` with its registered plan for the matched complete-song screen. `stemgenrt.drum_conditioned_render` renders either schedule from a stereo WAV. For host replay, open `ParallelSession.from_plan(plan_path, plan_sha256)` as a context manager, pass 128-sample FP32 stereo hops to `step(chunk, valid)`, and finish with two zero hops of count zero. Discard the first two emitted hops and trim the padded tail to the original frame count.

The preregistered catalogue follow-up in `stemgenrt.parallel_vocal_catalogues` evaluates the identical serial and parallel weights on complete songs and six solo/mute interventions. It requires a passing held-artist comparison and verified 256-sample streaming alignment. Results include corpus-aware paired intervals against the serial schedule and the established separator.

### Prospective commercial vocal evaluation

The fixed serial 0.75 caller can be assessed on a separate group of previously unused vocal-rich commercial artists. `stemgenrt.prospective_commercial_artists` ranks inventory UUIDs by a frozen seed, excludes prior artists, songs, ISRCs, source hashes and acoustic fingerprints, then decodes the original five-stream stereo ALAC containers to verify aligned sample counts. The selection uses the inventory's existing activity group. It never reads separator scores. `stemgenrt.prospective_vocal_catalogue` evaluates both trained gains, the frozen bounded expert, and the established caller on the complete recordings and six source interventions. The predeclared primary comparison uses the 0.75 gain, with at least 48 vocal-eligible artists required. Media and artist inventories stay local.

### Native worker replay of the trained vocal expert

The C++ host in `examples/native_independent/conditioned_workers.cpp` runs the three initial estimates in parallel. It can run the two conditioned workers on the same callback (`vocal_parallel`), or launch them on the next callback alongside the next set of initial estimates (`vocal_pipeline`). The serial residual control waits for the refined Bass estimate before invoking the vocal expert. All schedules use its native trained ONNX graph, the two hopwise vocal distance bounds, and the calibrated 0.75 post-projection gain.

`stemgenrt.native_vocal_workers` builds the host, checks its physical output against the corresponding Python/ONNX sessions, and records callback completion at 128, 256, and 512 samples. The benchmark reports graph alignment and callback deadlines separately. The measured runtime applies to the recorded host, CPU affinity, and ONNX Runtime build.

### Continue the vocal head on the parallel residual

`python -m stemgenrt.parallel_vocal_regret` trains two copies of the projected vocal mask head on 1,024 new, disjoint CUDA excerpts. Each head starts with the same trained checkpoint and fresh Adam moments. The separate first-pass vocal specialist, Drums, conditioned Bass and the calibrated 0.75 post-gain are frozen. Both losses compare actual deployed vocal and residual Other errors to the original parallel caller on sixteen 4,096-sample windows. One averages log error ratios. The other also weights the four windows where the worse of the two targets has the largest relative error. The loss limits ratios on quiet references using a registered mixture-dependent floor.

Use the `fit` and `replay` stages for checkpointing and exact second-step recovery. The `score` and `report` stages run complete-song comparisons. The `export` stage emits either trained vocal graph. `streaming_session` checks the plan, checkpoint, graph hashes and original projected donor before opening the same two-stage host. `stemgenrt.drum_conditioned_render` renders the learned early schedule from a stereo recording.

The conditional confirmation in `stemgenrt.parallel_regret_catalogues` uses each continuation that passes the 40-artist comparison. It evaluates complete songs and six source interventions on the prospective 96 commercial vocal artists and on the three earlier catalogues. It reports paired uncertainty against the original parallel, serial and established callers.

### Calibrate the stereo vocal correction

The parallel vocal expert produces a bounded correction on each 128-sample hop. The stereo calibration gives separate gains to its mid and side components. A second projection enforces the isolated-vocal and muted-vocal limits on the emitted stereo waveform. The tied control uses one gain for both components. Both models use the same trained donor and five calls as the fixed 0.75 caller.

The `fit` stage of `python -m stemgenrt.stereo_vocal_gain_training` evaluates all 81 pairs on CUDA using six disjoint excerpts per training artist. It selects a pair and a tied control using equal-corpus Other improvement subject to vocal and intervention constraints. The `replay` stage checks the first physical render and recovers both selected gains. Use `score` and `report` for full-song comparisons. `stemgenrt.drum_conditioned_render` accepts the resulting `stereo.pt` and either fitted arm. `StereoGainSession.from_calibration` runs the same gains and checks the original ONNX graphs for two-hop streaming.

### Use a partial voice guide in the residual vocal expert

The guide experiment reuses the native projected-objective vocal checkpoint and its original training recipe. Both callers add half the first-pass Vocals estimate to the early residual input. `direct_guide` subtracts that physical guide from the specialist's answer. `guide_response` sends the guide alone through the same trained specialist with separate recurrent state and subtracts its response. Conditioned Bass and both guide calls can consume the first-stage outputs concurrently. All branches start at sample zero. The original vocal bounds, projection strength and calibrated 0.75 output gain apply to both callers.

Use the `prepare`, `score` and `report` stages of `python -m stemgenrt.vocal_guide_evaluation` to reproduce the frozen-model comparison on CUDA. `prepare` binds the original trained checkpoints, gains and native graphs. The evaluation keeps a common unguided caller on every song and intervention. `stemgenrt.drum_conditioned_render` takes the original shrinkage checkpoint and either guide arm. `GuidedSession.from_caller` opens the reference-free two-hop native stream.

### Train the residual vocal expert across different accompaniments

`python -m stemgenrt.accompaniment_invariant_vocals` continues the final local and global recurrent layers and the complex mask heads of the projected vocal donor. Its first-stage peers, conditioned Bass, two-bound projection and calibrated gain stay fixed. Each original singer appears a second time with another training artist's backing. Both examples share the exact vocal waveform after peak limiting. The third view contains isolated vocals or muted vocals. Background level matching uses the unscored warmup. Each of the 1,024 training excerpts supplies one vocal and one background per pass through the schedule.

Both arms update the same native parameters with fresh CUDA Adam moments. The remix-supervised arm minimizes actual vocal and residual Other error ratios over local windows. The accompaniment-invariant arm also penalizes disagreement in the two vocal estimates. The playback forward uses evaluation-mode weights. Backpropagation reserves the state of the dropout-free GRUs and differentiates the bounded waveform. `fit` and `replay` train and verify checkpoint recovery, `score` and `report` compare full recordings, and `export` emits the selected native donor. The public WAV renderer and the two-hop streaming session accept either trained arm. The second backing is needed only during training.

The conditional confirmation in `stemgenrt.accompaniment_remix_catalogues` scores qualifying trained donors across 96 separately selected vocal-rich artists and the previous 295 artists. The remix-supervised model is included whenever its matched consistency model qualifies. Each full-song comparison includes six intervention types and uses 20,000 paired artist bootstrap samples.

### Continue the remix-supervised vocal donor

`stemgenrt.continued_accompaniment_vocals` initializes each native model from the complete remix-supervised recurrent and mask checkpoint. The natural control repeats the original recording as its second training view. The remix arm replaces the backing with another artist's recording and retains the singer's waveform. Training selects 480 previously unused excerpts, visits all of them twice and visits a balanced 64 a third time. A singer crop receives a different partner crop on every visit. Both arms update the same last local and global recurrent layers and complex mask heads with fresh CUDA Adam moments at 1e-5.

The `fit` and `replay` stages save and reproduce optimizer state and actual sample pairings. `score` and `report` compare both continuations with their trained starting model and the original 0.75 caller on complete recordings. `export` emits each donor for the same two-hop native streaming host. The waveform renderer accepts either arm and the matching paired checkpoint.

The conditional replication in `stemgenrt.continued_remix_catalogues` compares each transfer-qualified continuation with its trained starting donor and the original fixed 0.75 caller on all four catalogue groups. If new background pairings qualify, it includes the matched natural-only continuation and reports their direct comparison. All 391 source identities and earlier control scores are authenticated.

### Test a fixed midpoint of the trained recurrent vocal update

`stemgenrt.prospective_remix_interpolation` compares three five-call native separators on a newly ranked group of commercial artists. The original and full donors are the initial projected specialist and the remix-supervised specialist. CUDA computes their single 50% midpoint in the last local and global recurrent layers and the complex mask heads. The implementation checks that all other donor tensors match exactly, interpolates in double precision and stores the emitted FP32 weights. It retains both donors' training and export code and requires their authenticated checkpoints.

`prepare` constructs the fixed checkpoint and `replay` regenerates every interpolated tensor on CUDA. `score` and `report` evaluate full songs and six interventions and provide paired comparisons within the lower and higher reference-vocal-level halves. The artist list is frozen before scoring. The split uses aligned reference samples and breaks median ties by inventory UUID. `export` emits each native vocal graph for the same two-hop streaming host. The public WAV renderer accepts all three arms.

## Layer-specific remix training

The `remix-vocal-layer-training-v1` recipe repeats the original 1,024 cross-artist remix addresses from the projected donor with the same seed and supervised playback loss. The `recurrent_only` arm learns the final local and global GRUs. The `mask_only` arm learns the complex mask readout. Both run Adam on the registered CUDA device. The complementary weights receive zero gradients before clipping and start with fresh, zero-decay Adam state. Loading the resulting checkpoint checks that these weights exactly match the donor and both complementary Adam moments are zero.

Run `python -m stemgenrt.remix_vocal_layer_training` with stages `fit`, `replay`, `score`, `report` and `export`, supplying `--plan`, `--sha256` and `--output`. Scoring takes `--panel development` or `--panel transfer`. Export takes `--arm recurrent_only` or `--arm mask_only` and `--onnx`. The report checks all training waveforms and original-model activations against the archived joint fit. Public WAV rendering accepts both arm names through `stemgenrt.drum_conditioned_render`. The deployed separator uses five native model calls with 256 samples of alignment.

## Independent layer-specific catalogue comparison

The `layer-remix-catalogues-v1` evaluation follows the layer-specific training screen. The primary panel has 128 separate artists split by reference vocal level. The other four panels contain 391 artists. Each qualifying model shares the original five-call schedule. The comparison includes both the original parallel donor and the jointly trained remix donor on each recording.

Use `python -m stemgenrt.layer_remix_catalogues score` with the registered `--plan`, `--sha256`, `--output` and one of `--panel reference_level`, `prospective`, `curated`, `additional` or `external`. Run `report` after completing all panels. Each result includes paired artist intervals, source-specific deltas and the six solo and mute interventions.

## Commercial remix domain training

The `commercial-remix-domain-training-v1` recipe starts two arms at the same jointly trained vocal donor. It replays the studio continuation on `studio_replay`. The `commercial_mix` arm replaces half of those 1,024 updates with different-artist remixes from 32 commercial training recordings, balancing both studio source corpora and vocal solo/mute guards. Each commercial singer and backing excerpt comes from the original stereo mixture, Vocal and Other streams of a locally supplied Native Instruments stem container. The registered training loader verifies each container and keeps only its eight training excerpts in memory. The first 64 eligible artists in a separate deterministic ranking are held for evaluation, and the following 32 supply training audio. Enrollment excludes earlier training, evaluation and reserved artists and audio fingerprints. Use the public prospective artist selector with a quota of 96 and reference levels enabled, then pass its ranked songs to `commercial_remix_domain_training.split_artists`.

Run `python -m stemgenrt.commercial_remix_domain_training` with `--plan`, `--sha256` and `--output`. Use stages `fit`, `replay`, `score`, `report` and `export`. Score three panels with `--panel development`, `--panel transfer` and `--panel commercial`. Export accepts `--arm studio_replay` or `--arm commercial_mix` and `--onnx`. The studio control must reproduce the archived final weights and all 1,024 physical inputs, activations and updates. Both variants use the original five model calls and 256-sample alignment. Training and recovery require the registered GPU.

## Confirmation of commercial remix training

The `commercial-domain-catalogues-v1` assessment follows qualification on the separately reserved 64 commercial artists and the studio guard panel. It compares the commercial training arm, exact studio replay, jointly trained incumbent and original parallel model on five artist panels. These contain 519 artists outside the commercial training and first evaluation split.

Run `python -m stemgenrt.commercial_domain_catalogues score` with the registered plan, SHA-256, output directory and each of the five panel names used by the layer-specific catalogue evaluation. The `report` stage verifies native bounds and frozen outputs and calculates the paired commercial replication and external studio criteria.

## Vocal recurrent and mask parameter transplants

The `factorial-vocal-transplant-v1` experiment crosses the final vocal GRUs from the recurrent-only and jointly trained checkpoints with the original and jointly trained masks. Its two new models, `recurrent_with_joint_mask` and `joint_with_original_mask`, share the original five-call architecture. The endpoints are available as `recurrent_only`, `joint` and `original`. The public training recipes for their source weights are `stemgenrt.remix_vocal_layer_training` and `stemgenrt.accompaniment_invariant_vocals`.

Run `python -m stemgenrt.factorial_vocal_transplant` with the registered `--plan`, `--sha256` and `--output`. The `prepare` and `replay` stages assemble the specified weights on CUDA and require their exact reconstruction. The `score` and `report` stages compare the five models on 64 commercial artists. The report measures the paired interaction between recurrent and mask choices on each artist. Export takes `--arm` and `--onnx`, and the public WAV renderer accepts the same five names.

## Studio and commercial vocal gradient constraints

The `dual-domain-vocal-guard-v1` training recipe applies two vocal-error constraints during the 512 commercial replacements in the matched 1,024-update remix schedule. Before each commercial update it computes the vocal loss gradients on the natural commercial and the corresponding natural studio mixture. The `commercial_replay` arm takes the ordinary Adam update. The `dual_vocal_guard` arm projects that update onto the intersection of the two first-order descent half-spaces on CUDA. It checks the actual FP32 parameter displacement after rounding. The reported slopes measure the local linear prediction for the two training mixtures. Whole-song evaluation measures what transferred.

Run `python -m stemgenrt.dual_domain_vocal_guard` using the usual `--plan`, `--sha256` and `--output`. Use `fit`, `replay`, `score`, `report` and `export`. The scoring panels are `development`, `transfer`, `commercial` (64 artists), and `reference_level` (128 artists). The final report checks all nominal control updates and the original mixed-domain endpoint and reports how often the guard changed a step. Both exported models retain the same five native calls, trained architecture and 256-sample alignment.

## Testing the vocal guard on four additional catalogues

The `vocal-guard-catalogues-v1` study evaluates the two fixed endpoints from `stemgenrt.dual_domain_vocal_guard` after the guarded endpoint qualifies on the independent commercial artists and studio transfer set. The four panels cover 96, 186, 56 and 53 further artists. They compare the guarded update with ordinary commercial training, the joint-remix donor and the original parallel model.

Run `python -m stemgenrt.vocal_guard_catalogues score` with `--plan`, `--sha256`, `--output` and each of `--panel prospective`, `curated`, `additional` and `external`. The `report` stage checks the vocal gain over ordinary commercial training, the curated vocal floor and replication across catalogues.

## A shared target for vocal and residual Other errors

`stemgenrt.balanced_residual_vocal_target` trains on a waveform target derived from the exact residual relation. The labeled vocal waveform gives the desired vocal output. Subtracting the estimated Drums, estimated Bass and labeled Other from the mixture gives the vocal output that would recover Other exactly. In each 4,096-sample stereo window the frozen joint-remix output defines one error radius for each of these two references.

The candidate targets the point between those reference waveforms that minimizes the larger fractional error. If the radii are `rv` and `ro`, the point lies the fraction `rv / (rv + ro)` of the way from the vocal reference to the Other-implied vocal. A perfect reference stays exact. The two fits share their audio, optimizer and 1,024 CUDA updates. `commercial_replay` takes the ordinary objective and must reproduce the earlier mixed-domain model. `balanced_target` uses the distance to the shared target. The training references are used only during fitting.

Use the `fit`, `replay`, `score`, `report` and `export` stages with the registered `--plan`, `--sha256` and `--output`. The 128-artist reference-level and 64-artist commercial panels complement studio development and transfer. Native export and WAV rendering retain the existing five model calls and 256-sample alignment.


### Catalogue confirmation of the balanced waveform target

Run `python -m stemgenrt.balanced_target_catalogues` for the conditional four-catalogue comparison of `balanced_target` with `commercial_replay`, the joint-remix donor and the original parallel model. It uses the same 391 artists, full-song and intervention scoring, bootstrap seed and acceptance thresholds as the preceding vocal-guard catalogue protocol. The 19 artists reserved for a subsequent independent assessment remain outside these four groups.

## Exchange studio and commercial accompaniment

`stemgenrt.cross_domain_backing_exchange` tests whether changing the recording domain of the backing improves vocal separation. The `within_domain` and `cross_domain` arms train from the same joint-remix checkpoint on the same 1,024 singer crops. Commercial and studio schedule positions are paired reciprocally within each vocal-solo or vocal-absent group. Each backing crop appears the same number of times in each fit. One common peak limiter keeps the natural views, the solo/mute views and all vocal targets bit-identical. The within-domain control can receive a different peak scale from the earlier commercial study. The report includes the archived commercial model as a further reference.

Run `python -m stemgenrt.cross_domain_backing_exchange` with the registered `--plan`, `--sha256` and `--output`. The stages are `fit`, `replay`, `score`, `report` and `export`. Scoring uses the 128-artist reference-level set, the 64-artist commercial set and both studio sets. Each trained vocal model has the existing five-call, 256-sample deployment path.


### Catalogue confirmation of cross-domain accompaniment

`python -m stemgenrt.cross_backing_catalogues` evaluates a qualifying backing exchange on the four fixed panels of 96, 186, 56 and 53 artists. It scores the cross-domain and matched within-domain models alongside the original parallel separator, the joint-remix donor and the archived commercial model. The `score` and `report` stages use the same panels and acceptance thresholds as the preceding balanced-target catalogue protocol.

### Reflected vocal objective update

`stemgenrt.reflected_vocal_update` assembles two native vocal experts from the joint-remix model and two matched mixed-domain fits. The ordinary fit and the balanced waveform-target fit both start from the joint model and see the same 1,024 crops. The balanced objective and its training, optimizer recovery and export are in `stemgenrt.balanced_residual_vocal_target`.

In `prepare`, the registered GPU forms two FP64 displacements across the last local and global vocal GRUs and their mask heads. The primary expert subtracts the balanced-minus-ordinary displacement from the ordinary weights. The descriptive control removes the positive projection of the ordinary-minus-joint displacement along that direction. A zero-length direction gives a zero coefficient. Both experts round once to native FP32 and preserve the frozen weight families. The checkpoint records the fitted source identities, squared-displacement geometry through the norms and inner product, coefficients and hashes. The `replay` stage repeats assembly on the GPU.

Run `score` with each of `--panel development`, `--panel transfer` and `--panel prospective`, then run `report`. Each stage takes the registered `--plan`, `--sha256` and `--output` directory. Scores cover the complete recordings and physical solo/mute interventions on the 14 development, 40 studio transfer and 96 commercial artists. The latter catalogue was previously assessed with the joint-remix model. Only the fixed reflection is eligible for selection. The untouched confirmation artists are outside this comparison.

The `export` stage takes `--arm` and `--onnx`. Choices are `joint`, `ordinary`, `balanced`, `reflected` and `orthogonal`. The fifth-call vocal graph works with the frozen first stage, second-pass Bass, 256-sample alignment and exact residual Other. The module's `streaming_session` accepts the graph and checkpoint hashes. The reference `stemgenrt.drum_conditioned_render` command also accepts the plan, `reflected.pt` and any of the five arms.

### Reproduce ONNX and CUDA vocal projection at the rounding boundary

A projection onto the two per-hop vocal energy bounds can satisfy both constraints in double precision and fail after conversion to FP32. With `refine_vocal_roundoff` enabled in a training plan, a hop that exhausts the existing one-ULP and inward corrections searches the segment from the feasible vocal anchor toward the continuous projection for 18 iterations. Every accepted FP32 waveform meets both original limits. The training forward uses this repair and differentiates the continuous projection. The joint-remix and balanced-target scoring and WAV renderers read the same plan field. The reference-free five-call ONNX sessions also accept the explicit `refine_roundoff=True` keyword with existing weights.

Run `python -m stemgenrt.vocal_projection_roundoff score` and `report` with the registered `--plan`, `--sha256` and `--output` directory. Scoring compares both projection methods for the two frozen models on complete locked excerpts. Each result records sample and hop disagreements at the original tolerances, exact residual Other, reset behavior and single-frame impulse alignment. The numerical comparison performs zero optimizer updates.

The optional `stemgenrt.reflected_vocal_catalogues` follow-up uses the qualified fixed reflection on 186 curated commercial, 56 additional commercial and 53 external artists. These 295 artists are separate from the initial 96 commercial artists. Use `score --panel curated`, `score --panel additional`, `score --panel external` and `report` with the follow-up plan. Each recording is compared with the original parallel model, the trained joint-remix model and the matched mixed-domain model. Both commercial catalogues must independently show a positive lower 95% bound on the four-stem gain against joint remix.

### Reference-only vocal correction diagnostic

`stemgenrt.vocal_consensus_oracle` uses fresh natural excerpts from the original training artists to measure whether two existing models offer a waveform correction that helps both Vocals and Other. The sources are the trained joint-remix vocal expert and the matched balanced-target expert. The original artists and previous training and calibration intervals are authenticated before selecting two disjoint excerpts per eligible artist. Every scored sample lies outside the entire earlier excerpts. The input-only warm-up can use earlier audio.

Starting at the joint output, the diagnostic moves along the balanced-minus-joint output in each 4,096-sample stereo window. It stops at whichever of the two reference squared-error minima comes first, clamps to the segment and returns zero when either reference points the other way. The Other reference is expressed as the mixture minus the fixed instruments and true Other. This requires the original reference stems during training diagnostics.

Run `score`, `replay` and `report` with the registered `--plan`, `--sha256` and `--output`. The first two stages use the designated GPU. Both native endpoints share the first stage and retain their two-hop alignment. The report records the exact CUDA reconstruction, per-window errors and per-artist gains over the joint-remix model. It decides whether a separate single-expert distillation experiment is warranted. The diagnostic performs zero optimizer updates.

### Bounded recurrent blocks for vocal training and evaluation

Set `vocal_stream_block_samples` to 32768 in a new five-call vocal training plan to process up to 256 hops per separator call. Drums, both Bass passes, the vocal anchor and the trainable residual expert all carry their state across blocks. The student primes its state without gradients and keeps the full backward path across scored blocks. Plans without the field preserve their original call sizes. The ONNX host consumes one 128-sample hop and emits the corresponding physical sample after 256 samples.

The numerical comparison uses the two frozen experts, the original absolute tolerance of 0.00002 and relative tolerance of 0.0002, and the opt-in `refine_vocal_roundoff` projection. Run `python -m stemgenrt.vocal_projection_roundoff score` and then `report` with the registered plan, its SHA-256 and the record directory. The report requires all four stems from both refined models to pass on all 25 excerpts. It records the original projection separately and preserves the hashes of every native waveform on the 13 previously measured recordings. Separation quality requires a distinct evaluation against isolated stems.

### Frequency-resolved vocal reference targets

The training-only frequency diagnostic starts at the common scalar correction of two frozen vocal experts. Every 4096-sample stereo window has four disjoint real Fourier bands, with edges at 180, 700 and 2800 Hz. In each band the reference puts a lower and upper bound on the jointly helpful coefficient. Clipping the scalar into that interval keeps the correction when both references accept it. Parseval's identity supplies an independent check of both time-domain errors. The four-stem estimates used to form the target come from the bounded recurrent CUDA forward and the refined vocal projection.

Run `python -m stemgenrt.frequency_resolved_vocal_consensus` with `score`, `replay` and `report`, the plan, its SHA-256 and the record directory. Training artists are pooled separately for studio and commercial music, with two fresh physical excerpts per artist. Both corpora must pass the absolute and incremental gains over the scalar target before fitting a reference-free student.

### Train a vocal student on reference-supported corrections

`python -m stemgenrt.vocal_consensus_distillation` trains two native vocal experts after the reference-only diagnostic qualifies. The two teachers are frozen joint-remix and balanced-target models. For each natural mix, remix and solo or mute intervention, the window teacher moves toward the balanced model by the fraction supported by both reference stems. The control uses one fraction for the entire excerpt and gives the target the same total squared displacement. Both students see the same 1,024 updates on the registered GPU. The scored training portions avoid earlier training, calibration and diagnostic excerpts.

Run `fit`, `replay`, `score --panel` with each of `development`, `transfer`, `commercial` and `reference_level`, and `report` with the registered `--plan`, `--sha256` and `--output`. The checkpoint stores both students, Adam recovery state, physical crop addresses, target hashes and per-view movement energies. Use `export --arm window_teacher --onnx` or `export --arm uniform_teacher --onnx` with an output graph path. Each exported student uses five native calls and aligns its outputs at 256 samples. The reference stems are used only during training and evaluation.

### Frequency-guided single-expert training

Two students start from the joint-remix vocal expert and receive identical natural, remix and vocal-solo or mute waveforms. The reference teacher changes four frequency ranges per 4096-sample stereo window. The control uses a broadband correction whose squared movement matches the reference teacher within each window. This preserves the timing and magnitude of supervision. Only its frequency distribution differs. The exported student uses the existing five calls and carries no Fourier teacher at inference.

A registered run uses 512 paired CUDA Adam steps at a learning rate of 0.00001 across three training corpora. The previous two oracle panels and all historical training and calibration intervals are excluded from scored training audio. The `stemgenrt.frequency_vocal_distillation` module exposes fit, replay, score, report and export stages. Both students are scored against the joint and balanced endpoints using one shared bounded CUDA reference, with identical physical Drums and Bass across student arms.

### Harmonic matching of training accompaniments

The harmonic-backing experiment holds every singer and backing exposure fixed within corpus and exposure epoch. The baseline remixes randomly pair different artists. The comparison uses a twelve-class energy profile of the isolated vocal and the accompaniment to select similar pitches. Paired GPU swaps preserve every marginal count and stop when no permitted swap raises total affinity or after twice the number of crops. Both arms use the same vocal targets, natural examples, solo/mute examples, joint-remix initialization and supervised objective.

The `stemgenrt.harmonic_backing_exchange` entry point supports fit, replay, score, report and export. It computes physical pitch features on CUDA, saves every swap and both affinities, and re-creates the assignment before replaying the second optimizer update. The exported separator retains the five recurrent calls.

### Offline separation at reciprocal playback rates

`stemgenrt.rate_shift_ensemble.offline_views` accepts a stereo float32 mixture and a reset four-stem separator. At the two rational rates 16/15 and 15/16, it separates the waveform, subtracts the resampled dry estimates, and maps the remaining difference back to the original sample grid. Each difference carries weight 0.25. This preserves the dry high frequencies when the separator reproduces the same signal at either rate. A comparison mode instead shifts the input origin by 43 and 85 samples. Both methods derive Other from the original physical mixture and the final three stems. Each offline mode runs the original five-call system three times.

`python -m stemgenrt.rate_shift_screen` accepts `score`, `replay` and `report` with the registered `--plan`, `--sha256` and `--output`. The pilot uses the frozen joint-remix weights and their original training pipeline. It scores 31,744 previously unused samples per excerpt after 120,832 samples of context. Context may overlap earlier work. Commercial artists and the pooled MUSDB18-HQ and MoisesDB studio artists are assessed separately. It runs on CUDA with the bounded recurrent call size and refined vocal projection. Comparisons cover all four stems on natural mixtures and leakage under vocal solo and mute. Qualification selects one fixed recipe for a separate evaluation on held-out complete songs.

### Whole-song confirmation of an offline ensemble

The conditional `stemgenrt.offline_ensemble_full_songs` assessment renders one selected offline method and the original generalist on 40 studio, 64 commercial and 53 external artists. The experiment uses frozen weights. Whole songs and the six named solo and mute interventions retain their physical sample alignment. The studio and external panels weight recording corpora equally. The commercial panel weights artists equally. The 19 artists reserved for independent vocal confirmation stay outside this assessment.

Run `score --panel studio`, `score --panel commercial`, `score --panel external` and then `report`, each with the registered `--plan`, `--sha256` and `--output`. The CUDA scorer retains waveform hashes and paired per-stem errors for every natural song and every intervention. The registered artist-level bootstrap and eligibility rules determine whether the extra offline processing generalizes.

### Distilling an offline vocal ensemble into the existing streaming model

The offset-vocal student learns the joint-remix model's vocal average over original sample origins 0, 43 and 85. The matched student learns the same teacher on its original sample grid. Both see identical natural, cross-artist remix and solo/mute audio. Their objectives put 75% weight on normalized teacher waveform error and 25% on physical Vocals and residual Other supervision. Only the final local recurrent layer, final global recurrent layer and mask heads in the fifth vocal specialist receive optimizer updates.

`python -m stemgenrt.offset_vocal_distillation` provides `fit`, `replay`, `score --panel development`, `score --panel transfer`, `score --panel reference_level`, `score --panel commercial`, `report` and `export`. Each command uses the registered plan, SHA-256 and records directory. The two arms receive 512 GPU updates each and replay the second update from the saved first checkpoint. The plan ties the student to the physically verified offline teacher. Evaluation and streaming export retain the original five native calls, exact residual Other and 256-sample alignment.


## Sample-origin ensemble weighting

The released offline generalist uses three aligned renders at offsets 0, 43 and 85 samples. The training-only sample-origin screen keeps the same trained graphs and compares the released weights with equal thirds and finite-window inverse-variance weights. The adaptive rule estimates each replica's error power from pairwise stereo waveform differences over 2,048 samples per stem. It updates the weights every 512 samples and interpolates between updates. Both approaches derive Other from the physical input and the three estimated instruments.

The `stemgenrt.sample_origin_screen` module provides the registered GPU score, exact replay and artist-level report. `stemgenrt.sample_origin_consensus.separated_views` runs the same three passes with a mixture-only separator. The playback entry point accepts the authenticated ensemble method from a qualified model bundle.


## Reachable vocal target under the native fifth-call bounds

The `stemgenrt.native_vocal_reachability` training-only diagnostic uses the verified 0/43/85-sample ensemble to construct an ideal raw vocal correction. It divides the difference from the frozen first-stage vocal by the native gain and shrinkage, then runs that correction through the actual two-ball projection and float32 output path. Drums and Bass stay fixed in all comparisons. The score and replay stages require the registered GPU. The artist report measures how much teacher displacement survives the native constraints, along with physical vocal, residual Other and intervention errors. The ideal correction requires the offline teacher and is used only to assess possible student supervision.

### Testing the vocal target with fixed rhythm stems

Given the original single-pass Drums and Bass, the vocal waveform that minimizes the combined squared distance to the offline Vocals and Other is the offline vocal plus half the change in summed Drums and Bass. The training diagnostic compares that target with a vocal-only target on identical audio. Both pass through the existing fifth call's projection and shrinkage. Only the three-pass teacher and the original separation enter the target calculation.

Run `python -m stemgenrt.rhythm_compensated_vocal_target` in `score`, `replay` and `report` order with the registered `--plan`, `--sha256` and `--output`. Acoustic measurement and replay use the registered CUDA device. The report gives each artist equal weight within each domain and preserves the vocal solo and mute results. This diagnostic makes zero optimizer updates and requires the offline teacher.

### Comparing two and three sample origins

The two-pass separator averages the original prediction with one prediction on audio preceded by 64 zero samples. It removes the lead, averages Drums, Bass and Vocals, and derives Other from the dry mixture. Use `stemgenrt.half_hop_ensemble.views(wave, separate, compare_released=False)` to run exactly two model calls. The optional comparison also renders the established 43- and 85-sample origins and shares the original prediction.

The GPU study runs `python -m stemgenrt.half_hop_screen` with `score`, `replay` and `report` and the registered plan, digest and output directory. It scores natural audio, isolated vocals and muted vocals, then gives each artist equal weight. It measures the paired excess over 70% of the three-pass gain and reports the two-excerpt subset separately. The pilot uses frozen weights and makes no optimizer updates.

### Causal sample-phase FIR distillation

The matched FIRs use the stereo mixture and three original stem estimates, sharing coefficients between left and right. The control has 35 causal taps. The periodic filter uses lags 0, 1, 2, 4 and 8 with a constant plus three sine and cosine pairs over the 128-sample hop. Each bank has 420 learned numbers across Drums, Bass and Vocals. Other closes the dry mixture. No additional neural pass is needed during playback.

Fit with `python -m stemgenrt.sample_phase_fir_training fit` and the registered `--plan`, `--sha256` and `--output`. Every sufficient statistic and both ridge solves are computed on the registered GPU. The atomic checkpoint resumes at the last completed artist. Run `replay` to reproduce every training statistic and coefficient, followed by `score` and `report`. The fit blends the three-pass teacher with physical stem supervision and gives training artists equal weight within each domain.

The fitted `endpoint.json` contains both banks. For research playback, `python -m stemgenrt.sample_phase_fir_playback` accepts the endpoint and its digest, the plan digest, a verified offline bundle manifest and its digest, the arm, the input audio and the output directory. The FIR supports partial chunks and resets with the native stream. Release decisions require held-artist and complete-song confirmation.

## Activity-gated stem exchange

The single-pass separator can feed a causal bank that moves a signed signal between each of the six pairs of stems. Each pair reads both estimates at sample lags 0, 1, 2, 4 and 8. Both channels share the resulting 60 coefficients. The gated bank estimates each stem's share of total predicted source power over eight completed 128-sample hops. Confidence rises smoothly between 0.5 and 5 percent of power. Each pair uses the product of the two confidences, interpolated over the next hop. The matched ungated bank uses identical lags and parameter count. The output reconstructs Other from the input mixture and the three primary stems.

The fitting command is `python -m stemgenrt.activity_gated_exchange_training fit --plan PLAN --sha256 DIGEST --output DIR`. The same arguments with `replay` reconstruct both fits on CUDA, `score` renders the registered held mixtures and `report` aggregates paired artist-level results. Each training crop contributes its natural mixture with weight 0.70 and six actual isolated or removed Drums, Bass and Vocals views at 0.05 each. Natural targets blend 75 percent three-pass teacher and 25 percent recorded sources. Interventions use their physical targets. The loss normalizes each stem by the frozen separator's squared error with a floor of 0.001 mixture energy. CUDA accumulates double-precision statistics and solves the ridge systems with penalty 0.002 times their mean diagonal. An atomic checkpoint records each completed artist. For native playback, `python -m stemgenrt.sample_phase_fir_playback --help` lists the authenticated endpoint, manifest, arm and audio arguments.

## Fourth-pass forward and reverse context

The causal separator has different evidence before and after an event. The two four-pass arms start from the released three-pass offline estimate. The forward control adds a render beginning at a 64-sample offset. The reverse arm adds a render of the dry stereo recording played backwards and reverses its output into the original sample coordinates. Each arm fits nine gains, covering Drums, Bass and Vocals in three bands. Two centred 513-tap Hann-windowed sinc filters split the fourth-pass difference at 250 and 2,500 Hz. A gain ranges from zero to one half. The portable renderer applies the frozen gains to both stereo channels and closes the output sum with Other.

Use `python -m stemgenrt.reverse_context_fusion_training fit --plan PLAN --sha256 DIGEST --output DIR`. The full `replay` command reconstructs all artist statistics and coefficients on CUDA. The `score` command measures the released separator and two four-pass arms on registered physical recordings. The `report` command computes paired artist intervals. Each training clip and scoring window has 120,832 samples of past and future context around its centre. Training uses measured dry stems as targets on the mixture and six solo or mute interventions. CUDA computes the double-precision sufficient statistics and solves a box-constrained ridge problem by enumerating the lower, interior and upper statuses of nine gains. Each completed artist has an atomic recovery checkpoint. The native command `python -m stemgenrt.reverse_context_fusion_playback --help` accepts the manifest, fitted endpoint, their hashes and the selected arm.

## Matching repeated backing passages

The offline backing-transfer model searches other passages of the same performance for an estimate of the present accompaniment. It uses only the released three-pass outputs. Drums and Bass stay at their exact released samples. The six fitted gains transfer energy between Vocals and Other in three frequency ranges. No donor audio phase enters the result.

Use `python -m stemgenrt.repeated_backing_training fit --plan PLAN --sha256 DIGEST --output DIR` to reproduce either endpoint. Use `replay` for full deterministic CUDA recovery, `score` for artist-held physical mixtures and six separately rendered solo or mute inputs, and `report` for paired artist intervals. Each fit uses measured Vocal and Other waveforms, normalized squared error and bounded ridge regression on CUDA. An atomic checkpoint records each completed artist.

The matching arm selects three distant, separated observations using spectral similarity of the estimated Drums, Bass and Other. The matched control selects by backing RMS. Both use 12 log-frequency bands per source, three neighboring descriptor frames, the same energy and distance limits and identical waveform objectives. The match uses an eight-hop grid. Cosine and log-energy ranks resolve to five decimals, with ties assigned to the earliest eligible position. A registered gate weights the donors' median Other magnitude by backing similarity and source activity. The per-bin change is capped at one quarter of the smaller estimated Vocal and Other magnitude. `python -m stemgenrt.repeated_backing_playback --help` describes reference-free WAV playback with a frozen endpoint.

## Protecting the frozen backward pass on isolated or missing sources

A frozen four-pass candidate can be projected relative to the released three-pass estimates before writing audio. The projection works on 1,024-sample stereo blocks, including the final partial block. For each of the four stems it bounds the output's squared error against silence and against the complete dry block by the released separator's corresponding errors. Those are exactly the target errors for an absent stem and a truly isolated stem. The calculation needs only the dry mixture and the two model outputs.

The processor performs 48 Dykstra cycles across mixture consistency and the two sets of source energy bounds, then analytically limits the correction along the resulting direction. It checks all eight inequalities on the actual returned float32 stems after reconstructing Other. It tries smaller common corrections if necessary and uses the released block whenever it cannot certify a change. This leaves the measured effect on ordinary music as an empirical question.

The frozen coefficients come from the CUDA training and recovery in `stemgenrt.reverse_context_fusion_training`. Run `python -m stemgenrt.solo_mute_protection_evaluation score --plan PLAN --sha256 DIGEST --output DIR` to measure the registered physical panels, followed by `replay` and `report`. Use `python -m stemgenrt.solo_mute_protection_playback --help` for the WAV command. No additional parameters are trained for this projection.

## Comparing the duration of solo and mute protection

The phrase-scale experiment applies those frozen coefficients to the same four separator passes and compares protection over 1,024 or 65,536 stereo samples. Both versions check all eight error bounds on the returned waveforms. Longer intervals allow energy to move between nearby notes. Each held excerpt contains two full long intervals surrounded by equal past and future context. The registered inputs include the natural mixture and a separate recording for each physically soloed or removed stem.

Run `python -m stemgenrt.phrase_protection_evaluation score --plan PLAN --sha256 DIGEST --output DIR`, then run `replay` on the registered GPU and `report` for paired artist estimates. Both durations use the same CUDA-trained endpoint. The playback command is `python -m stemgenrt.phrase_protection_playback --help`.

## Protecting the returned waveform through float32 rounding

The inward correction uses the frozen nine gains from the original backward-pass CUDA fit. It starts with the same 48 projection cycles and 1,024-sample physical bounds. Before rounding, it moves the proposed waveform by up to one part in 4,096 toward the projection of the released stem onto the dry mixture. Removing the component perpendicular to the mixture reduces a stem’s error against both silence and the dry mixture. All four stems use the same move fraction. The processor reconstructs Other and checks all eight physical bounds on the returned samples, including the last partial block.

Use `python -m stemgenrt.inward_protection_evaluation preflight --plan PLAN --sha256 DIGEST --output DIR` to compare CUDA and native ONNX waveforms on the original numerical challenge. Following a passing result, use the same command with `score`, `replay` and `report` for the fresh physical validation. Every panel uses the same original GPU training endpoint. The native WAV command is `python -m stemgenrt.inward_protection_playback --help`.

### Frozen rhythm and accompaniment comparisons

The research entry point `python -m stemgenrt.frozen_rhythm_evaluation` takes
`score` or `report` and the flags `--plan`, `--sha256` and `--output`.
Use the registered comparison plan, the original models and the corresponding
local audio. Scoring uses one CUDA device and a single stereo input per call.
It retains model state across blocks, primes the joint model once and flushes
the last partial hop. Record files distinguish the natural input and the eight
physically soloed or muted inputs. Scoring resumes at the first missing view
after checking the plan and recovered input identities.

The independent baseline uses its original Bass specialist. The later generalist
uses the filtered, drum-conditioned Bass and parallel residual Vocal passes.
For each, the candidate changes Drums and Bass using the disagreement with a
joint network about their sum. Weights depend on the four baseline energies
over one stereo hop and interpolate from the previous hop. Only the added Bass
correction is low-pass filtered at 250 Hz. Vocals pass through unchanged.
The controls separate hop level, waveform, clip level and ordinary averaging.
Clip normalization is offline. The Vocal input test includes an explicitly
reference-only diagnostic, which is unavailable during playback.

All calculations use existing checkpoints. This study makes zero optimizer
updates. Existing training, checkpoint recovery, data and export paths still
apply to the parent models. No plugin or production inference setting changes.

### Paired histories and GRU state interventions

The diagnostic in `stemgenrt.recurrent_history_evaluation` takes `score` or
`report` and the arguments `--plan`, `--sha256` and `--output`. It requires
a registered paired-history plan, frozen independent specialist snapshots and
the corresponding training recordings. One CUDA device renders each waveform.

The same singer or instrument is present in one lead-in and absent in the
other. Both continue with identical samples after a short transition. Once
explicit analysis history has cleared, the experiment swaps local or global
GRU states, then discards the first two emitted hops. An identical replay and
a complete hidden-state transplant check which differences can be assigned
to recurrent memory. The continuation contains either an actual stop or a
quiet version of the target. Positive error differences mean that prior
presence hurt the reconstruction. The hypothetical state from the paired
recording is only available during evaluation. No training, model substitution
or playback change is performed by this diagnostic.

### Which parts of an offset ensemble need another recurrent pass?

Run `python -m stemgenrt.phase_carrier_evaluation` with `score` and
`report` using `--plan`, `--sha256` and `--output`. This diagnostic
uses the original independent specialists. The weights and the shipped
playback algorithm remain unchanged. FFT calls keep the original priming, block and tail sizes to preserve
CUDA numerical parity. The GPU scorer retains paired
artist errors, counts of selected physical hops and sample-position
error profiles for the original, 43-sample and 85-sample origins.

The reference ensemble combines three complete renders with weights
0.50, 0.25 and 0.25. If the sample position within a hop is r, an
offset d contributes by the original deadline only when r + d < 128.
Other controls isolate the waveform branch and transfer shifted masks
to the unshifted spectrum. The two inexpensive alternatives reuse the
original complex masks. One recomputes the STFT carrier with an earlier
end sample. The other uses an earlier crop of the original inverse FFT
with a matched synthesis denominator. Both preserve the waveform branch,
taper the available correction and reconstruct Other from the dry signal.

To check the deadline, the test changes all unreceived samples once per
artist and requires bit identity in already emitted hops. The full offline
control must respond to the same change. The analysis uses a target power
increase for attacks and stable target level with a narrow spectral peak
for sustained tones. Labels never enter the estimates. The diagnostic
tests sample availability. Separate measurements are needed to determine
whether a proposed computation fits the host callback.

## Updating local Vocal memory

A previous comparison replaced the local GRU state after a singer stopped with
the state from an otherwise identical recording that never included the singer.
The two recordings are only available during evaluation. The present experiment
asks whether the original Vocal specialist can learn to forget selectively from
its ordinary stereo input.

The `vocal_gates` module adds one rank-eight change per local GRU to the
concatenated input and recurrent **update** weights, and learns one shift per
update unit. The right factor starts orthogonal. The left factor and bias shift
start at zero, so both variants begin at the original prediction. The two
96-wide layers have 4,800 trainable coefficients in total. All other weights
and the streaming interface stay fixed. Folding the updates leaves the original
one-hop graph and four Vocal state tensors in place.

### Data and objectives

`vocal_gate_data.candidates` ranks positions using a fixed hash and excludes
overlapping intervals before decoding. Use `select` on aligned physical tracks
with the original mixture. The activation screen in `recurrent_history_data`
requires audible voice and accompaniment in the lead and in two later windows.
Choose four disjoint fitting cuts per artist, giving active events priority.
For assessment, keep the first position independently of activity and use the
first eligible event for a separate stop and quiet-note comparison. The
assessment artists are disjoint from the gate fitting artists. Some of this
material was used in earlier research or in parent training.

Each training batch has two artists. Each contributes ordinary music, a stop,
a quarter-level continuation and one Vocal or Other solo or mute. A 1,024-sample
cosine crossfade changes the source around the edit while retaining the original
mastering residual. The natural, stop and quiet inputs are identical until the
crossfade. The fixed parent supplies the input context up to 4,096 samples
before the end of the crossfade. The candidate processes the next 32,768
samples with gradients. The physical output lags that input by 128 samples.

Both variants minimize log-scaled Vocal error relative to the parent on
natural music, penalize movement from the parent and protect physical controls.
The paired variant also minimizes error in the first scored 0.5 seconds of
each active stop and quiet continuation, starting 4,224 samples after the
crossfade. The other variant ignores those two terms. Both receive the same
ordinary and control examples in the same order. There is no edit timestamp,
detector, second separator or reference waveform at inference.

### Fitting and recovery

Use the `vocal-memory-gates-v1` plan with the original parent fingerprints,
runtime and data manifest, SHA-256 bindings, paired-history decision, role
assignments, explicit schedule and update order. The plan and audio are local
research inputs. `vocal_gate_training.check_plan` reconstructs the schedule
and checks the registered roles before the first update.

```bash
python -m stemgenrt.vocal_gate_evaluation train --plan "$PLAN" --sha256 "$DIGEST" --output "$OUT"
python -m stemgenrt.vocal_gate_evaluation score --plan "$PLAN" --sha256 "$DIGEST" --output "$OUT"
python -m stemgenrt.vocal_gate_evaluation report --plan "$PLAN" --sha256 "$DIGEST" --output "$OUT"
```

Use one explicitly authorized CUDA device for fitting and scoring. Each branch
gets 1,120 AdamW updates with a learning rate of 0.001, weight decay of 0.001,
unit gradient norm clipping and factor EMA decay of 0.98. The two disjoint
parameter sets share one optimizer. All gradients, moments and update counters
remain on CUDA. A lost device stops the study. Keep the last completed
`current.pt`. After authorization, the same train command rebuilds the frozen
features, validates their digest and restores the raw factors, EMA, AdamW
state, random generators and update cursor. A second execution of the second
step from the saved first step must match exactly. Later checkpoints are
replaced atomically every 14 updates and at the endpoint.

### Evaluation and export

The evaluator runs the unmodified and two learned specialists on the complete
prefix of each physical input, starting from reset. It holds Drums and Bass
fixed and rebuilds Other from the mixture. The primary stop comparison has a
matched ordinary-training control. The decision also checks the continuing
quiet voice, the natural Vocal and Other scores, Other after a stop, and the
Vocal and Other solo and missing-source results. The unit of resampling is a
single artist. Positive values mean lower error.

The endpoint stores the exact CUDA sums in `gates.pt` alongside the full
training checkpoint. To produce a separate experimental Vocal ONNX graph use
`vocal_gate_training.export(plan_path, digest, output_directory, arm, destination)`
with `ordinary` or `paired`. Recovery and export check the plan, cursor,
checkpoint, parent and merged tensors. Only the six local update slices may
change. A research graph has no host timing qualification and does not replace
the package's default inference model.

### Protecting the rhythm correction one hop at a time

`stemgenrt.pair_protection.protect` takes the physical stereo input,
the independent or five-call parent estimates, and proposed changes
to Drums and Bass. It leaves Vocals untouched and reconstructs Other.
Each consecutive 128-sample stereo hop has eight constraints. For each
source, energy and squared distance to the complete dry hop must stay
within the parent values. These constrain missing and isolated sources,
respectively. Partial first and final hops use only real samples.

A transfer between one source and Other changes the two by opposite
amounts. The four simultaneous error limits become a quadratic plus two
absolute inner products. The projection checks the sign cases, including
both zero inner products. A 16-sample taper holds the edge samples fixed.
The implementation tries both source orders and checks the actual
float32 output, including the residual, before accepting the midpoint.
It falls back to the first protected order when rounding violates a limit.
There is one more check after rounding. If any changed stem lacks a
relative margin of 2⁻³⁶ on either constraint, the entire original hop is
kept. Each sum contains at most 256 nonnegative squared samples in
binary64. This margin is larger than roundoff across those additions.
The evaluator separately reduces samples and then channels. It requires
a remaining relative margin of 2⁻³⁸ on changed vectors and uses exact
equality for unchanged samples. The two simpler geometric controls
remain available for comparison.

Run `python -m stemgenrt.pair_protection_evaluation` with `score` then
`report`, passing `--plan`, `--sha256` and `--output`. The scorer uses
the frozen parent and joint checkpoints, with state carried separately on
each natural, solo and mute stream. It retains each completed physical
input for recovery and checks the intervention proofs again when
reporting. A separate replay checks the exact two drum-only passages
that motivated the protection. No coefficients are fitted. The rule
addresses waveform bounds. Listening, native parity and real-time
callback measurements are separate requirements.

## Learning protected rhythm changes from the independent streams

The `feasible_rhythm` experiment tests whether a small prediction head
can replace the additional joint pass. It keeps the three released
specialists frozen. At each physical hop, concatenate the last global
GRU outputs in Drums, Bass, Vocals order with stereo levels, short-term
differences and correlations. Two 64-unit layers predict 16 bounded
gains. A half-cosine transition from the previous hop combines the low
and high parts of the four sources into two stereo corrections. Each
variant has 43,152 trainable parameters. The predictor starts at zero.

The four matched variants use either the filtered joint rhythm proposal
or half the difference to the reference Drums and Bass. Each target is
evaluated both directly and after the inward projection above. Use zero
correction for isolated and missing sources. For each 2,048-sample block,
divide squared error by its dry power plus 5% of the excerpt's dry power,
with a floor of 1e-9. The control term has one quarter of the natural
mixture weight. Only the four heads are updated, with separate optimizer
state for every parameter. The fitted inputs and gradients stay on CUDA.

The local plan binds frozen checkpoints, a verified protected comparison,
data hashes, disjoint crop addresses, a deterministic order and the CUDA
runtime. Run `python -m stemgenrt.feasible_rhythm_evaluation` with stages
`train`, `score` and `report`, each with `--plan`, `--sha256` and `--output`.
The preparation pass reconstructs the CUDA features and all labels from
the bound audio. Training uses 280 crops across 70 artists, two artists per
batch and eight passes. The second update is repeated from the first saved
step and checked exactly. Recovery checks the step, order, model, features,
optimizer, RNG and backend. The sole scored checkpoint is the endpoint EMA
after 1,120 updates. Test the same input through all variants, with and
without protection. Each two-second score starts on a hop boundary. The
final eight samples are protected as a partial hop. The screening rule
requires at least half of the positive protected joint gain in both panels,
the ordinary four-stem and component checks, and no eligible solo or
missing-source loss larger than 1e-9 dB per artist. These are development
measurements. The screen grants no release or timing qualification.

Export a frozen predictor with `python -m stemgenrt.feasible_rhythm_export`
and `--plan`, `--sha256`, `--records`, `--arm` and a new `--output` ONNX
path. Reset the three auxiliary states to zero for a new recording. After
priming, supply the aligned physical mixture, the four baseline sources
including residual Other, and the updated top recurrent layer of each
specialist. Carry the returned filter, controls and readiness states.
The graph returns **proposed changes only**. Always call
`feasible_rhythm.finish_hop(dry, stems, changes, samples)` before playback.
For a final short hop, pass the actual valid sample count. This host step
is part of the model and verifies the final float32 waveforms. The graph
and the host calculation both need independent runtime validation.

## Smooth Bass transfers on the existing hop

The earlier protected correction can reduce total Bass error while
increasing its high-frequency error. The `smooth_rhythm` test isolates
the Bass change. It keeps the Drums proposal, Vocal bypass, sample timing
and physical controls fixed. Its comparisons use the existing trained
specialists and joint model. There is no new optimizer or checkpoint.

For sample index `n` within a complete hop, write `t = n / 127`. Use the
four columns `sin(pi*t) * sin(k*pi*t)` with `k` from 1 through 4 and
orthonormalize them once. Each function and its derivative vanish at both
ends. The two channels have separate coefficients. Project each vector
onto these columns before solving the Bass transfer. In the squared
distances to silence and to the mixture, the orthogonal complement cancels
between the old and new signal. Synthesize the change and check the actual
float32 answer in the original signal space. The final margin, original-hop
fallback and exact residual rules still apply. Bass stays fixed on partial
hops. Smoothness does not guarantee a strict spectral cutoff.

The standard comparison repeats the previous unrestricted projection.
A Drums-only control keeps the original Bass. The primary comparison uses
the same low-passed proposal in the new basis. One alternative omits the
preliminary low-pass. Another moves halfway toward the joint Bass output
while retaining the same Drums proposal. Every variant still uses a
separate joint model and an aligned dry hop.

Run `python -m stemgenrt.smooth_rhythm_evaluation` with `score` and then
`report`, specifying `--plan`, `--sha256` and `--output`. The scorer
recovers complete physical views and checks exact replay on the two
historical Drum-only inputs. Two new passages from each eligible
development artist are paired before reporting gains. The spectral
diagnostics use three complete seconds per excerpt. Report both the mean
of individual high-band ratios in dB and the ratio of pooled errors.
The screen also compares each variant directly with the standard protected
output on the same excerpts. These measurements establish neither
perceptual quality nor real-time performance.

## Causal release after a Vocal level drop

The `vocal_release` study reuses the two trained update-gate models from
`vocal_gate_training`. Recovery and deployment load the verified endpoint
and folded parameters through that same training code. No weights change.
It compares six protected transfers with the three original streams on
the exact same natural recordings, solos, mutes, stops and quiet passages.
The earlier input hashes and error energies must reproduce on every view.
Reusing this panel isolates the playback rule. A positive result would
still need confirmation on new material.

The detector compares the Vocal fraction of stereo energy over the eight
most recent hops with the largest earlier fraction over 224 positions.
That earlier range ends eight hops back. The weight starts to open when
the recent fraction drops below half the earlier peak. It fully opens
below one tenth if the earlier fraction reached 0.10. Earlier fractions
below 0.02 keep the control off. No event label or future audio enters
this computation.

Compare the complete change from each adapted model with the same change
weighted by that detector. Two controls apply the detector to a reduction
of the original Vocal alone. One uses the adapted model’s RMS ratio,
capped at unity. The other uses half the original amplitude and needs no
second Vocal pass. Each proposal is protected between Vocals and Other
on the current physical hop. Drums and Bass stay fixed. The projection
checks both distances on the returned float32 signal and preserves the
exact dry residual.

Call `vocal_release.render` after priming the specialists. It expects the
aligned dry input, original Drums plus Bass, original Vocal, candidate
Vocal and a mode. Use `None` for the candidate in `half_drop`. Start with
an empty detector state and carry each returned state to the next block.
Pass complete hops except for the final call, which accepts the actual
remaining samples. Discard state at the end of each recording.

Run `python -m stemgenrt.vocal_release_evaluation` with `score` and then
`report`, each with `--plan`, `--sha256` and `--output`. The primary rule
requires a lower stopped Vocal error than the parent and the matched
ordinary adaptation. Also check ordinary music, quiet singing, residual
Other and each eligible isolated or missing source. A half-second metric
can end inside a hop. Its change is measured separately from the
full-hop constraints.

## Longer offline rhythm adjustments

The `offline_rhythm` comparison changes the region used to limit each
Drums or Bass transfer. It uses 4,096 samples at a time, about 93 ms of
audio. The original hop control uses 128 samples. A guarantee for a
complete offline block says nothing about every shorter interval inside it.
These offline variants do not meet the original streaming delay.

For Bass, take DCT-I modes 0 through 46 on each 4,096-sample stereo
block. The top center frequency is below 250 Hz. At the two endpoints,
the even and odd coefficient sums must both vanish after normalization.
Two fixed orthogonal reflections remove those components, leaving 45
basis functions. They have zero endpoint value and slope. Since the
endpoint samples are zero, the trapezoidal DCT inner product equals the
ordinary sample inner product on this subspace. Protect each transfer in
this basis, then enforce the distance tests on the final float32 signals.
A shortened final block keeps the original Bass. The finite-block
waveform can still have energy above 250 Hz.

Compare the existing smooth one-hop rule on the unfiltered sum with
four offline proposals. Use the earlier filtered sum, remove the
preliminary low-pass, double the activity-dependent transfer weights
without that filter, or retain the Drums change and move Bass halfway
toward the joint Bass output. The primary comparison uses the stronger
transfer on the five-call system. Every variant uses one extra frozen
joint network. No weights or training schedules change.

Run `python -m stemgenrt.offline_rhythm_evaluation` with `score` then
`report`, each with `--plan`, `--sha256` and `--output`. The aligned
evaluation interval comprises 48 complete blocks. Spectral and active
window measurements use its first four seconds. The comparison checks
the same individual artists against the unchanged parent and the short
control, as well as physical solos, mutes, the historic isolated Drums
case, and low, mid and high Bass errors. Development results alone do
not establish listening quality or deployment readiness.

## Signed remix response

The offline experiment in `stemgenrt.signed_remix` starts from the three-origin
average of the existing five-call system. It changes the sign of two estimated
sources, separates the resulting physical waveform in both polarities, restores
the signs and measures the difference from the same operation on unaltered
audio. The three distinct pairings plus the all-positive pattern form the rows
of a four-by-four Hadamard matrix.

`separate(dry, render, method="coded")` accepts float32 stereo audio and a
callback which resets the unmodified separator on every invocation. All
results must preserve the exact float32 residual. The primary method uses ten
passes, counting the three origins and the inverted original. The rhythm-only
method uses six. The candidate changes have zero sum before rounding, with
a common gain of one half. The final stereo error bounds apply to 1,024-sample
blocks and any short final block. A failed inward check returns the full
unchanged block. The original model weights and default playback stay fixed.

For a registered local plan, run `python -m stemgenrt.signed_remix_evaluation
score --plan PLAN --sha256 DIGEST --output RECORDS` on the registered CUDA
device. The scorer reuses one existing fitting passage per artist, verifies
each dry input hash, saves one completed row per artist and checks recovered
records before proceeding. Use `report` in place of `score` to calculate paired
changes against the offset parent and the global polarity control. The
separate reference probe uses true stems to construct the coded audio only
after computing every mixture-only output. No reference probe enters
`separate`. This diagnostic performs no optimizer or calibration updates.
It provides no evidence of quality on unseen songs or of live playback cost.

## Complete-song replay on a single CUDA device

The original command `python -m stemgenrt.inward_protected_full_songs score
--panel studio --plan PLAN --sha256 DIGEST --output DIR` keeps every completed
physical intervention and full recording. Use `commercial` and `external` for
the other panels and `report` without a panel for the final table.

`stemgenrt.offline_replay_evaluation` evaluates execution schedules for that
same frozen comparison. Run its `score` and `report` stages with `--plan PLAN
--sha256 DIGEST --output EVIDENCE` using the separate replay plan. The first
stage requires the original CUDA runtime. The second reads completed records.
No model weights, gains, update rules, targets, offsets, or protection windows
are estimated or changed.

The serial schedule captures each fixed 32,768-sample specialist call.
The other schedules retain each original network batch and use two or four
CUDA streams in one host process. Every stream has separate recurrent state,
input and output storage. The packed option uses private read-only model
copies and verifies that each parameter and buffer is bit-identical after
GRU storage compaction. The original prime and nonstandard final blocks stay
on their original paths. The first two full blocks of every captured network
must match the full original response and state. The two 1,024-sample guards
share their common projection. Both final outputs must meet their own bounds.

The timing comparison includes the original control and all replay schedules
on six registered inputs. It requires identical hashes of both channels and
all four stems from each of the five renderers, matching energy sums and the
same counts of changed and protected blocks. The fastest eligible schedule
must then reproduce ten complete physical performances on two recordings.
A speed ratio below 1.2, a changed output or an incomplete record prevents the
replay from qualifying for continued evaluation.

For verified continuation only, use `python -m stemgenrt.continue_full_songs
--plan PLAN --sha256 DIGEST --evidence EVIDENCE --proof RECEIPT
--proof-sha256 RECEIPT_DIGEST --panel PANEL --first FIRST --until END`.
Indices are zero-based and the end is exclusive. The command locks the
original recording directory. Each new record includes the original
scientific plan, the implementation plan and the independent verification
digest. Every new unaltered recording also has to match all eight prior
stereo waveform hashes for the original and three-origin renderers. The
guarded and unguarded three-origin plus reverse systems keep their own
per-channel hashes. This measures offline research throughput. No streaming
callback, export or deployment claim follows from a timing result.

## Reference weighting for the compact rhythm guide

The reference-weighted experiment changes the training targets of the
43,152-parameter guide. Playback retains the three independent recurrent
states and reads the same physical hop. The `joint` arm reproduces the fixed
teacher target. The `twice` arm doubles its corrections. The `shared` arm
fits one scale and `split` fits separate Drums and Bass scales.

Let `d` and `b` be the teacher changes in a 2,048-sample training block.
Write each `r` as the corresponding clean reference minus the original
specialist output. The target minimizes the following sum over both stereo channels.

```text
wD ||rD - x d||² + wB ||rB - y b||² + wO ||rO + x d + y b||²
wJ = 1 / max(||rJ||², 0.001 ||mix||², 1e-12)
0 <= x,y <= 2
```

The shared case uses `x = y`. The separate case compares the interior
solution with the four edges. Both fits use float64 on CUDA. First-order
conditions and direct waveform errors are checked on each block.
The weight on Other accounts for rebuilding the residual during playback.
The two scale estimates are used only to construct training targets.
Each physical solo or mute example still asks for zero change.

Use `python -m stemgenrt.agreed_rhythm_evaluation` with one stage among
`train`, `score` and `report`, followed by `--plan`, `--sha256` and `--output`.
The plan includes the earlier fixed-target plan, endpoint and checkpoint
as hashed comparison inputs. The schedule, four parents and 1,120 optimizer
steps stay fixed. Training verifies CUDA recovery at step two and compares
the joint arm's loss, gradient norm, both weight sets and Adam state with
the earlier run. The target audit is reconstructed on a restart. A mismatch
blocks evaluation. Preserve the last complete checkpoint on GPU failure.

The comparison uses one two-second development excerpt from each of
102 artists. It protects all four guides and the full teacher with the
same smooth Bass projection and checks all nine physical inputs. Report
artist-paired intervals against both fixed controls and the three-model
baseline. Keep separate results for inactive targets and high-band Bass error.
The two scales can improve the training objective even when a causal student
cannot predict the preferred corrections on new audio.

For a local graph use `python -m stemgenrt.agreed_rhythm_export` with
`--plan`, `--sha256`, `--records`, `--arm` and a new `--output` path.
Feed the same inputs as the compact guide after priming and reset all
three guide states for each recording. Always call
`stemgenrt.agreed_rhythm.finish_hop` with the original aligned mixture,
four specialist/residual signals, the proposed changes and the valid
sample count. The last partial hop leaves Bass unchanged. The graph alone
only outputs proposals. Check guarded playback separately because small
numerical differences can change an acceptance decision. This experiment
does not update the released model or establish real-time performance.

## Natural Vocal endings and quieter passages

The frozen release control uses the paired Vocal model’s level to attenuate
the original Vocal estimate after a fall in recent level. Its correction
transfers energy between Vocals and Other while preserving the two rhythm
outputs. It still requires the paired network. The reference track is used
only to identify test conditions and compute scores.

For an independent passage check, preassign a list of at most 1,024 allowed
positions per recording in hash order. Choose the first position for ordinary
mix, solo and mute measurements. On the same list, take the first eligible
matched edit, genuine ending and genuine fade separately. The edited tests
use a stopped and a quarter-amplitude continuation. The latter two natural
conditions use the original stereo mixture and reference without editing.
All conditions may share time. Each contributes at most once per artist
and condition. Earlier development passages and fitting artists are excluded.

The two reference measurements cover half a second before and after the
transition with the same gap used by the edit test. A genuine ending loses
at least 20 dB of Vocal power and leaves at most 1% of accompaniment power
in the Vocal reference. A fade retains between 1/16 and 1/4 of the original
power. The definition uses a level change, so an ending may retain audible
reverberation. Score its Vocal error even if the remaining reference is silent.

Run `python -m stemgenrt.vocal_endings_evaluation` with `score` followed
by `report`, passing `--plan`, `--sha256` and `--output` to each invocation.
The plan binds the previous Vocal training plan, frozen checkpoint and
the reference-only selection in `vocal_endings_data`. Inference uses CUDA.
After an interruption, the scorer checks saved identities and incomplete
input hashes before proceeding on the same plan. The report compares the
fixed matched-level rule with the original and ordinary adapted controls.
It separately requires reduction on real endings and preservation of
real quiet continuations. This evaluation has no training updates, uses
the same causal release implementation and makes no change to playback.

### Comparing native playback on complete recordings

The offline comparison can prepare one native input while a single CUDA
owner continues to score the registered recordings. It uses the unchanged
four-stream replay only after the complete recorded comparisons and timing
decision have been independently verified. The original song files, targets,
enrollment order within each catalogue, fitted gains, and selection criteria
stay fixed. The first commercial and external recordings are scored first so
the native checks can start as soon as their inputs are available.

Run the timing trial and the scoring command in a supervised process group.
The local plan binds the approved replay, the original recording experiment,
the pilot outputs and the executable source. A list of host CPU numbers can
reserve separate cores for playback on Linux. Keep the native evidence
directory separate from the original song records.

```bash
python -m stemgenrt.catalogue_native_check trial --plan PLAN --sha256 DIGEST --output DIRECTORY
# Check the saved records independently and record the proof before scoring.
python -m stemgenrt.catalogue_native_check score --plan PLAN --sha256 DIGEST --output DIRECTORY \
    --proof CHECKED_TIMING --proof-sha256 CHECKED_DIGEST
```

The timing trial keeps the previous four streams and replays two more fixed
operations. One graph runs the per-hop Vocal correction on full blocks,
including its float32 feasibility tests and the 18 fallback steps. A second
runs both protection rules, checks the returned residuals and accumulates
the five systems' errors. The FFT inputs and the ordering of the float64
block sums stay fixed. Nonstandard tails use the original projections.
The first two full calls to each graph must match the original operation
byte for byte.

Compare both schedules in alternating order over six registered passages.
Require the same complete channel hashes, signal powers, target errors and
certificates as the original full-precision implementation, including on a
warmup with a partial hop. Require a median paired speedup of at least 1.10×
and wins on at least four passages to try the extra graphs on ten complete
inputs. A slower schedule leaves the approved four-stream method selected.
A waveform mismatch or a failed worker stops the experiment.

The independent verifier rechecks the pass counts, durations, arguments,
original recordings and 400 full channel hashes for the new schedule. The
proof binds the plan, verifier source, result digest, selection and actual
number of complete channel checks. The scorer recomputes the decision and
checks those hashes again. Each new recording names the chosen execution
plan and proof. The native comparison repeats CUDA playback with the
previous four-stream method and the original reductions.

Each native comparison uses four CUDA-hidden processes and the same frozen
ONNX sessions, one per origin. Each stream starts from reset, keeps all
128-sample hops in order and includes the final partial hop and both flush
hops. Transfer float32 audio in memory, check the requested sample order,
then use the original averaging, reverse fusion and both protection rules.
Each 1,024-sample block, including each short tail, must satisfy all eight
distance bounds. Compare three fixed clips against serial native stereo
hashes and repeat all nine full physical inputs for the first recording in
each catalogue. The repeated CUDA channel digests, errors, signal powers and
certificates must match the original entries exactly.

Count every sample for which the absolute difference from CUDA exceeds
`2e-5 + 2e-4 * abs(cuda)`. Original, three-origin, raw reverse and inward
outputs must all have zero exceptions. Report the legacy guard separately.
A valid audit may record a numerical failure. Retain each completed record
and verify its source and recording hashes before reusing it. Stop the
process group if a worker fails. Resume only after explicit approval and
validation of the preserved inputs. This procedure runs no fitting or
optimizer steps. It measures offline waveform agreement and cannot establish
causal latency, listening quality or a model release.

## Comparing protection windows on fresh native audio

The two frozen processors protect 65,536 or 1,024 samples at a time. Four
calls of the same separator produce the released estimate and the raw
estimate with backward context. The two processors receive identical inputs.
The matching coefficient training and recovery code is in
`stemgenrt.reverse_context_fusion_training`. No parameters are learned here.

The challenge uses three artists in each of three catalogues. For each
393,216-sample stereo excerpt, run the unmodified mixture, then a solo and a
mute for each of the four stems. Score the middle 131,072 samples. Verify
the exact residual, hashes of all four returned estimates and all protection
bounds, including the outer context for the complete native waveform.

For the original serial procedure, call
`python -m stemgenrt.fresh_protection_challenge native --plan PLAN --sha256 DIGEST --group studio --output DIR`
with CUDA hidden. Repeat for `commercial` and `external`. Use `paired` with the
same numerical plan, groups and output directory on the registered GPU to
rerender, verify the reference and compare the samples.

### Keeping the reference in memory

The paired replay plan also binds every historical native record, its
addresses, the original plan and all dependencies. A CPU-only caller can
prepare the verified centres before the GPU becomes free. With
`CUDA_VISIBLE_DEVICES` empty, use the following sequence.

```python
from stemgenrt import preloaded_protection_challenge as replay

plan, parent, held = replay.validate(path, digest)
parts = {}
for group in replay.original.GROUPS:
    for key, chunks in replay.native(plan, parent, held, group):
        parts[key] = chunks
```

On the authorized GPU start
`python -m stemgenrt.preloaded_protection_challenge --plan PATH --sha256 DIGEST --output DIR`
with a binary input pipe. Write the chunks for each key in `replay.KEYS`
order and close the pipe. The stream contains 1,358,954,496 bytes of
little-endian float32 samples. Each input contains the released, raw, long
and short estimates with axes stem, channel and sample. The CUDA process
rechecks each hash, energy and error before using the reference. A restart
requires explicit authorization, the original validated stream and an
unchanged plan. Each completed recording is checked before being reused.

Count every scalar outside `2e-5 + 2e-4 * abs(cuda)`. Require zero exceptions
in every arm for numerical agreement. Keep failures in the report. Four-stem
changes are descriptive and exclude excerpts with an inactive target.
Qualification requires a separate full-recording comparison and deployment
checks.

## Two protection windows for offline rhythm estimates

`stemgenrt.mixed_window_protection` keeps the same four separator passes and
the same frozen backward filter. The training objective, CUDA fit, recovery
and learned weights remain in the reverse-context training code. There is
no additional training, source-activity label or learned threshold.

A 65,536-sample window gives a correction room to use longer musical context.
Every stem must stay at least as close to silence and to the dry mixture as
in the released three-pass estimate. In addition, the Drums and Bass energy
on every 1,024-sample interval may not exceed that of the shorter protected
estimate. Both stereo channels contribute to each squared distance. This
limits spill when a rhythm source is missing, even though the operator
cannot observe which instrument was muted.

The short estimate satisfies all constraints. Start there and propose a
tapered change toward the longer estimate. Keep the first and last samples
fixed. Alternate projections onto the mixture and energy constraints, then
limit the change along the feasible segment from the short estimate. The
four anchor signals, the mixture and four proposed changes span every
projection on each short interval. A nine-by-nine Gram matrix represents
their inner products throughout the 48 cycles. No inverse or fitted
coefficient is needed.

Rebuild Other from the rounded primary estimates. Check the actual
float32 samples, including a partial final interval, then use the short
estimate for the entire region if any constraint fails. A zero-radius
constraint fixes that source exactly. The direct waveform calculation is
retained as a test oracle.

Use `mixed_window_protection.render_fitted(wave, separator, weights)` with
the existing stereo separator and frozen nine band weights. For cached
estimates, call `protect(dry, released, long, short)`. This is a research
path for offline audio. The streaming graphs and playback defaults stay
unchanged.

### Paired pilot

First complete the independent native comparison of the two controls.
Only proceed if all four reference arms have zero samples outside
`2e-5 + 2e-4 * abs(cuda)`. Use the same approved native centres as the
preceding comparison. Send them in the same binary order to

```sh
python -m stemgenrt.mixed_window_evaluation --plan PLAN --sha256 DIGEST \
  --decision CONTROL_RECEIPT --decision-sha256 CONTROL_DIGEST --output DIR
```

The CUDA process repeats the earlier four outputs and verifies their
measurements. The candidate is calculated once on native estimates and
once on CUDA estimates. Count every tolerance exception, compare mixture
residuals and recheck each returned bound with independent NumPy reductions.
Each completed recording can be recovered only with matching plan, control
and reference hashes.

The nine excerpts and their 72 solo or mute variants form a paired pilot
on reused audio. Estimate change against the short control. Check local
Drums and Bass mutes, first differences at interval boundaries and the
first 1,024 samples of strong reference attacks. See `RULES` for the fixed
gain, retention, coverage and regression thresholds. Both routes must
pass. These tests cannot substitute for a full recording comparison or
for listening to attacks and transitions.

## Does phase diversity help at the same three-pass budget?

The optional experiment in `stemgenrt.mirrored_phase` uses the frozen
five-call separator. A pass means one complete evaluation of this system.
The released offline method runs it at offsets of 0, 43 and 85 samples,
then averages with weights 1/2, 1/4 and 1/4. The primary proposal keeps
these three offsets, changes the input phase for the second and third
passes and gives all three outputs equal weight.

The transform reflects a stereo recording of N frames to length 2N. It
rotates the positive frequencies by one third of a turn, leaving DC and
the real Nyquist bin fixed. The negative frequencies receive the conjugate
rotation. Folding the second half back gives a pair of equal-length views
with opposite phase changes. Both channels use the same transform. The
combined energy of the pair is twice the original energy up to roundoff.
After removing the offset padding, the paired stem estimates are joined,
rotated back and averaged over the two halves. Other is always rebuilt
from the dry input and the three returned stems.

`render(mix, separate)` takes finite stereo float32 samples with shape
`(2, N)` and a callback that resets the entire separator for each call.
The callback returns aligned Drums, Bass, Vocals and residual Other with
shape `(4, 2, N)`. Each call must handle its own padding and tail. The FFT
spans the input, so this method requires offline access. It makes no
streaming latency or memory guarantee.

The evaluation module compares the published weights with a uniform
average of the same estimates. It measures the phase pair at the original
sample origin and at both shifted origins, and tests both weightings for
the shifted pair. An eighth distinct render supplies the existing backward
control for comparison with the four-pass method. No candidate can use
the reference stems or intervention labels at inference.

The protocol reuses the earlier reciprocal-rate pilot's 140 **training**
excerpts from 70 artists. It checks the entire original and released
waveform hashes against that pilot on the mixture, isolated Vocals and
muted Vocals. It also renders all six remaining solo and mute inputs
independently. Each score uses frames 120,832 through 152,575, pools
the errors across two clips per artist, then gives each eligible artist
equal weight in the corresponding domain.

`mirrored_phase_metrics.RULE` fixes the minimum improvement against the
released method and the equal-weight control. The primary proposal must
also pass the individual stem, win rate, solo, mute and waveform checks.
The ONNX comparison covers the first excerpt from each training collection
on the three historical input conditions, including every unscored sample.
The output hashes, physical inputs and numerical agreement accompany the
score. This development screen cannot qualify weights or default playback.
It uses the existing model, training pipeline and exported graphs without
an optimizer step.

## Locating disagreements on complete recordings

`stemgenrt.paired_playback_diagnostic` replays selected cases from the
full-song comparison. Three deliberately selected inputs have numerical
exceptions. The fourth is a control with none. These inputs come from two
recordings, so they cannot estimate failure rates on other music.

The trace observes unshifted Bass and Vocal predictions before and after
their second model calls. It retains physical hop alignment through the
two-hop playback delay and final flush. The instrumented host must return
the same signed stereo waveforms as the previous ONNX run. The GPU must
reproduce the saved per-channel hashes for the original, released, raw
backward and protected estimates. Each stage must also reproduce the
original peak difference and exception count.

The evaluation has two sets of controls. One varies the input predictions
with the arithmetic held constant. The other applies CPU and CUDA arithmetic
to identical upstream predictions. Both sets use the original CUDA output
for the shared tolerance. They report how many of the original exceptions
remain and how many new ones appear. The Vocal comparison separately
measures differences between batched calculations and the actual playback
hop sequence. A difference in those checks limits what the batched controls
can tell us.

`playback_trace_sources.prepare` prepares one full input using ONNX with
CUDA hidden. The scoring process accepts verified arrays in the order given
by `PAYLOAD`. It reads them from standard input, verifies each digest, and
checks the recording identity before associating the arrays with a CUDA
render. The optional local diagnostic fixtures contain at most eight
1,024-sample regions per recording condition. Selection prioritizes the
most exceptions in the single-pass and protected versions, with earlier
samples breaking ties. Local waveforms stay outside the source distribution.

This diagnostic makes no optimizer updates or changes to inference. The
standard numerical tolerance still applies. A matching total of exceptions
alone cannot establish that two stages differ on the same samples.

## Recovering a rejected four-stem correction

The optional `residual_rounding.protect` processor checks the original five
attempts on 1,024-frame stereo blocks. It returns each successful proposal
unchanged. If all five fail, rounding slightly differently may avoid dropping
the entire correction. The processor forms the energy gradients for the
violated constraints at the first rounded proposal. Increasing a foreground
sample decreases the corresponding Other sample, so the direction includes
both contributions. The first recovery attempt moves each foreground
coordinate by one representable float32 step in that direction.

Very quiet foreground estimates can move while subtraction still returns
the same Other. The second attempt shares the opposite of a single step in
Other across the three foreground stems. Both attempts reconstruct Other
from the original mixture, then verify all eight energy inequalities on the
rounded result. If neither passes, the three-pass estimate is returned.

### Numerical evaluation

`rounding_evaluation` uses the same training data definitions, frozen
checkpoints, objectives, recovery code and reverse filter as the preceding
study. There is no optimizer update or new fit. The optional processor
does not change the default renderer.

Run the `intervals` stage first on the authenticated local observations from
the paired playback diagnostic. The previous protected output must be
reproduced before assessing the proposed adjustment. The original
studio Vocal solo must show the recorded failure after protection, with
clean three-pass and raw four-pass inputs. The repaired output must pass
on every selected sample of that case. Record any separate disagreements
in the earlier separator.

The `complete` stage additionally requires the independent interval receipt
and fresh native replay controls. Prepare each physical input with
`native_controls` under hidden CUDA, in the order specified by `CASES`.
Use `transfer` to supply those controls to the separate CUDA process in
the order specified by `REPLAY`. Each bank must match the earlier native
outputs. An interrupted comparison never authorizes a restart.

The check covers two studio inputs and two commercial solo conditions.
The latter were set aside before examining the diagnostic intervals.
Every previously accepted block must remain unchanged. Every output must
close exactly to the mixture, meet both energy bounds on each stem and
pass the existing sample tolerance. A numerical result on these selected
conditions cannot establish separation quality, generalization or audibility.

## Exchanging aligned playback starts

The optional `stemgenrt.shifted_playback_diagnostic` study checks a discrepancy that grows between a single estimate and the original offline average. The three starts insert 0, 43 and 85 leading samples and trim them only after all branches finish. The native pass uses a fresh ONNX session for each start. The CUDA pass retains the four independent streams, including the unscored reverse control.

Use `stemgenrt.shifted_playback_sources.prepare` with a local plan bound to the original catalogue and both signed observations. Each call authenticates its physical input and reproduces the original and averaged native estimates. Keep its three arrays in memory and include the returned descriptor in the ordered `payloads` list of a receipt containing the plan hash and total byte count. With the registered GPU visible, invoke the diagnostic with `--plan`, `--sha256`, `--receipt`, `--receipt-sha256` and `--output`. Send each array in the declared payload order using float32 C layout on standard input. The worker checks the receipt and rejects missing, truncated or extra data.

For each subset of starts replace the selected native renders with their CUDA counterparts. Use the original float64 accumulation, float32 conversion and residual Other reconstruction. Each scalar is compared to the same CUDA reference with absolute tolerance 0.00002 and relative tolerance 0.0002. The pattern histogram records which of the eight versions failed at each position. The all-CUDA version must be exact. Compare new errors and corrected errors separately, including those on the matched recording without an earlier discrepancy.

This is a playback diagnostic using deliberately selected recordings. The original training, checkpoint recovery and inference defaults are unchanged. The measurements cannot establish an improvement in sound quality or authorize release.

## Measuring a fresh start after digital silence

The optional `stemgenrt.leading_silence` module skips one prefix of 131,072 samples when both input channels are exactly zero throughout it. Silent playback continues to emit zeros. Every nonzero prefix uses the ordinary separator from its first sample. The study changes no default.

The study reuses the 140 training excerpts and all nine physical inputs from the mirrored phase comparison. The unshifted estimate is the recorded-history control. Each history ends in the same 55,296 stereo samples. Other starts use exactly 131,072 zeros, an immediate reset, 32,768 zeros, or quiet noise or an earlier Drums and Vocals signal with both signs. The latter four histories end with 4,096 zeros before the common audio. Using known accompaniment is an analysis control only.

Run `python -m stemgenrt.leading_silence_evaluation` in the registered CUDA environment. Provide `--plan`, `--sha256`, `--output`, and the previous signed result and digest as `--evidence` and `--evidence-sha256`. The environment must include the original authenticated recordings and the frozen model files. The evaluation checks all earlier unshifted predictions and input energies before it accepts any observed differences.

For each artist pool the two excerpts before computing the change in squared error in dB. The primary measure is erroneous Bass energy on an isolated Other input. Check total spill in the three inactive stems, residual Other, true solo Bass, natural separation and each missing or isolated source. Score the first 4,096 samples, the following 18,432 and the later 31,744 separately. Exclude the last 1,024 samples. Twelve selected physical inputs receive independent native comparisons on the recorded, silent and reset histories.

This controlled test does not estimate how often long silences occur in songs. Evaluate any useful result separately on genuine openings. Training, recovery, source export and the existing streaming implementations remain unchanged.

## Separating the same audio with a quiet backing of each polarity

The optional `stemgenrt.balanced_backing.separate` experiment accepts a 153,600-frame stereo excerpt at 44.1 kHz and a callback that renders independent four-stem estimates. Use this procedure on unmodified float32 input with fresh recurrent state for every call. Its only backing signal is a fixed 120 BPM synthetic pattern at −40 dBFS RMS. The pattern has no designed content below 500 Hz.

Let `B(x)` denote the Bass output and `c` the fixed backing. Use double precision for the arithmetic after the separator calls. Define the proposed Bass by

```text
centered = (B(x+c) + B(x-c) - B(c) - B(-c)) / 2 + B(0)
bass = float32((B(x) + centered) / 2)
other = x - ((drums + bass) + vocals)
```

The implementation evaluates differences between corresponding signed replays before taking the mean. Keep the original Drums and Vocals. An affine separator cancels to the original Bass up to roundoff. A phase-scrambled control matches the power spectrum and stereo cross-spectrum. A control using known Drums and Vocals is a diagnostic and needs reference stems. Other controls isolate gain, averaging, subtraction of the response to the backing, and blend strength.

Run `python -m stemgenrt.balanced_backing_evaluation` with `--plan`, `--sha256`, `--output`, `--evidence` and `--evidence-sha256`. The evidence is the verified mirrored-phase result. Use the same authenticated model files and training excerpts. The experiment checks all 1,260 unmodified outputs and errors, then compares the last registered 31,744 scored frames. For each of 70 training artists, pool errors over both excerpts before taking dB differences. Measure solo and missing sources, overall quality and the absolute effect on the largest leaks separately. For the numerical check, rebuild all six candidate inputs with the frozen ONNX graph and compare each underlying output plus the combined estimate against CUDA.

No parameters or default playback settings change. This pilot measures effects on short training excerpts. Independent complete songs, resource use and listening tests remain separate evaluations.

## Testing an alternative Bass history at a marked edit

The optional `stemgenrt.estimated_history_evaluation.marked_estimate` diagnostic takes a frozen Bass specialist and one stereo CUDA excerpt. The edit marker is fixed at sample 90,112. The first pass estimates the previous hop. Align that estimate with the physical recording, subtract it from the earlier audio and fade the subtraction away during the 1,024 samples preceding the marker. Replay from initial state. Both histories observe identical audio from the marker onwards.

Compare the estimated Bass RMS over 3,968 samples just before the fade with 3,968 samples immediately after the marker. If the earlier RMS is below −60 dBFS, retain the original. Otherwise use a continuously varying blend. A fall to one quarter of the earlier RMS or lower allows a 50% blend, and three quarters or higher keeps the original. Score 88,200 frames beginning at position 94,336. A cosine transition with exact endpoints spans 256 samples at each boundary. The candidate does not consume a source reference.

Run `python -m stemgenrt.estimated_history_evaluation` with `--plan`, `--sha256` and `--output`. This requires the authenticated paired-history comparison, the same training excerpts, the frozen specialist files and CUDA. Reproduce both earlier controls for all 69 Bass artists and add the original unedited continuation. Use independent state for the alternative pass. Keep the original Drums and Vocal outputs, then recompute Other from the same physical input.

Compare the full candidate with matched output levels in each 128-sample hop, global state replacement alone, attenuation or silencing of the preceding mix, an ungated average and the earlier true-source intervention. A true-history pass is diagnostic only. Score the first half second and the remaining 1.5 seconds separately. Both artist groups must pass all checks.

This is a three-specialist experiment on previously seen training material with known edit positions. The marker does not imply reliable event detection. No optimizer, parameter update, change to the five-call playback path or change to the deployment defaults is involved.


## Learning when to remove a cancelling Bass component

The five-call separator can return a sound in Bass and its negative in Other. They cancel when the stems are recombined. In ordinary music this can also happen when two real instruments overlap. This offline study trains two small networks to decide how much of that component to remove. The existing specialists, the deployment defaults and the trained models used for playback stay frozen.

### Signal and constraints

On each complete 2,048-sample stereo block, let `x` be the dry input, `b` the Bass estimate and `o` the reconstructed Other. Use both channels together with a raised cosine weight `w` over the first and last 128 samples. Remove the weighted projections of `b` onto the span of `x` and `b + o`. Call the remaining component `u`. For a predicted coefficient `g` between zero and one, the proposed Bass change is `-g w u`. Drums and Vocals bypass this step and Other is reconstructed from the dry input.

In exact arithmetic the component of Other outside the same span is `-u`. The change in each of the four squared distances from Bass and Other to silence and to the dry input is `-2g sum(w u²) + g² sum(w² u²)`, which is nonpositive. The code checks all four distances again on the returned float32 signals and keeps the original block if any distance increases. The last partial block stays unchanged. These bounds protect a target equal to the full input or silence over the block. They do not bound the error on a general mixture or each 128-sample hop. A mistaken estimate that exactly copies the entire input has no perpendicular component to transfer.

### Fitting and data

Start with the registered data schedule from the reference-weighted rhythm study. Use four disjoint excerpts from each of 70 fitting artists with 88,064 samples of history and 65,536 scored samples. Each excerpt gives the ordinary recording, separate Other and Bass solos, a Bass mute and an Other-dominant mix with all backing signals at one eighth amplitude. The same five-call system renders all five inputs. Only fitting uses their references to compute training gradients.

Both heads receive input level, relative signal energies and inter-signal correlations. The acoustic head also receives stereo side energy and power fractions below 150, 250 and 1,000 Hz. Those feature columns are masked in the level control. Both use the current block and the average over up to four neighbors on each side. Weight initialization and batch order match. Each network has 3,201 parameters and outputs one coefficient per block.

For residual error `e` and unit transfer `h`, the change in error energy is `2g dot(e,h) + g² dot(h,h)`. Other uses the opposite transfer. Divide each source's total change by its original error energy plus 0.005 times the input energy, with a floor of 1e−9. Average the two source costs. Weight the five input conditions in the order above by 1, 0.10, 0.05, 0.35 and 0.75. The differentiable objective uses unrounded transfers. Evaluation includes rounding and the block fallback.

Run the experiment with an authorized CUDA device and a plan that binds the earlier training schedule, baseline measurements, source, frozen models and input data.

```bash
python -m stemgenrt.perpendicular_bass_evaluation --plan "$PLAN" --sha256 "$PLAN_SHA256" --output "$OUTPUT"
```

Training uses AdamW for 1,120 updates on two artists per step. The learning rate and weight decay are both 0.001. Clip each head's gradient norm at one and use exponential moving average weights with decay 0.98. The first two updates and every fourteenth update are saved atomically. The second CUDA step is also repeated from the first checkpoint and must reproduce the parameters, optimizer state and metrics. After an authorized restart, the training cache is regenerated and verified against its digest before restoring the cursor. Completed assessment records are verified before reuse. A GPU failure stops the experiment.

### Assessment and inference

Reproduce all nine physical inputs on two earlier excerpts from each of 40 studio and 64 commercial artists. The input digests and four baseline error energies must match. Compare the unchanged system, fixed strengths of 0.25 and 1, the level control and the acoustic model. Pair the two excerpts before computing artist statistics. The decision in `perpendicular_bass_metrics` checks leakage, genuine solos, ordinary music, missing-source inputs and high-frequency Bass errors separately in both groups. Additional checks compare the acoustic model to each simpler option.

For research inference, load the checked moving average with `perpendicular_bass_training.deploy`. Pass its acoustic head, the dry stereo input and the original four source images to `perpendicular_bass.apply_offline`. The function processes bounded chunks with overlapping context. Future context makes this an offline experiment. The artists were separated from fitting by artist and track identifiers. This development material has been inspected before. Fresh music, listening, native parity and performance measurements are necessary before considering playback changes.


## Checking both the input and the Bass estimate before attenuation

A five-call estimate that incorrectly copies a broadband accompaniment can be close to the complete dry input. The perpendicular transfer then has very little to work with. This separate offline experiment allows a direct reduction in Bass. It tests the cost on true Bass and on the residual Other explicitly. It has no general guarantee of preserving either target.

On each complete 132,352-sample stereo interval, measure the low-frequency share of the dry input and the original Bass estimate separately. Use an 8,192-point periodic Hann analysis at 44.1 kHz with a 4,096-sample hop. Start with a frame centered at sample zero, pad both ends with zeros and keep the 33 centers within the interval. Combine both channels. Use bins 0 through 46 for power below 250 Hz and count the two frequency signs for every non-DC bin below Nyquist. A silent estimate cannot trigger a spectral warning.

The primary rule requires a dry level of at least −50 dBFS RMS and less than half the power below 250 Hz in **both** signals. It halves Bass with 512-sample raised cosine transitions. Keep Drums and Vocals and reconstruct the residual Other. The four controls require only the dry warning, only the Bass warning, both warnings with one quarter amplitude, or the dry warning with flat half amplitude and no edge transitions. The unmodified system supplies all baseline errors. These fixed rules have no new fit, optimizer or checkpoint.

The earlier five-call study provides two previously analyzed development excerpts per artist. Preserve the history and evaluate exactly the earlier interval from sample 88,064 through 220,415. Require matching input digests, reference energies and baseline error energies for all nine physical inputs per passage. A second check verifies the old frequency warning counts, the costs of uniform attenuation and exclusions established independently from reference error energy.

Run the diagnostic with a bound research plan and its digest.

```bash
python -m stemgenrt.bass_spectrum_evaluation --plan "$PLAN" --sha256 "$PLAN_SHA256" --output "$OUTPUT"
```

The module checks completed artist records before reuse. It pools eligible excerpts per artist and reports effects and 20,000 paired resamples per catalogue. The decision requires fewer Bass errors on isolated Other, safeguards for unedited music and all physical controls, at least four of the fourteen known high-leakage passages flagged and no true Bass or known high-cost warnings. The study uses previously inspected music, so it cannot establish generalization.

For research playback, `bass_spectrum_agreement.apply_blocks` starts its block grid at the supplied input origin and leaves any incomplete tail intact. The rule sees about three seconds of audio at a time. The flat control can create discontinuities. No model download, host integration or playback default changes with this comparison.


## Hold Drums fixed during offline protection

This optional study starts with the released three-start render. It uses the same trained reverse pass and the same nine band gains as the 1,024-sample inward guard. Its purpose is to find out whether protecting the released Drums waveform exactly can preserve the benefit for Bass, Vocals and Other.

### Training and recovery

Use the existing independent specialists, their training objectives and the original reverse-context training recipe in `reverse_context_fusion_training`. The original CUDA procedure estimates the band gains on 64 training artists with natural, isolated and missing-source inputs. Its saved statistics and exact playback endpoint are required. The new protection step has no fitted parameters or optimizer. The new comparison does not alter any checkpoints, source sampling, training schedule or streaming state.

The evaluation plan binds the earlier held-artist plan and result, its independent check, the validation and training manifests, all model files and both excerpt offsets per artist. It requires the same CUDA runtime and checks the earlier released, raw, older protected and inward protected waveforms, errors and bounds before interpreting any new measurements. An identity-only plan cannot execute the comparison. A stop request interrupts work between physical inputs. Completed artist records have a content digest and include the method, input and model identities. A newly authorized run may use those records after validation.

### Playback and evaluation

`fixed_drums_protection.protect` accepts a stereo float32 input and four-source float32 banks in Drums, Bass, Vocals and Other order. Pass the original fourth-pass proposal for modes `fixed` and `unrepaired`. The `after` control instead expects the existing inward-protected result. All modes retain the released Drums exactly and reconstruct Other by subtraction. A final partial block is padded for protection and trimmed on return. Use `render_fitted` for an offline call with the released separator and the learned reverse gains.

The primary method protects the three movable sources together. Its safety margin uses a projection onto the input and their sum. If an output fails a bound after rounding, try a representable step in Bass and Vocals, a shared residual step, then a fraction of a step of the rounded sum. The last option changes only Vocals when recomputing Other. A block is accepted only after all eight original distance checks pass. A failed recovery returns the released output. The comparison tracks every block that changed through recovery.

```sh
python -m stemgenrt.fixed_drums_evaluation --plan "$PLAN" --sha256 "$PLAN_SHA256" --output "$OUTPUT"
```

On each of 104 development artists the evaluator scores two stereo excerpts, each with one natural mixture, four isolated sources and four physical mutes. It repeats 18 CUDA inputs and checks the entire repeated record. It pools the two cuts before converting to dB, uses the original source activity threshold, and calculates intervals from 20,000 paired artist resamples. Studio corpora get equal weight. Commercial strata get their share of eligible artists.

Both catalogues must gain at least 0.010 dB against the released system with a positive lower confidence bound. Against the existing inward guard, the four-stem change must average at least −0.001 dB and its lower confidence bound must be at least −0.003 dB. Enforce the individual stem floors, physical controls, coverage and minimum count of changed blocks in `fixed_drums_metrics`. This screen uses previously inspected material. It cannot qualify a new release, confirm native playback or change real-time latency.


## Check for Bass duplicated into other stems on complete files

This optional offline experiment looks for a mix where the Bass estimate already follows the entire input closely, yet residual Other still carries substantial energy. On a Bass solo this can happen when the extra Drums and Vocals cancel against Other. A global reduction of those two sources might also erase genuine quiet music. Test both effects on the same recordings.

### Training, inputs and recovery

Use the existing independent Drums, Bass and Vocal models, the conditioned Bass pass and the trained residual Vocal correction described above. Retain their original training manifests, normalization, loss settings, checkpoints, recovery procedure and export path. This experiment makes no parameter or optimizer updates. Its three sample origins are 0, 43 and 85. Each starts with fresh state. Combine the aligned estimates using the existing offset weights of one half, one quarter and one quarter.

The plan binds the earlier whole-song schedule and catalogue proof, all model and evaluation inputs, the development manifest, complete audio identities and study rule. Scoring uses one registered CUDA device. A stop or device failure leaves completed input records intact. A separately authorized playback may reuse those records after checking their hashes, plan and source identities. The public training, export and streaming defaults are unchanged.

### Playback and interpretation

`whole_file_bass.profile` takes stereo float32 audio, four aligned sources in Drums, Bass, Vocals and Other order, and a device. Supply a complete recording. Power is summed over both channels. The frequency check uses a periodic 8,192-sample Hann window and zero extension. Centers start at sample zero and advance by 4,096 while strictly inside the recording. Double the interior FFT bin powers and count bins strictly below 250 Hz.

Under the primary rule, require all four conditions.

- The input RMS reaches −50 dBFS.
- At least half the spectral energy lies below 250 Hz.
- The squared distance between Bass and the dry input is at most 0.1% of dry energy.
- Other energy exceeds 10% of dry energy.

If selected, apply `quarter` to the recording, keeping Bass fixed, scaling Drums and Vocals to one quarter and reconstructing Other with the original float32 subtraction order. Otherwise use the unmodified output. Two controls change only the Bass distance limit to 1% or 0.01%. The evaluator stores a common trial waveform digest and errors for the loosest selection. Each arm uses its own decision to choose between that trial and the baseline.

```sh
python -m stemgenrt.whole_file_bass_evaluation --plan "$PLAN" --sha256 "$PLAN_SHA256" --output "$OUTPUT"
```

Measure 14 development recordings. Each contributes the natural mix, four solos, four physical mutes and twelve Bass mixtures with the same recording's Drums or Vocals. Scale the backing to −20, −30 or −40 dB relative to Bass RMS and test each sign. Keep the original timing and stereo image. Replay the first Bass solo and both −30 dB Vocal mixtures from scratch and compare the entire records.

At least three Bass solos must initially exceed the Other limit. Clear at least half of these and reduce pooled Other energy by at least 1 dB. Preserve all Bass samples and residual identities. Leave every other standard input and the −20 dB pairs untouched. Require an active second for each −20 dB pair. Fail on a backing error increase above 0.05 dB over a file or above 0.25 dB on any full second reaching −60 dBFS RMS in that source. Include partial tails in file totals only. The test uses previously inspected development music. It cannot establish streaming suitability, native parity or release quality.


## Test polarity at the three offline offsets

The primary method in `stemgenrt.offset_polarity.separate` uses the released three starts and weights. Invert both channels before padding the 43 and 85 sample starts with zeros. Keep the zero start unchanged. Render each stream from a fresh state, crop its padding and undo its sign. Mix the three foreground estimates with weights 1/2, 1/4, 1/4 and recompute Other as the exact float32 residual. A response that stays the same for either polarity tends to cancel after sign restoration if it changes little across offsets.

`views` uses six distinct renders to compare the primary method with the original single pass, the released and equal-weight triples, the opposite assignment, the all-inverted triple and two averages across signs. The paired average uses only the zero start. The six-pass average uses both signs at every offset. These extra methods are diagnostics. The primary method needs only three renders.

```sh
python -m stemgenrt.offset_polarity_evaluation score --plan "$PLAN" --sha256 "$PLAN_SHA256" --output "$OUTPUT"
```

Use the same 140 training excerpts, 70 artists and nine physical inputs per excerpt as in the mirrored-phase experiment. On one CUDA device, compare every original, released and equal-weight waveform hash and error with the earlier records. Measure frames 120832 through 152575 of each stereo 153600-frame input. Require exact mixture residuals and complete native comparisons for the natural, Bass solo, Vocal solo and Vocal mute inputs at indices 0, 64 and 92. A separate CUDA-hidden worker renders the frozen ONNX graph. Reject any sample difference greater than 0.00002 plus 0.0002 times the absolute CUDA value on any method. Recheck both waveform hashes and scores on all 27 shared native controls.

Pool squared errors over each artist's two excerpts, then compare the mean of the four per-stem dB changes. Evaluate the studio and commercial groups separately with 20,000 paired artist resamples. In both groups the primary method must beat the released triple by at least 0.010 dB and the equal-weight triple by at least 0.005 dB, with both lower 95% confidence limits positive. Against the released triple require at least 60% wins. No stem mean may lose more than 0.010 dB. Each solo or mute may lose at most 0.030 dB on average and 0.50 dB on any artist. Require at least 20 eligible artists in each check. This training-panel screen makes no optimizer updates and cannot qualify a model for deployment.


## Continue failed four-stem certificates with bounded adjustments

The earlier one-step repair can still return the three-pass baseline on some rejected 1,024-sample blocks. `stemgenrt.bounded_rounding.protect` preserves every earlier acceptance and handles only the remaining rejections. Compute the same first inward proposal, then try at most eight small adjustments. The primary method uses the excess squared energy of each failed silence or solo constraint divided by the current squared distance to that center. Move the estimate along the direction that reduces this error. Share the contribution of Other across the three foreground stems because the last output is reconstructed by subtraction. The control repeats the earlier one-step update with residual rounding.

Require the exact float32 reconstruction of Other, all eight original squared-distance bounds and a maximum move from the first inward proposal of at most 2⁻²⁰ on every sample, including Other. This limit applies to the additional rounding adjustment. The total change from the three-pass baseline can be larger. Fall back to the previous result when no attempt succeeds. The evaluation independently compares both squared distances using exact integer arithmetic on each newly accepted stereo block.

Use `stemgenrt.bounded_sources.prepare` in a separate ONNX process with CUDA hidden. Supply the original rounding plan, the frozen rule and the index of the requested input. Verify the input and the four native estimates against the original records. Keep one complete waveform plus the indices, decisions and alternate values at rejected blocks. Include the returned metadata in the authenticated reference header. Send each bank in the registered order using `bounded_sources.transfer` and close the pipe after the tenth input.

```sh
python -m stemgenrt.bounded_rounding_evaluation --plan "$PLAN" --sha256 "$PLAN_SHA256" --output "$OUTPUT" < "$REFERENCE_STREAM"
```

The evaluator requires the original CUDA device, the frozen graph and matching control records. Compare all 838,704,400 values per method, including partial tails. Count every combination of agreement and disagreement over the original protection, the first repair, the repeated-step control and the primary method. Reproduce the earlier hashes and error totals for all shared controls. A sample is outside tolerance when its absolute difference exceeds 0.00002 plus 0.0002 times the absolute CUDA reference value. Require zero exceptions, no regressions and at least one corrected location against the first repair.

The ten input conditions include two clean controls and eight previously observed failures with matching unprotected outputs. Cases with earlier upstream discrepancies need separate investigation. This comparison makes no parameter updates, changes no playback defaults and cannot qualify a deployment.


## Reflected opening for offline playback

`stemgenrt.reflected_opening.offline` accepts a stereo float32 mixture and a separator that resets for each call. The optional warm-up uses 32,768 stereo frames of lookahead at 44.1 kHz. Read them backward, forward and backward again, repeating the endpoints exactly. Prepend these 98,304 frames to the unmodified input, render once and discard the added frames. The extra processing is fixed per file. No reference stem or earlier recording enters the candidate.

At the default file boundary, process short files normally. With `after_silence=True`, require exactly zero samples on both channels throughout the first 131,072 frames and at least 32,768 frames afterward. Leave that prefix silent and apply the warm-up at the specified boundary. A shorter lead-in or even one nonzero sample in the designated prefix keeps ordinary rendering. The function never searches for an onset.

```python
from stemgenrt.reflected_opening import offline

stems = offline(mixture, separate)
```

### Training-panel comparison

```sh
python -m stemgenrt.reflected_opening_evaluation --plan "$PLAN" --sha256 "$PLAN_SHA256" --output "$OUTPUT"
```

Use the original leading-silence training schedule with 140 excerpts from 70 artists and nine physical inputs per excerpt. Keep the final 55,296 stereo frames identical. Check all 5,040 earlier predictions, including their output hashes and interval errors. Compare the primary reflection with three forward repeats, three reverse repeats and a single reverse prefix. The actual earlier recording is a diagnostic only. Preserve the exact mixture residual on each complete input.

Pool stereo energies from both excerpts before scoring each artist. Measure the first 4,096 frames, frames 4,096 through 22,527 and frames 22,528 through 54,271 separately. Report the intended channel error, combined spill and joint error on each active solo. Report individual absent-source errors and the average over all four active stems in natural mixes.

Against a fresh start, require a mean gain of at least 0.50 dB on ordinary openings in both domains, at least 60% wins and a positive lower 95% bootstrap limit from 20,000 artist resamples. Require 0.50 dB improvement on both Bass solo accuracy and spill at onset, at least 20 eligible artists, and no mean loss over 0.03 dB on any interval. Each solo, omission and leakage check allows at most 0.50 dB loss on its worst artist. Apply the original retained-silence criteria separately and require both screens to pass. To attribute additional value specifically to reflection, require 0.10 dB improvement over each alternative warm-up in both groups.

CUDA performs the main evaluation. A CUDA-hidden worker renders the existing native ONNX graph for 48 paired comparisons. Reproduce all 36 earlier controls, including the known retained-silence discrepancy. Count that discrepancy in the full report. Require zero exceptions on the new reflection and fresh start at absolute tolerance 0.00002 plus 0.0002 times the absolute CUDA value. This experimental option leaves the training pipeline, weights and playback defaults unchanged. It cannot establish release readiness.


## Bass state crossover

`python -m stemgenrt.bass_state_crossover_evaluation --plan PATH --sha256 DIGEST --output DIRECTORY`
is a CUDA diagnostic for a host playback discrepancy. It needs the original paired
origin records, two complete audio inputs, the aligned native comparison windows
and authenticated native Bass states. These machine-specific inputs remain
outside the distribution. No optimizer or model update runs in this diagnostic.

Reproduce the original four-stream schedule and all three aligned estimate
hashes for each recording. Replay the 43-sample start with both Bass paths in
the original batch. Check that both paths match the unmodified output exactly
through block 75. Each checkpoint includes one 128-sample priming hop followed
by an integer number of 32,768-sample blocks. The dry histories must match.

For each of six starting points, exchange any subset of the first path's
two local states, two global states and synthesis tail. Retain all 32 subsets.
Bit zero selects the first local layer. Bits one through four select the first
global layer, second local layer, second global layer and tail in that order.
Leave the second path untouched and require it to repeat exactly. A change
to the overlap tail alone must have no effect beyond one emitted hop.

Measure stereo samples in blocks 72 and 73 on the unpadded timeline.
Use the original CUDA magnitude in the absolute plus relative tolerance
for every comparison against the fixed native output. Store packed exception
locations, corrected and new counts, and numerical error. Average marginal
reductions over all 120 insertion orders to describe interactions. Decide
the primary comparison using only the four recurrent states at the last
boundary. A positive result requires a net reduction of at least 90% with
new exceptions limited to 1% of the original count and none on the control.
This comparison concerns one internal estimate in a selected time range.
It provides no separation score or deployment qualification.


## Checking where a Bass correction goes

`python -m stemgenrt.bass_destination_evaluation --plan PATH --sha256 DIGEST --output DIRECTORY`
compares six decisions on matched five-call outputs. The research command
requires a CUDA device, archived controls and the same immutable joint
checkpoint as the rhythm comparisons. No optimizer runs. An interval in
the evaluation covers 132,352 stereo samples after 88,064 warm-up samples.
The user of `stemgenrt.bass_destination.apply` supplies an aligned interval
and a callback that warms the joint reference on the real preceding audio.
Leave incomplete trailing intervals unchanged. All inputs use float32.

The spectrum rule proposes reducing Bass to quarter amplitude with tapered
edges and rebuilding Other from the mixture. Changing the residual can move
a leakage problem from one output to another. The primary decision therefore
also requires that Bass holds over 10% of input energy and that the proposed
Other moves no further from the input. If Other becomes louder, a second
frozen estimate must place at most 1% of input energy in Drums and Vocals
combined. Use the sum of their energies, which avoids phase cancellation.

The diagnostic calls the joint reference twice on each qualifying large
proposal to check repeatability. It compares the exact original and proposed
waveforms with the earlier spectrum study and reports the effects of five
alternate decisions. The controls include using both distances alone and
replacing the joint estimates with existing five-call outputs.

Require at least four actual repairs, no individual increase in Other error
on active non-Bass solo cuts and the earlier artist-level requirements.
Only recommend the additional joint pass for further evaluation if the
primary succeeds and both simpler guarded controls fail. These recordings
informed the rule. The screen cannot establish release eligibility.



### Complete recordings with Drums held fixed

The optional evaluation in `stemgenrt.fixed_complete_evaluation` uses the
same four passes and nine band gains as the earlier backward-pass experiment.
The weights still come from `reverse_context_fusion_training`. The input
renderer, data selection, registration, recovery, export and inference paths
are included with the training code. No additional fit is performed.

The study uses 157 ordinary full recordings. It measures all 40 studio,
64 commercial and 53 external songs. Each CUDA render must reproduce the
archived per-channel digests, errors and protection counts for all five
earlier versions. The fixed version keeps the released Drums samples
throughout protection. Other is the exact subtraction residual. The first
recording in each group is played again and the complete result must agree.

Each record also stores a little-endian float64 matrix encoded as base64
with a SHA-256 checksum. The 17 columns are mixture energy, four target
energies and four squared errors each for released, earlier protected and
fixed playback. Columns within a group follow Drums, Bass, Vocals, Other.
Only full 32,768-frame windows count toward local loss rates. A partial
tail contributes to every full-song statistic, waveform digest and bound.

Run a registered evaluation with the original data, source manifests, frozen
endpoints and historical CUDA controls available at their bound locations.

```sh
python -m stemgenrt.fixed_complete_evaluation --plan "$PLAN" --sha256 "$DIGEST" --output "$RESULTS"
```

The plan fixes the GPU UUID, runtime, model hashes and stop paths. A restart
requires explicit GPU authorization. Only completed, verified records under
the same plan are reusable. A successful development test cannot qualify a
package or change the released separator. Native agreement, solo and mute
behavior, and listening remain separate assessments.


### Learning when to use the backward pass

This optional offline study lets the Bass and Vocal gains vary with the
audio. Each input goes through the same three forward passes and one
backward pass. The separator weights stay frozen. The CUDA fit learns
the coefficients in `stemgenrt.disagreement_fusion`. The released Drums
samples stay fixed and Other is the exact subtraction residual.

In each stereo band of a 1,024-frame block, let E be the squared energy
of the backward estimate minus the released estimate. Let V be four
times the squared energy of the original forward estimate minus the
released estimate. The weight is V / (V + E + floor), with a floor of
1e-8 times dry energy plus 2e-12 per frame. We interpolate between block
centres and hold the edge values, including the centre of a short final
block. The weight selects a blend of two learned gains in each of three
bands per stem. Gains range from 0 to 0.5. Controls use one constant gain
per band or replace V with 1% of the dry energy. All three methods pass
through the same eight solo and mute checks on every block.

The training set has one crop from each of 64 artists. The loss gives
70% weight to the natural mix and 5% each to six physical solo and mute
inputs. The quadratic objective includes the error in Other. Its ridge
penalty per endpoint is half the constant-gain penalty so that identical
endpoints have the same total penalty as one constant gain. The fit first
reproduces the original nine-coordinate CUDA statistics. Each bounded
solution must satisfy the projected gradient tolerance of 2e-10.

Use the registered plan with its frozen source, data, original training
state, historical playback and comparison records. Run these commands
in order on the registered CUDA device.

```sh
python -m stemgenrt.disagreement_fusion_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RESULTS"
python -m stemgenrt.disagreement_fusion_training replay --plan "$PLAN" --sha256 "$DIGEST" --output "$RESULTS"
python -m stemgenrt.disagreement_fusion_evaluation --plan "$PLAN" --sha256 "$DIGEST" --output "$RESULTS"
```

Fit saves a checkpoint after each complete artist. After an authorized
restart, the same fit command checks the plan and saved statistics before
continuing. Replay starts from zero and must reproduce every artist digest,
the final checkpoint and all three solutions exactly. Evaluation requires
that replay and authenticates each completed artist before reuse. A GPU
failure ends the run and leaves the last completed checkpoint in place.

Two cuts per artist and nine physical inputs per cut give 1,872 comparisons
on 40 studio and 64 commercial artists separate from training. The first
cut in each panel is repeated. Both panels must clear the paired thresholds
of +0.010 dB over released playback and +0.003 dB over the earlier fixed
Drums version with positive lower confidence limits. Each panel must also
beat both fitted controls and pass all per-stem and protection criteria
in `disagreement_fusion_metrics`.

For experimental whole-file playback use `render_fitted` with a fresh-state
separator callback, the matching method name and its coefficient vector
from `endpoint.json`. The renderer includes adjacent blocks for interpolation
and the filter context around each chunk. This study reuses development
artists. A positive result still needs independent validation, complete
recordings, native parity and listening tests before release.

## Communication between the live specialists

The experimental `specialist_exchange` modules take the released independent
Drums, Bass and Vocals EMA checkpoints. The three original recurrent stacks,
mask decoders and Drums waveform branch stay frozen. Other stays the exact
residual of the delayed stereo input. There is no fourth pass or future
analysis.

On the final recurrent layer of each frequency band, learn a projection to
32 private values and two messages of eight values each. The local control
retains both messages. The current arm sends each message to one of the other
two specialists. The previous arm sends the same information one hop later
and stores the 912 outgoing values as a fourteenth streaming state. Route
by overlap on the 513 common frequency bins, accounting for the 17 Bass
bands and 20 Drums and Vocal bands. A separate network for each receiver
modifies the features entering its original mask decoder. Corrections are
zero initially. All three arms have 28,704 trainable parameters.

### Training and recovery

Use a private, checksum-bound study plan. It identifies the three original
EMA files, studio manifest, commercial source recordings, training and
evaluation addresses, deterministic CUDA runtime, artist exclusions and
source inventory. The original crop recipe is checked by hash. This specific
experiment requires those private inputs. Keep all records outside source
distributions. Expose the single registered GPU and use the plan's workspace
setting. Run each stage only with an authorized GPU reservation.

```sh
python -m stemgenrt.specialist_exchange_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.specialist_exchange_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
```

Use the same 280 training excerpts for every arm. Pair each ordinary
mixture with one genuine isolated or muted input. With 88,064 samples of
prior audio, measure 65,536 samples per cut, including the true preceding
analysis frame and synthesis overlap. Cache frozen features on CUDA for
the 560 physical inputs. Each update draws two artists. Optimize log
relative squared waveform error with a 15% compressed complex spectral
term. Ordinary examples receive 80% weight. Scale each error against
the same unmodified baseline with a floor relative to input power.

Take 1,120 AdamW steps per arm. Keep the final exponential average.
Atomic recovery files include all three students, Adam moments, moving
averages, cursor, histories, RNG, backend configuration and feature hashes.
With a new GPU reservation, rerunning the fitting stage on an unfinished
study verifies the regenerated cache before restoring the last committed
step. Steps 2 and 561 are each replayed on all three arms to compare exact
post-update states. No CPU optimization fallback is supported.

### Development comparison

Use 40 studio and 64 commercial artists disjoint from the adapter training
artists. These recordings were used in previous research. Test two passages
per artist under 11 conditions, including eight solo and missing-source
controls. Compare the same samples with ordinary history, a reset, and a jump
from the other passage. Measure the first 4,096 samples separately.
Use a paired artist bootstrap with equal stratum weights. The primary
current-hop arm needs a four-stem mean gain of 0.2 dB over release and
0.05 dB over local on both panels, with positive lower confidence limits.
The screen also checks stem means, win fraction, cues, controlled changes,
coverage and added dense operations. Report the previous-hop arm separately.

### Experimental export

```sh
python -m stemgenrt.specialist_exchange_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm current --destination "$NEW_GRAPH"
```

The FP32 graph processes one 128-sample hop at 44.1 kHz. Preserve all
returned states for the next hop and reset them on a discontinuous seek.
Flush with one zero hop and remove the initial 128-sample graph delay.
The local and current graphs have 13 states. The previous graph adds
`pending_messages`. The architecture keeps the 256-sample synthesis-frame
latency target. The current-hop graph requires cooperation before decoding,
so independent host partitioning and timing have to be verified separately.
The previous-hop graph permits delayed messaging but still requires explicit
host support. No default model, downloader or production graph is changed.

## Resolve competing source masks at the same stereo frequency

Use the three independent EMA checkpoints at 44.1 kHz. Each specialist
already predicts a complex stereo mask for every one of 513 bins. Before
the original synthesis, project the four mask components and four level
and stereo cues from the shared mixture to 16 features. Add a learned
bias for each of the original 20 short-analysis bands. Every feature
used by the readout belongs to the current bin and frame.

- `local` uses the 16 local features in each specialist.
- `joint` keeps eight features and receives four from each peer.
- `open` uses the same messages and removes the gate described below.
  Its comparison with `local` changes both communication and gating.

Each receiver predicts a stereo complex correction with component
magnitudes bounded by 0.25. The local and joint models scale each
channel by twice the distance to the nearer of a zero and a unity
mask, capped at one. Exact zeros and ones stay fixed in those masks.
This is a property of each complex mask. It gives no guarantee about
waveform leakage, particularly across overlapping frames or in the
separate Drums waveform branch. The final projection starts at zero.

All three versions add 2,412 parameters and 689,472 dense multiply-adds
per hop. This count excludes pointwise operations and scheduling.
The default release and original recurrent states stay unchanged.

### Fitting and recovery

Use a checksum-bound plan that includes the earlier band experiment's
training inventory, excluded passages, source hashes, parent checkpoints,
physical material and runtime. The specific data and weights are private.
Use the reserved CUDA device for both stages and the same output directory.
The plan digest covers all data addresses and their complete order.

```sh
python -m stemgenrt.mask_competition_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.mask_competition_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
```

Use 16 disjoint new excerpts per artist, excluding all 280 prior
training intervals with their warm-up. The 1,120 new excerpts cover
175 recordings and 70 artists. Each update has two ordinary mixtures,
one isolation or mute, and one two-artist transition. Each of the three
artists in that update is distinct. Apply equal-power gains to the stored
masters and their corresponding targets, or switch 63 samples into the
scored region. Keep all 88,064 preceding samples and score 65,536 samples.
The original objective gives 80% to ordinary mixtures and 10% each to
the source control and transition, with the same 15% spectral term.

Cache one of the four shards at a time on CUDA. Use four passes per shard,
2,240 AdamW updates per model, an 80-step ramp to 0.004 and cosine decay
to 0.0002. Score only the final exponential averages. Checkpoints include
student and average weights, optimizer moments, random state, cursor,
batch history and a digest of every shard used so far. An authorized
resume verifies the stored receipts and regenerates the current shard.
Verify the next update at step 2 and again at step 1,121, just after the
change from the second to the third shard.

### Evaluation and deployment

Apply the same original-music, isolation, mute, reset and jump tests as
in the band experiment. Additionally pair the 104 development artists
within strata, giving 20 studio and 32 commercial pairs. Test both
directions on distinct passages. Use an equal-power fade over the full
scored excerpt and an abrupt cut 63 samples into the first block, with
uninterrupted state. Inputs come from separate master recordings.
These transitions are synthetic and have no beat alignment or limiter.

Pool both directions before computing the four-stem gain. Resample whole
artist pairs within their groups. In addition to the original +0.20 dB
release and +0.05 dB local thresholds and regression checks, require
+0.10 dB during fades and no mean loss after cuts on each panel. Limit
loss over the first 4,096 samples to 0.02 dB in both conditions. Require
at least ten eligible pairs per panel and two per stratum. Report the
open arm as a separate diagnostic. No development score approves a release.

```sh
python -m stemgenrt.mask_competition_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --destination "$NEW_GRAPH"
```

The FP32 export uses the same 13 states, 128-sample graph delay and one
flush hop. Continue all states across adjacent blocks and reset them
for a fresh seek. This design needs all three masks before synthesis.
Time the complete graph on the target host, including the cost of
synchronizing the three specialists, before considering a plugin change.

## Protected Drums and residual Other

This optional branch uses the fitted current-hop band messages. Only the
Drums specialist reads its peers. Keep the original Bass and Vocals samples,
the original Drums waveform path and the original three output masks. Decode
a second Drums mask and retain its own stereo overlap. Reconstruct Other
from the same delayed mixture after applying a Drums correction.

### Protection in the emitted hop

Taper the change over the first and last eight samples of every stereo
hop. Leave its two endpoints unchanged. For both Drums and Other, constrain
the power of the output and the power of its difference from the physical
mixture. These are the squared errors against silence and a perfectly
isolated source, respectively. They cannot identify a hidden source in an
ordinary recording.

For each constraint solve the quadratic inequality for the largest
fraction of the proposed change whose new squared norm stays within
0.06 dB of the original. Use the smallest of the four fractions. Check
the actual float32 result after reconstructing Other and fall back to the
original hop on a violation of the 0.075 dB check. Keep silence fixed.
Audit the emitted stereo hops again in float64 with a 0.08 dB limit.
This constrains leakage under specific interventions. Audition the
boundaries and measure the ordinary music and mute conditions separately.

### Training, recovery and evaluation

The protection has no learned weights. For a new fit use a registered
band training plan with the three released parents and the full training
inventory described above. The training entry point uses the original
matched local, current and previous arms, objective, CUDA optimizer,
recovery state and replay checks. Use the original band and mask evaluation
commands to generate the reference results. The transfer study uses their
frozen final EMA weights throughout and makes zero further updates.

```sh
python -m stemgenrt.protected_drums_training --band-plan "$BAND_PLAN" \
  --sha256 "$BAND_DIGEST" --output "$BAND_RECORDS"
python -m stemgenrt.protected_drums_evaluation --plan "$TRANSFER_PLAN" \
  --sha256 "$TRANSFER_DIGEST" --output "$TRANSFER_RECORDS"
```

The separate transfer plan binds both original plans, results, recoveries,
measurement files, checkpoints, source hashes, metadata and recording
addresses. The private inputs are required for reproduction. Score on
the registered GPU. Verify the original 2,496 physical cases against the
stored waveform hashes and energy reductions. Each completed recording or
pair has a compressed measurement file. On an authorized restart validate
those files and repeat the first recording and pair of every panel.

Keep the original 40 studio and 64 commercial artists. Evaluate 53 more
studio artists and 56 more commercial artists, checking for overlap with
the adapter inventory, earlier panels and reserved artists by normalized
name, title and audio hashes. Use two metadata-selected passages outside
the listed earlier comparison intervals for each additional artist.
Some recordings have been studied before. This is a transfer diagnostic
and carries no claim of a previously untouched test set.

Use all eight combinations of original and communicating Drums, Bass and
Vocals to attribute the change in Other. Average each specialist's marginal
contribution across the six possible insertion orders. Also report how often
using the tapered or protected correction would reduce the combined Drums
and Other squared error over 128, 2,048 and 65,536 samples. That last analysis
uses references after playback and cannot drive the real-time system.

Compare protected Drums with the release and a protected local-only
control. Retain the same minimum gains, artist coverage, per-stem, isolation,
mute and cue requirements. Include fades and hard cuts in both directions
for 106 artist pairs. The extra commercial collection gets equal weight per
eligible artist. Report Vocal power for its eight instrumentals even when
the reference fails the four-source activity test. Keep the protected
all-source version as a diagnostic. No score authorizes deployment.

### Streaming export

```sh
python -m stemgenrt.protected_drums_export --band-plan "$BAND_PLAN" \
  --sha256 "$BAND_DIGEST" --endpoint-sha256 "$BAND_ENDPOINT" \
  --destination "$NEW_GRAPH"
```

Keep all 14 states across contiguous blocks. Zero them together after a
seek and flush once at the end. The additional stereo overlap contains
256 floats. There is no additional lookahead. The new path adds 725,792
dense multiply-adds per hop, two inverse transforms and the sample-domain
checks. Measure the complete graph on the target host before considering
its use in a DJ application. The released models and defaults stay unchanged.

## Adaptive stereo remix filters

Use each released network once and keep all three recurrent paths frozen.
After synthesis, use the most recent band features and the original
four waveforms to predict short filters for Drums, Bass and Vocals. Each
destination can take a filtered contribution from any original output,
including the residual Other. Recompute Other from the delayed physical
mix and the three resulting estimates. Feedback of corrected samples is
excluded.

### Inputs and controls

Project each band to 16 features. Map the flattened bands of each specialist
to 48 private values and two messages of 24 values each. All arms use the
same original mid and side signals, filter taps, layer sizes and physical
features. Each of the four original waveforms supplies its level, distance
to the mix, correlation with the mix, side fraction, difference energy
and peak level. These quantities use the currently emitted stereo hop.

- `local` reads its own two messages.
- `joint` gets one message from each of the other two specialists.
- `open` uses the same peer messages as `joint` and disables the gate.

The first two arms reduce the predicted coefficients when the destination
or residual has very low energy, or any one source already closely matches
the original signal. Measure each power relative to the mix. Subtract
0.00001, clamp below at zero and divide by that value plus 0.005, then
square the ratio. Multiply the destination, residual and closest-to-mix
factors. Silence disables the correction. The previous coefficients fade
out over the current hop, so the gate does not guarantee a waveform bound.
Keep the same isolation and mute checks as in the preceding study.

For each stereo mode, apply separate coefficients at delays of 0, 1, 2,
4, 8, 16, 32, 64 and 128 samples. Cap them at 0.35 for zero delay with
progressively smaller limits for longer delays. Interpolate the responses
of the previous and current filters with a half cosine during the 128
emitted samples. Store 1,024 original samples and 216 coefficients in two
additional states. The initial filter outputs are zero.

### Training and evaluation

Use the exact 1,120 ordinary excerpts, source interventions, two-recording
transitions and ordering of the stereo mask competition. Keep all prior
artist exclusions. In each of four shards, stream the original models on
the registered GPU and keep the preceding hop as well as all scored hops.
Restore both the prior original waveforms and the features needed to
recompute the earlier filter coefficients. Do not train on CPU.

The three arms share their initialization, AdamW settings, batches and
objective. Use 2,240 updates per arm, warm up to 0.0015 over 80 steps and
decay to 0.0001. Reduce the time-domain normalization floor from 0.001 to
0.0000001 of physical mixture power for the isolated or muted item only.
This gives more weight to controls that already had very small error.
Keep the spectral term and the ordinary and transition floors unchanged.
Keep the final EMA. Verify restored optimizer steps 2 and 1,121, including
the transition to the third shard. An authorized restart uses the registered
plan, recovery state, shard digests and complete history.

```sh
python -m stemgenrt.adaptive_remix_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.adaptive_remix_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
```

The private plan binds physical recordings, model weights, source files,
addresses and the reference results of the protected Drums study. Score all
213 artists and 106 pairs on the registered GPU. Check all 5,110 release
waveform hashes against the prior study. Compare joint filters with both
the release and local control using the same paired uncertainty, performance
and safety rules. Keep the ungated diagnostic separate. The split at 6 dB
of reference Drums power above Other describes a subset only. It has no
role in the deployed calculation or the decision rule.

### Export

```sh
python -m stemgenrt.adaptive_remix_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --destination "$NEW_GRAPH"
```

Save all 15 state tensors together between calls and clear them on a seek.
The 128-sample graph alignment and one flush hop are unchanged. The
additional 148,040 learned parameters require 281,344 dense multiply-adds
per hop, including the two time-varying filter applications. This count
excludes pointwise calculations, reductions and scheduling. Verify complete
playback latency and listen on the intended host before considering a change
to the default system.

## Conditioning stereo mask exchange on recurrent context

The three frozen separators estimate Drums, Bass and Vocals. The additional
readout sees each complex stereo mask, the carrier levels and phase cues,
and the corresponding band from the final recurrent layer. This gives a
worker access to earlier musical events through its own existing state.
The recurrent path always receives the original independent input.

For each specialist, divide the band vector by its root mean square with
a variance floor of 0.000001 added before taking the square root. Project
to 16 values without bias, apply a hyperbolic tangent and scale by 0.5.
Expand this description to frequency bins using that specialist's own
partition. Bass has 17 bands and the other two specialists have 20 each.
Add the result before the first SiLU of the stereo mask competition.
The learned frequency biases retain the original 20-band grid.

Each model keeps the per-bin taper that makes zero and unity fixed
points of the correction. Cap the real and imaginary components separately
at 0.25 before applying the tapers. For the two protected arms, also
estimate source power and power of the difference from the mixture.
Use both channels of the current spectrum, weighted by squared carrier
magnitude and normalized by total carrier power. Map each fraction to a
value between zero and one using a cubic smoothstep from 0.0002 to 0.0125.
Multiply the smaller of the two confidence values by the larger source
confidence of the two peers. An isolated active specialist therefore
retains its original mask when both peer confidences are zero.

| Arm | Per-bin messages | Frame protection |
| --- | --- | --- |
| `joint` | Eight private features and four from each peer | Enabled |
| `local` | Sixteen private features | Same three activity estimates as joint |
| `open` | Same routing as joint | Disabled |

The matched comparison measures the benefit of exchanging detailed codes
given the same activity information. The estimates omit the independent
Drums waveform branch. Overlap synthesis also retains past corrections.
Measure actual solo and mute behavior separately on the emitted signal.

### Fitting and recovery

Use the registered stereo mask schedule and 70 training artists. Preserve
the 1,120 ordinary examples, 280 solos, 280 physical mutes, 280 equal-power
fades and 280 hard cuts. Verify every source, input, artist exclusion,
parent model and prior measurement against the plan. Cache the original
masks, spectrum, Drums waveform, corresponding recurrent features, physical
input and targets on the registered GPU. Retain one extra synthesis frame
for the overlap. Rebuild all four shards from the same addresses on an
authorized restart.

Use identical initialization and example order for the three arms.
Each arm takes 2,240 AdamW updates with an 80-step warm-up to 0.004 and
cosine decay to 0.0002. Keep the stricter isolation time-domain floor from
the adaptive filter experiment. The ordinary, transition and spectral
terms use their previous normalizations. Save model, optimizer, EMA,
random state, history and cache checksums every 20 updates and at the
replay boundaries. Verify exact restart at updates 2 and 1,121. Use the
final 0.98 EMA for evaluation. Every fit and optimizer step requires CUDA.
If the registered GPU becomes unavailable, stop and retain the last
complete checkpoint.

```sh
python -m stemgenrt.contextual_masks_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.contextual_masks_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.contextual_masks_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --destination "$NEW_GRAPH"
```

Evaluate the 213 artists and 106 artist pairs from the four registered
development panels. Verify all 5,110 release waveforms against the protected
Drums evaluation. Compare per-artist natural results, control errors,
cue starts, fades and abrupt cuts against the release and private-code arm.
Keep the open arm secondary. Report the paired change against the earlier
joint mask model on the same passages. The comparison includes changes
to context, activity protection and control loss. The development panels
include recordings used in earlier analyses.

Each model adds 6,764 parameters and 772,672 dense multiply-adds per hop.
The 13 states, 128-sample graph alignment, single flush hop and physical
residual Other are unchanged. For a joint export, follow the
[worker scheduling instructions](deployment-optimization.md#parallel-synthesis-for-joint-mask-models).

## Phase agreement across the two analysis windows

A stationary note can fall between Fourier bins. The long and short
analysis windows also weight samples at different times. Comparing their
phases directly can make a constant note look like an abrupt change.
This experiment estimates what the short-window coefficient would be
if the nearby long-window peaks continued at constant pitch.

The estimator reads the existing 1,024-point mixture spectrum and the
4,096-point Bass spectrum. Both end at the current hop. For every channel
and short bin k, consider the five long bins nearest 4k, skipping positions
outside DC and Nyquist. Weight each candidate by its magnitude above 7/8
of the largest magnitude in the neighborhood, clipped at zero. Normalize
with a floor of 1e-12 added to the sum. Blending the nearly tied peaks
keeps flat-spectrum impulses from switching phase when FFT rounding differs.

For each candidate with magnitude M and neighbors L and R, approximate
the fractional offset u by 2(R − L) divided by 2M + L + R + 1e-10.
Clamp u to half a bin in either direction and use zero at DC and Nyquist.
For a candidate at long bin j, let d = j − 4k + u. Rotate its coefficient
by πu + Dd and multiply by G(1 + Au² + Bu⁴)(1 − Cd²).

* G is the ratio of the analysis window sums.
* D is 2π times the short window’s weighted mean sample position relative
  to the right boundary, measured in units of 4,096 samples.
* C is 2π² times the variance of those same positions.
* A = π²/6 − 1 and B = 7π⁴/360 − π²/6 approximate the inverse Hann response.

Let z be the weighted mean of these projected coefficients and Q their
weighted mean squared magnitude. Let x be the actual short coefficient and
P its squared magnitude. Normalize by P + Q plus 1e-6 times the mean of
P + Q across the channel’s bins and a floor of 1e-9. The level cue uses
P − Q. Signed agreement uses twice the real part of x times the conjugate
of z. The unsigned control uses twice the square root of PQ. These are
local measurements of spectral change. They do not assign a source identity.

| Arm | Information shared between windows | Per-bin messages |
| --- | --- | --- |
| `joint` | Relative power and signed agreement | Four values from each peer |
| `local` | Relative power and signed agreement | Private codes only |
| `magnitude` | Relative power and unsigned agreement | Four values from each peer |

A separate linear projection of the four cross-window values adds to
each specialist's original stereo mask and carrier embedding before the
first SiLU. All arms use the same three frame activity estimates and the
same taper near zero and unity. Only synthesis tails carry their previous
corrections. The recurrent layers remain frozen.

### Training and evaluation

Use the registered mask study schedule of 70 artists. For each of four
shards, cache the original complex masks, short spectrum, Drums waveform,
six physical measurements per bin, physical mixture and references. Each
arm selects four of those measurements. The 1,120 ordinary excerpts pair
with 280 isolated sources, 280 physical mutes, 280 fades and 280 hard cuts.
Retain one preceding synthesis frame for overlap. Rebuild and verify each
shard from the same addresses after an authorized restart.

Use identical initialization and example order for the three arms.
Each arm takes 2,240 AdamW updates with an 80-step warm-up to 0.004 and
cosine decay to 0.0002. Keep the stricter isolation time-domain floor from
the adaptive filter experiment. The ordinary, transition and spectral
terms use their previous normalizations. Save model, optimizer, EMA,
random state, history and cache checksums every 20 updates and at the
replay boundaries. Verify exact restart at updates 2 and 1,121. Use the
final 0.98 EMA for evaluation. Every fit and optimizer step requires CUDA.
If the registered GPU becomes unavailable, stop and retain the last
complete checkpoint.

```sh
python -m stemgenrt.coherent_masks_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.coherent_masks_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.coherent_masks_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --destination "$NEW_GRAPH"
```

Evaluate the 213 artists and 106 artist pairs from the four registered
development panels. Verify all 5,110 release waveforms against the protected
Drums evaluation. Compare per-artist natural results, control errors,
cue starts, fades and abrupt cuts against the release and private-code arm.
Report the paired difference between signed and unsigned agreement
for the four-stem mean and each source. Compare the signed joint model
with the earlier joint masks on the same artist excerpts separately.
The four panels include previously evaluated recordings.

The readout adds 2,604 parameters and 787,968 dense multiply-adds per hop.
The interpolation also uses elementwise math and indexing. Time the full
implementation on the target hardware. The 13 states, graph alignment,
single flush hop and physical residual Other stay unchanged. For a joint
export, follow the [worker scheduling instructions](deployment-optimization.md#parallel-synthesis-for-joint-mask-models).

### Private listening comparisons

Use `stemgenrt.blind_audition.prepare_case` with a group label, a fader
action, a reference, a release estimate and a candidate estimate. Pass
time-aligned stereo float32 arrays with shape (2, samples) at 44.1 kHz.
Use identical input levels and crop boundaries. For a mute, subtract each
version of the selected stem from the same delayed mixture. For a solo,
pass the three versions of the stem itself. Use recordings you can process
locally. A new page embeds the complete uncompressed audio for each case.

```python
from stemgenrt.blind_audition import prepare_case, save

case = prepare_case("Track", "Solo Vocals", reference, release, candidate)
save("listening.html", [case], labels=("Release", "Joint"))
```

The browser chooses A and B at load time and balances assignments across
the trials. Each trio shares the same gain. Listen with R, A and B and
use Space to pause. The player adds a short fade at each loop boundary.
Record a choice for each case, including ties, before revealing the labels.
Save a local results file before closing the tab to keep the votes. The
player omits any data upload or score submission. It is a listening aid
for short excerpts and does not measure live playback latency.

## Teaching the masks to reject interference with polarity changes

A source can sound clean on its own and still interfere with the Vocal
estimate when the two play together. This training experiment presents
the same musical phrase with four different combinations of polarities.
Each input has its own pre-roll and its own recurrent state. During
playback each deck receives only the original audio.

| Training view | Drums | Bass | Vocals | Other |
| --- | ---: | ---: | ---: | ---: |
| Original | +1 | +1 | +1 | +1 |
| Flip Bass and Vocals | +1 | −1 | −1 | +1 |
| Flip Drums and Vocals | −1 | +1 | −1 | +1 |
| Flip Drums and Bass | −1 | −1 | +1 | +1 |

Build each edited waveform by subtracting twice the sum of the two
affected references from the original mix. Invert the same two reference
stems. This preserves any discrepancy between the physical recording
and the stem sum in every version. Never normalize the views separately.

### Loss

Let H be the sign matrix above. Stack the four errors for an output
in view order. Each error is the estimate minus its signed reference.
The four response waveforms are H transposed times this stack divided
by four. With a linear separator, a column measures its error responding
to a single input source. With a nonlinear separator, that response
can include interactions between sources. The constant column also
includes any mix discrepancy.

For an output j, sum the four response waveform mean squares. With all
weights equal to one this equals the mean error energy of the four
individual views. The weighted version assigns weight six to the partner
and one to the other three terms, then divides the sum by 2.25. Drums
and Bass are partners, as are Vocals and Other. This gives additional
weight to confusing the two specific pairs. Both measures include the
diagonal term, which penalizes losing the desired source.

Divide each output cost by the frozen release cost with the same weights
plus 0.001 times the mean mix energy of the four views. Floor the
denominator at 1e-12. Average log(1 + 4 × ratio) over the four outputs.
The full training objective gives this term 36%, the two original music
examples 44%, and the isolation and transition controls 20%. The latter
two groups retain the waveform and spectral terms and isolation floor
from the adaptive filter experiment.

| Arm | Frequency messages | Response weights |
| --- | --- | --- |
| `joint` | Exchange four values per peer | Paired |
| `local` | Private codes | Paired |
| `uniform` | Exchange four values per peer | Equal |

All arms have the same activity checks and per-bin taper. The two joint
models have identical inference operations. An improvement over `local`
tests communication. An improvement over `uniform` tests the weighting.
Both controls receive identical physical remixes.

### Fit, recover and measure

Use the same 1,120 ordinary training excerpts from 70 artists, 280 solo
inputs, 280 missing sources, 280 fades and 280 cuts as the mask study.
Add three polarity remixes for each of the 560 isolation examples, using
its ordinary music as the starting point. The 3,920 waveforms form
four equal shards. Each update receives the first ordinary example,
its isolation control, three remixes of the first ordinary example, the
second ordinary example and its transition control, in that order.

Keep all experimental updates on the registered CUDA device. Each model
uses 2,240 AdamW steps, an 80-step warm-up to 0.004 and cosine decay to
0.0002. Rebuild each cached shard from the registered addresses and check
its hashes on recovery. Save model weights, Adam moments, moving averages,
random state, history and feature digests every 20 updates and around
the two replay steps. Verify identical restored updates at 2 and 1,121.
Use the final 0.98 EMA for comparison. A GPU failure stops the fit and
leaves the most recent completed checkpoint available for a later restart.

```sh
python -m stemgenrt.coded_masks_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.coded_masks_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.coded_masks_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --destination "$NEW_GRAPH"
```

Evaluate the same 213 development artists and 106 artist pairs. Verify
the original 5,110 release waveforms against the stored hashes. Compare
the weighted and uniform joint arms on paired artist excerpts and report
each stem separately. Retain the comparisons with the original joint
masks and the tests on solos, mutes, cue points, fades and hard cuts.
These development panels include previously evaluated recordings.

Playback adds 2,412 trainable parameters and 689,472 dense multiply-adds
per hop to the three specialists. It uses their current stereo masks
and the frame activity checks. The 13 states, 128-sample alignment, one
flush hop and physical residual Other are unchanged. The [parallel worker
layout](deployment-optimization.md#parallel-synthesis-for-joint-mask-models)
accepts the joint graph. Measure the actual host before considering
deployment.

### Faders on individual decks and on a mixed transition

Use `stemgenrt.deck_faders.measure_direction` on CUDA with a registered
plan, two pairs of dry stereo audio and four references including pre-roll,
and a renderer. The renderer receives a label, a mixture and reference
stems. Give each model only the mixture. Start with fresh state, flush
the final hop, and return a mapping from model names to aligned outputs
in the same order for every stream. Use the references to check scoring
alignment. Repeat with the two tracks reversed on independent excerpts.

Take the physical mixture as the signal with all faders open. Transfer
a set of stems from A to B by adding those estimates from A to the dry
signal of B and subtracting the corresponding estimates from B. Compare
with the identical operation on references. For example, a vocal swap
keeps the accompaniment of B and plays the singing from A. A rhythm
swap replaces Drums and Bass together. Neither operation presumes that
the four labels add exactly to the physical recording.

The seven nonempty subsets of Drums, Bass and Vocals cover all binary
fader settings up to taking a complement and excluding silence and
passthrough. For a fixed move, summing the relevant error waveforms
before squaring includes cancellation or reinforcement between stems.
If e is the three-component vector of errors, the reported Gram matrix
sums e times its transpose over both channels and the selected samples.
For fixed gains relative to Other, the quadratic form of that matrix
gives the error energy. For swaps use e from A minus e from B.

Compare independent deck estimates mixed after separation with estimates
made from the same crossfade or hard cut after mixing. Each comparison
uses a common fader setting on the transition and runs both paths on the
same aligned samples. Report each complete passage and the first 4,096
samples separately. Sum swap errors and dry energies for the two directions
of each artist pair before dividing. Use the combined energy of the two
dry signals for swaps and the physical master energy for transitions.
The experiment measures output errors. It does not establish simultaneous
two-deck deadline performance or subjective preference.

## Learn complex stereo matrices at the existing hop

A diagonal mask always produces zero in an output channel when the
corresponding mixture coefficient vanishes. An instrument and another
sound might have cancelled there even though both are present in
the opposite channel. This experiment lets an output use either input
channel before the existing inverse transform.

For each source, bin and output ear, add two learned complex corrections.
The first multiplies the same input ear and the second multiplies the
opposite ear. The original complex mask stays on the diagonal. The
resulting two by two matrix is specific to that source and frequency.
Synthesize each source once. Keep the Drums waveform branch unchanged.
Subtract Drums, Bass and Vocals from the delayed dry signal to obtain Other.

### Inputs and controls

Give the receiving ear its own complex mask first, followed by the mask
of the opposite ear. Append the two normalized log levels in the same
order and the real and imaginary parts of normalized stereo coherence.
Reverse the sign of the imaginary part when the ears exchange roles.
Both ears use the same learned weights. The controller is equivariant
to swapping the stereo channels of both its inputs and the supplied
masks. This property need not hold for the upstream specialists.

Each specialist produces ten values per bin and ear. Keep four values
private and send three to each peer. Pass the ten incoming values
through a linear layer with SiLU and a zero-initialized four-value
readout. Each variant uses 1,332 trainable parameters and 677,160
additional dense multiply-accumulates per hop. Compare three variants.

| Arm | Input to the readout | Second correction multiplies |
| --- | --- | --- |
| `joint` | Shared codes | Opposite ear |
| `local` | Own codes | Opposite ear |
| `diagonal` | Shared codes | Same ear |

All variants use the same frame activity checks and physical stereo
evidence. The local arm still receives the shared activity gates.
The comparison with local measures the contribution of mask messages.
Compare joint directly with diagonal to test the use of cross-channel
synthesis. Both have the same number of predicted coefficients. In
the diagonal control both corrections multiply the same carrier, so
its effective output space is smaller.

Limit each real component of each correction to 0.25 divided by the
square root of two, using tanh. Let r be the existing per-ear taper,
twice the distance to the nearer of zero and unity clipped at one.
Use r plus half the opposite taper times (1 − r). If both ears are
at anchors, the bin cannot move. Multiply the second correction by
the receiving ear's mixture power divided by 0.0001 times the sum of
both channels' powers plus 1e-12, capped at one. Powers are summed
within the current frame. A silent ear receives no cross-channel
correction. A cancellation at a single frequency can still be filled
from the other ear when the channel is active elsewhere.

### Matched training and recovery

Start with the three frozen EMA specialists under the checksum-bound
study plan. Use the same artist-disjoint inventory, order and physical
interventions as the stereo mask competition. Each shard holds 280
natural excerpts and their 280 controls. Across four shards the controls
include 280 each of solos, missing stems, fades and cuts. Cache the
unmodified masks, stereo spectrum and Drums waveform contribution.
Include the frame preceding the scored interval to obtain the correct
synthesis overlap.

Use the same log relative waveform and compressed complex spectrum
objective for all arms. Weight the two terms 85% and 15%, with 80%
of the example weight on natural audio. Use the 1e-7 time-domain
floor for the single isolation example in each batch. Train on
the registered CUDA device, with four passes per shard and 2,240
AdamW steps per arm. The cosine learning rate peaks at 0.004 after
80 steps and ends at 0.0002. Keep the final moving average with
decay 0.98.

```sh
python -m stemgenrt.matrix_masks_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.matrix_masks_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
```

Recovery records include all three networks, optimizer states, moving
averages, random states, data history, cache hashes, runtime and cursor.
Save atomically every 20 steps and at the repeated updates. Replay
steps 2 and 1,121 to verify exact restoration. Use the identical plan
and verified sources on an authorized GPU when resuming a partial fit.
No optimizer or evaluation of recordings runs on CPU.

### Comparison and playback

Reproduce the same release outputs across the four studio and commercial
development panels. The 213 artists and 106 disjoint pairs of artists
supply 5,110 inputs under natural playback, cue changes, source controls
and transitions. Repeat the first artist and first pair in each panel
for exact replay. Report changes over the release, local control,
diagonal control and earlier joint masks on matched references. Apply
the registered quality, individual stem, stability, coverage and
computation requirements to the primary joint model. Only the
matched comparison with diagonal can isolate the value of routing a
second carrier. All panels have already been used during development.

Use `matrix_masks_export.load_fitted` to restore one final model and
`matrix_masks_export.export_fp32` for the experimental graph. It keeps
13 state tensors and the 128-sample hop at 44.1 kHz. There is no
additional lookahead or transform. The two complex products are summed
before each inverse transform. Start with zero state, drop the first
emitted hop and flush with one zero hop. Reset on seek. The dense
operation count excludes elementwise work, memory movement and
scheduling. Native timing and listening checks remain necessary before
considering deployment.

## Train on simultaneous stem fader changes

The stem errors can cancel or reinforce one another when a DJ moves
more than one fader. This experiment trains the streaming model on
the errors of all static fader combinations and on swapping groups
of stems between songs. The separator receives stereo audio only.
Changing the faders requires no additional inference pass.

### Mixer model

Write the fader levels in Drums, Bass, Vocals and Other order as
`d, b, v, o`. Other is the physical mixture minus the first three
outputs. With the same dry signal for reference passthrough, the
error of the remix is

```text
(d - o) * error_drums + (b - o) * error_bass + (v - o) * error_vocals
```

Let `w` contain those three signed gain differences. Form the
three by three Gram matrix G of the three stereo errors, averaging
over samples and channels. The squared error in the remix is
`w.T @ G @ w`. On a swap, deck B supplies the original track
and each level controls the fraction of that stem taken from deck A.
Use the difference between their errors. Build the Gram matrix
after taking this difference. Treating the two errors as independent
would omit their cross term.

### Training loss

In a batch, take the two ordinary excerpts from two artists. Evaluate
each one separately and then calculate their swap. In each of these
three comparisons let R be the Gram matrix of the unmodified release.
Use the Cholesky factor L of the regularized reference

```text
R + (0.0003 * dry_power + 1e-12) * (I - ones(3, 3) / 4)
```

where dry power is the mean across channels and samples, summed across
both decks for a swap. The quadratic form of the last matrix is the sum
of the squared levels after subtracting their shared mean. It respects
all four stem labels and prevents small errors on nearly silent material
from dominating the loss.

The largest eigenvalue of `A = inv(L) @ G @ inv(L.T)` gives the worst
regularized error ratio over static levels. A common shift and scaling
of all levels brings any direction into [0, 1] without changing the
ratio. To give smooth gradients when eigenvalues coincide, use the
fourth power mean of the three eigenvalues as a proxy for this maximum.
Compute it as `(sum((A @ A)**2) / 3 + 1e-32)**0.25 - 1e-8` in float64.
The matched trace control takes their arithmetic mean. In both cases
use `log1p(4 * max(0, mean))`. The standard model and optimizer parameters
stay float32.

Weight the mean of the individual losses by 60% and the swap loss by
40%. Use this mixer loss for 55% of the natural term and the established
85% waveform and 15% compressed spectrum loss for the other 45%. The final
loss gives 80% to natural music and 20% to physical control examples.
Keep the 1e-7 time-domain floor on the isolation example.

### Controls and fit

All three arms use the same 2,412 additional parameters, the same
initialization and the same activity gates. Each correction tapers near
zero and unity. Each graph adds 689,472 dense multiply-accumulates per
hop over the three unmodified specialists.

| Arm | Mask codes | Power mean |
| --- | --- | --- |
| local | Own estimates | Fourth |
| joint | Own and peer estimates | Fourth |
| trace | Own and peer estimates | First |

Use a fresh plan for `fader_masks_training`. Bind all source and data
files, release parents, the CUDA UUID, artist-disjoint training order,
physical interventions, development inventory and comparison inputs.
Use the same four cache shards as the original mask competition.
Include the preceding synthesis frame in each cached excerpt. Across
70 training artists use 1,120 ordinary excerpts and 280 each of solos,
mutes, fades and cuts. Pass through each shard four times. Run 2,240
AdamW updates per arm with 80 steps of warmup to 0.004 and a cosine
decay to 0.0002. Keep the final moving average with decay 0.98.

```sh
python -m stemgenrt.fader_masks_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.fader_masks_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
```

Save all three models, Adam moments, moving averages, random states,
history, cache hashes and the next data position atomically every 20
steps and around the two exact update replays at steps 2 and 1,121.
Use the identical plan and approved CUDA device for recovery. A device
failure stops training. Preserve the last completed checkpoint.

### Evaluation and deployment

Apply the existing criteria to the joint arm across four development
panels, 213 artists, 106 pairs and 5,110 physical inputs. Repeat the first
artist and pair on each panel. Include the same recording, reference
and released output checks as the earlier stereo mask studies.

For the separate mixer diagnostic, retain the squared errors of all
seven nontrivial binary moves up to complement. Check these sums against
direct inner products on CUDA. Report the exact range of the percentage
error reduction across all unequal static gain settings on each panel.
Sum the errors for both excerpts or both transition directions before
dividing by their combined dry energy. Give each group equal weight
except on the additional commercial panel, where each unit counts
equally. Include all units and use unregularized aggregate matrices.
Report the limits for ordinary music and for a separator on a physical
crossfade or cut. These limits describe the panel average. They do not
provide a guarantee for any specific song.

Load the final moving average using `fader_masks_export.load_fitted` and
export the streaming graph with `export_fp32`. Keep 13 state tensors,
a 128-sample hop and 44.1 kHz stereo input. Start from zero state, drop
the first hop and flush with one zero hop. Reset on seek. No fader inputs,
matrix solves, extra transforms or lookahead are needed at playback.
Listening and native host qualification remain separate checks.

## Transfer one waveform between Drums and Bass

Two cleanly separated groups can still have the wrong internal balance.
Let D and B be the Drums and Bass errors. The total error in these two
outputs is the sum of half the squared norm of D + B and half the squared
norm of D − B. Adding a stereo correction to Drums and subtracting it from
Bass can only change the second term in exact arithmetic.

The rhythm contrast experiment starts with the **joint adaptive filters**.
Train those first with the adaptive remix recipe. Keep their streaming
specialists, learned coefficients and moving averages frozen during the
transfer experiment. The new optimizer has access only to the transfer
head. Its last projections start at zero so the initial outputs match the
frozen filters. Vocals stays identical. Recompute Other from the original
dry signal after each transfer.

### Evidence and controls

Reuse bins 1 through 64 of the causal 1,024-point spectrum and the
4,096-point Bass spectrum. At each short bin k use long bins 4k − 2 through
4k + 1 as candidate fundamentals. For each one include the normalized
power of the fundamental, second, third and fourth partials. The largest
index is 1,028. Each worker also reads both short channel powers, two
cross-channel terms and the frequency position. The workers project the
relevant low Drums and Bass bands at their own resolutions.

- `local` retains all 24 projected features within each new worker.
- `joint` exchanges eight features at each frequency. This is the
  primary arm.
- `shuffle` uses the same feature exchange and changes only how the three
  upper partials align with the fundamental. Swap the two four-bin halves
  of every eight-bin block. The distribution of upper-partial features
  stays the same.

All three arms keep the earlier frozen joint filter. The local control
isolates the value of exchanging features in the new transfer stage.
The shuffle control tests the alignment of the harmonic evidence.

The difference of the two predictions defines one bounded complex mask
per channel. The lower activity of the two original estimates controls
its strength on the emitted hop. Evaluate the real inverse transform
only for the retained bins and final 256 samples. Apply the original
synthesis window, overlap and denominator. Keep the prior overlap
separate from the two frozen filter states.

### Training and recovery

Use the same physical schedule, artists, row order, warmup and recorded
targets as the adaptive filter experiment. Each batch has two unmodified
excerpts, an isolation or mute and a two-track transition. The second
row is the isolation or mute. Use the same GPU for preparation, fitting,
recovery and music evaluation. The plan's `filters` object contains
`plan`, `endpoint` and `result` records with absolute paths and SHA-256
digests, plus the `ema` digest of the joint filter. Bind those files, the
filter recovery checkpoint and every historical output record in
`input_bindings`. Keep the earlier four-panel reference under
`frozen_result`.

The CUDA feature cache contains one preceding transfer frame, the
filtered parent estimates and the aligned input and targets. Each
shard has its own reproducible digest. The transfer objective gives
55% weight to the error in half the difference between the two stems
and 45% to the individual waveform and compressed complex spectral
errors. Add 0.30 times the mean increase in the log waveform cost over
the filter on each stem. Reference normalizations remain fixed throughout
training. Use a smaller time floor of 1e-7 on the isolation or mute.
Ordinary excerpts receive 80% of the combined weight.

Train each arm for 2,240 AdamW updates. Warm up over 80 steps to 0.002,
then decay to 0.0001. Save the complete training state, including the
optimizer, moving averages, random generators and feature digests.
Replay steps 2 and 1,121 from independent restores and compare the
entire resulting state. The fit entry point can continue an interrupted
registered fit after rechecking the plan and regenerating the same
cache. Use the final moving average for the only evaluation endpoint.

```sh
python -m stemgenrt.rhythm_contrast_training fit --plan "$PLAN" --sha256 "$PLAN_SHA" --output "$RECORDS"
python -m stemgenrt.rhythm_contrast_training score --plan "$PLAN" --sha256 "$PLAN_SHA" --output "$RECORDS"
```

### Evaluation

Use the previous four development panels, 213 artists, 106 pairs and
5,110 inputs. Require exact input, target, released output and frozen
filter hashes. For every candidate verify unchanged Vocals and bound
the residual change of Drums plus Bass at FP32 precision on every sample.
Record all seven binary moves up to complement and check the four-stem
criteria independently of the new transfer test.

For the transfer test, pool each artist's two excerpts or a pair's two
directions before dividing error by dry energy. Weight strata equally
except on the additional commercial panel, which weights units equally.
Compare normalized squared error to the frozen adaptive filter. On each
panel require at least 5% less ordinary contrast error and a positive
lower bound from 20,000 paired resamples. Require nonnegative changes
in ordinary Drums and Bass and in contrast error for fades and cuts.
This test alone cannot qualify a model for release.

The separate `adaptive_remix_analysis` module partitions the original
filter change into six groups by input source and delay. It measures
self, other foreground and residual inputs at zero or positive delays.
It uses a separate rounding term to reconcile the contributions to the
exact output. This analysis performs no fitting or selection.

## Use disagreement inside the spectral overlap

Each streaming specialist makes two spectral estimates of the same
sample. Synthesis combines them into one signal. Two estimates that cancel
can produce the same output as two silent ones. This experiment keeps a
second signal for each specialist so that a small filter can distinguish
these cases. All three released specialists stay frozen.

### The signal retained from each overlap

Let U be the new windowed contribution, V the stored contribution, D
the normal overlap denominator and w the new analysis and synthesis
window product divided by D. Keep both the original Y = (U + V) / D
and the difference Z = 4 (U / D − w Y). If A and B denote separately
normalized estimates with nonzero weights, Z equals 4 w (1 − w) (A − B).
Compute Z directly from U, D, w and Y. This avoids division by either
individual weight near a window endpoint. The factor on A − B is at most
one. This bounds the window factor only.

Use the same inverse transforms and tails as the original separator.
Compute the Drums difference before adding its time-domain branch.
Provide eight stereo signals to the filter, in order.

1. The original Drums, Bass, Vocals and residual Other.
2. The Drums time-domain branch by itself.
3. The Drums, Bass and Vocals spectral differences.

### Training and controls

Use the adaptive stereo remix design above, with its original gate, taps,
half-cosine interpolation and isolation loss. For each of the four extra
signals append its log relative power and normalized correlations with
its own original output and Other. This gives 36 physical features.
The filter predicts a separate set of nine taps for each input,
destination and stereo mode. Other is rebuilt from the physical mixture.

- `joint` reads all signals and exchanges messages among specialists.
- `local` retains the signals and uses private messages.
- `collapsed` exchanges messages and keeps the isolated Drums waveform.
  It replaces all three difference cues and the associated filter
  coefficients with zeros. This isolates access to the differences.

Use the same 1,120 ordinary excerpts, 1,120 interventions, four shards,
order and 2,240 steps per arm as the adaptive filter study. Cache one
extra hop of specialist features and all eight input waveforms. Rebuild
and compare the cached feature digests on recovery. The last projections
start at zero. Reload a saved state to replay steps 2 and 1,121.

```sh
python -m stemgenrt.overlap_remix_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.overlap_remix_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.overlap_remix_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --destination "$NEW_GRAPH"
```

Use a fresh registered plan, the bound GPU and the original private
audio and checkpoint inputs. Check every released waveform against
the prior protected Drums study. The primary comparison keeps the
adaptive study's four-panel rule and its local control. Compare the
joint and collapsed outputs separately to assess evidence from the
overlap itself. The 213 artists and 106 pairs are development material.
Evaluate playback timing and listen on the intended host separately.

## Condition the adaptive remix on short changes in source activity

A sudden kick and sustained bass can have similar power during one hop.
The activity remix measures changes in the original estimates over at
most 32 hops, about 93 ms at 44.1 kHz. Its history belongs to one deck
and clears on a discontinuity. It carries no track or instrument ID.

For each of Drums, Bass, Vocals and residual Other, keep the six physical
measurements used by the adaptive filter. These describe power, distance
to the mix, correlation with it, stereo spread, changes between samples
and peak level. At each of five scales covering 2, 4, 8, 16 and 32 emitted
hops, subtract the average of the older half from the average of the
newer half. Compute the averages with a balanced sum. The current
24 measurements and 120 differences drive the original nine-tap,
mid-side filter bank together with the specialist codes.

- The joint arm uses both peer messages and short changes in activity.
- The local arm uses private codes and the same changes in activity.
  All four original waveforms remain available.
- The instant control exchanges peer messages and zeros the difference
  features. It has the same interfaces and parameter dimensions. The
  34,560 weights connected to the zero columns cannot affect its outputs.

### Fit and check the filters

Keep the specialists frozen and use the adaptive filter loss, isolation
floor, artist splits and order. Each arm sees the same 1,120 ordinary
passages and 1,120 interventions, over four passes. Use 2,240 GPU updates
per arm and verify recovery at updates 2 and 1,121. Cache 31 physical
feature rows preceding the prior filter plus that filter's hop and the
scored samples. Include the history in every regenerated shard digest.
The zero-initialized final projections reproduce the release at startup.

```sh
python -m stemgenrt.activity_remix_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.activity_remix_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.activity_remix_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --destination "$NEW_GRAPH"
```

Use a fresh registered plan with the original bound recordings and GPU.
The evaluation checks the release input and output fingerprints on
5,110 cases and repeats 104. Compare the joint arm to the release and
the local arm on all four development panels. The comparison to the
instant arm measures the contribution of the extra features. Neither
these checks nor the synthetic tests establish a listening gain.

### Evaluate linked rhythm controls

The independent `linked_faders` helper takes aligned original and
filtered estimates of Drums, Bass and Vocals. Both sets must describe
the same samples. It applies four linear gain curves to the physical dry
signal and the three source contrasts relative to the Other gain. When
all four gains match it returns the dry signal scaled by that gain.

```python
from stemgenrt import linked_faders

gains = linked_faders.gestures(device=dry.device, dtype=dry.dtype)
# dry is [2, 65536]. Each estimate is [3, 2, 65536].
outputs = linked_faders.mixes(dry, original, filtered, gains)
```

Each entry is a stereo mix for every gesture. Compare the release and
full filter to two nonlinear controls. In the narrow blend, let d, b
and v denote the Drums, Bass and Vocals gains relative to Other. With
r = (d+b)/2 and s = (d−b)/2, the filter weight is zero for r = 0 and
max(0, 1−16(s²+v²)/r²)² otherwise. The gap control scales only the
change to Drums plus Bass by the signed distance between their gain
interval and that of Vocals and Other, using zero for overlap. Both
controls retain the release when one fader moves from neutral. Evaluate
the mixed signal as the faders move. Each method can change its output
depending on the other faders.

## Rotate the emitted stereo samples while preserving the dry hop

The rotation remix tests whether an adaptive filter can improve ordinary
separation while keeping the original behavior on isolated inputs.
Each hop is a vector of 256 numbers, formed from 128 samples on each of
two channels. Use one transformation for all four source estimates in
that hop. It reads the three frozen specialists, their nine-tap filter
proposals and the physical dry hop.

### A common change for every stem

Let x be the aligned dry signal. An orthogonal matrix Q with Qx = x
preserves the sum of the original estimates. For an absent source, the
squared error is the estimate's squared norm. For a solo input it is
the squared distance from the estimate to x. The rotation preserves both
quantities. The average of the original and the rotated signals can also
reduce them. For any u,

    ‖(u + Qu)/2‖² = ‖u‖² − ‖u − Qu‖²/4.

This equality applies to each complete hop in exact arithmetic. When
one source is removed from a mixture, the other three references can
still be complicated waveforms. The argument gives no protection for
their individual errors. Keep those measurements in the screen.

### Construct three low-rank rotations

Use three source contrasts, in order, with D, B, V and O standing for
Drums, Bass, Vocals and residual Other.

1. (D + B − V − O) / 2
2. (D − B) / √2
3. (V − O) / √2

Use the original contrast and the change in that contrast proposed by
the filters. For each vector z, subtract its projection on x under a
taper h, then apply h. This gives

    Pz = h (z − x ⟨hx,z⟩ / ⟨hx,x⟩).

The first and last samples are fixed. Use zero directions when the
weighted dry energy is below 1e−24. With u the projected contrast and v
its projected change, form

    q = ‖u‖² + 1e−4 ‖x‖² + 1e−12
    a = u / √q
    b = k v / √(q + 4 ‖v‖²)
    K = baᵀ − abᵀ
    m = ‖a‖² ‖b‖² − ⟨a,b⟩².

The Cayley transform (I + K)(I − K)⁻¹ is I + 2(K + K²)/(1 + m).
Apply it using vector inner products. Build all three planes from the
original hop and apply the rotations in the stated order. The product
is Q.

- `joint` uses shared specialist features, k = 1 and the average of the
  original and rotated waveforms.
- `local` has the same physical waveforms and half step, with private
  features from each specialist.
- `rigid` uses shared features, k = 0.5 and the complete rotation.
  Both joint variants have the same first derivative at zero proposed
  change.

Rebuild Other from the physical mixture in FP32. Check the squared
norms and squared distances from dry for all four actual outputs. If
any increase exceeds 0.035 dB, revert the complete hop. At an original
squared norm below 1e−24 require exact agreement for that vector.
This rounding check also covers cancellation in the residual.

### Fit, recover and compare

Use the adaptive remix training seed and the same frozen peers, cached
original samples and preceding filter input. Each of four shards has
280 ordinary examples, 140 interventions and 140 transitions. Make four
passes over each shard for 2,240 GPU updates per arm. The projections start at
zero. Use the adaptive remix targets, learning-rate schedule and physical
intervention floor. Validate every regenerated shard digest and replay
steps 2 and 1,121 exactly from checkpoints. Compare final moving averages.

```sh
python -m stemgenrt.rotation_remix_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.rotation_remix_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.rotation_remix_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --destination "$NEW_GRAPH"
```

Use the private registered plan and bound GPU. Check the earlier release
on all 5,110 inputs, repeat 104 measurements and compare all three arms
on 213 artists and 106 pairs. The primary test compares the joint half
step with the release and the local half step on each of four panels.
Compare the rigid control separately. These panels contain familiar
recordings. They cannot establish quality on unseen artists or qualify
a playback device.

## Compare the original estimates at two time scales

A single set of adaptive filter taps can affect a drum attack and a
sustained instrument in the same hop. The multiscale remix adds a
transfer between the four original stereo estimates. The weights vary
with frequency and with time inside the hop. The released Drums, Bass
and Vocals networks run once and keep their original states.

### Analyze the emitted samples

Reuse the previous unmodified hop from the adaptive remix. Compute two
sets of coefficients separately for each source and each ear. Use the
orthonormal DCT-II with the DC row scaled by 1/√N and all other rows
scaled by √(2/N).

- Concatenate the previous and current 128 samples. Keep the first
  64 coefficients of the 256-point transform. After applying the
  transfer, reconstruct the last 128 samples of the partial inverse.
- Extend both ends of the current hop with sixteen zeros. Take nine
  windows of length 32 with a stride of 16. Multiply each window by
  sin(π(j + 1/2)/32) and keep all 32 coefficients. After transfer,
  invert, multiply by the same sine window, add the overlapping halves
  and remove the padding. With no coefficient change this short
  analysis and synthesis reproduces the complete hop.

These transforms supply 352 positions. The two corrections are additive.
The long analysis alone cannot recover the original full-band waveform.

### Predict the transfers

At a position let Z be the 4 × 2 matrix of real coefficients for
Drums, Bass, Vocals and Other across the two ears. Form G = ZZᵀ and
let e be its trace. Let r be the mean squared dry signal of the
current stereo hop plus 1e−12. Use the ten distinct entries of
G/(e + 0.01r) and log(1 + e/r). Compute the upper triangle directly
and share the short frequency identifiers across windows.

Project the eleven features to width 16. Add a learned vector for
the frequency and a linear projection of the recipient's 96 hidden
features from the adaptive remix. Apply SiLU and a linear readout
to four values per recipient. Use 0.20 tanh on each value. Left
multiply Z by this 3 × 4 matrix, with the same weights for both ears.

Sum the two synthesized corrections, apply the current adaptive
source gate and taper the first and last eight samples with a half
cosine. Add the result to the nine-tap branch. Recompute Other as
the aligned dry signal minus the three updated estimates in FP32.
Both branches begin with zero change.

- `joint` reads messages from both other specialists.
- `local` reads private neural features with the same audio inputs.
- `pooled` uses peer messages. It replaces each eleven-value vector
  with its mean across all positions in the same transform. Keep the
  frequency identifiers and coefficient waveforms intact.

### Fit, recover and evaluate

Use the adaptive remix seed, source order, optimizer schedule, loss
and lower isolation floor. Freeze the three specialists. Cache the
preceding original hop and band features so that the first scored
sample uses the correct waveform history and previous filter. Each of
four shards includes 280 ordinary excerpts, 140 interventions and
140 transitions. Take four passes per shard with four items per
batch. This gives 2,240 CUDA updates per model. Check regenerated
feature digests and repeat updates 2 and 1,121 from saved states
exactly. Select the final exponential moving averages.

```sh
python -m stemgenrt.multiscale_remix_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.multiscale_remix_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.multiscale_remix_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --destination "$NEW_GRAPH"
```

Use a registered plan and the bound GPU for training and scoring.
Compare all 5,110 physical inputs with the original release. Confirm
104 repeated measurements. Use the same 213 artists and 106 pairs.
Compare the joint model with the release and local control on all four
panels. The separate joint versus pooled comparison measures the value
of local waveform evidence. These repeated development panels cannot
qualify a release or establish performance on new artists.

## Exchange sound between pairs of stems

The pairwise remix predicts six stereo changes, one for each pair of
Drums, Bass, Vocals and Other. Adding a signal to one stem subtracts the
same signal from its partner. The model limits each exchange using two
possible targets for each output. An absent stem has a target of zero.
A solo stem must equal the aligned dry signal. Both tests have to hold
at once, even on a full mix.

### Give every input three destinations

The frozen specialists and filter predictor follow the adaptive remix.
Keep the same mid and side filters, nine delays, feature dimensions,
activity gate and interpolation across successive frames. Interpret the
twelve filters in each mode as transfers. Every foreground head receives
one contribution from each of the three other inputs. Its coefficient
on its own input sends a contribution to Other. Subtract the return
path to obtain one signed transfer per pair. These are the same twelve
filter evaluations as before.

Let x be the dry stereo output for one hop and y and z the two original
stem estimates. Each is a vector of 256 samples. The eight samples at
each edge follow a half cosine taper h. Start with a demand d equal to
three times the tapered transfer. Average the three changes touching
each stem at the end. The factor of three cancels that average when all
transfers pass unchanged.

### Limit a proposed transfer

For an exchange u the two estimates become y + u and z − u. The largest
increase in squared error over the four possible targets is

    p = (y − z) / 2
    b = y + z − x
    E(u) = ‖u‖² + 2⟨p,u⟩ + |⟨x,u⟩| + |⟨b,u⟩|.

This follows by taking the largest of four inner products with y, y − x,
−z and x − z. A negative or zero value accepts the demand immediately.
When a move along d alone cannot satisfy these constraints, allow a
change in direction.

Build a second admissible point −a. Project p away from x and b using
the weighted dot product ⟨hr,s⟩. Apply the taper to the remaining vector
to get v. The implementation repeats the projections to reduce rounding
error when the directions are nearly parallel. Let m be the minimum
inner product of v with the four vectors above. Define

    r = clamp(m / (‖v‖² + 1e−5 (‖p‖² + ‖x‖²) + 1e−24), 0, 1)
    a = r v
    A = ‖a‖².

Every one of the four inner products with a is at least A. Therefore
E(−a) ≤ −A in exact arithmetic. The bound still holds if the
projection is approximate.
If the second point collapses to zero, a reduction along
the original transfer remains possible.

Slide from d toward −a. With Q = max(E(d), 0) and C = ‖d + a‖²,

    E((1 − t)d − t a) ≤ (1 − t)Q − t A − t(1 − t)C.

Use the first root in [0, 1] of the right side. For S = Q + A + C
the smaller root is 2Q / (S + √(S² − 4CQ)). Compute the discriminant
as (C − Q)² + A(A + 2C + 2Q), scaled by S². For the normalized square
root use √(w + 1e−8) − 1e−4. This lower bound moves the result slightly
farther inside the admissible interval. Keep t at most one. Use t = 0
for Q = 0, and t = 1 for a positive Q with S below 1e−24.

Each stem averages three allowed outputs. Convexity preserves both
distance bounds. Reconstruct Other by subtraction. Check the final
FP32 estimates, allowing 0.035 dB of rounding margin for each norm
or distance. Keep all four original estimates if any check fails.
An exact zero must stay zero. This cannot guarantee that an instrument
present in a mix improves when a different instrument is muted.

### Compare three variants

- `joint` reads private features and two messages from the other specialists.
- `local` has the same waveform inputs and limits with private neural features.
- `orthogonal` uses the same messages as `joint`. Subtract
  hx ⟨d,x⟩ / ⟨hx,x⟩ before limiting d. This removes the component along
  the dry waveform. Floor the denominator at 1e−24. In nondegenerate
  exact arithmetic the second point is also orthogonal to x. This
  control tests whether changing that component helps.

Use the adaptive remix training seed, optimizer, objective and smaller
time-domain floor on physical interventions. Cache the original hop
preceding each scored excerpt and its band features. Each of four
shards contains 280 ordinary excerpts, 140 solo or mute inputs and
140 transitions. Train each model on CUDA for four passes per shard
with four inputs per batch, giving 2,240 updates. Verify regenerated
features, repeat steps 2 and 1,121 from saved states exactly, and
evaluate the final exponential moving averages.

```sh
python -m stemgenrt.pairwise_remix_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.pairwise_remix_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.pairwise_remix_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --destination "$NEW_GRAPH"
```

Training and scoring require a registered plan and its bound GPU. Use
the same 5,110 physical inputs across 213 development artists and 106
pairs. Repeat 104 measurements. Keep the registered comparisons to the
release and to the local control. Report the comparison to the
orthogonal control separately. These panels have guided development
and cannot establish a gain on a new catalog.

## Forecast a short continuation of each instrument

A sustained bass note can repeat under a drum attack. This experiment
asks whether the preceding waveform helps the separators recover the
next 128 samples. Use 19 hops of the original estimates, about 55 ms,
without extending the streaming delay. Store no track identifiers.
Reset all history when switching decks or seeking to a new position.

### Search for recent repetitions

Keep the three released models fixed and form their physical residual
Other. Average nonoverlapping groups of 16 samples in each channel of
each source. For the next hop, retain 152 such averages per channel.
Index them from −152 to −1. Use the 20 values at −40, −38, …, −2 in both
channels as a single stereo query. Compare it with delayed copies at
lags 16, 18, …, 112. These are 49 possible shifts between 256 and 1,792
original samples. The lags need not be whole pitch periods.

For two vectors v and w, define P(v) as the mean square and use

    match(v, w) = 2 mean(v w) / (P(v) + P(w) + 1e−12).

Apply softmax to 32 times each match over lags, separately for each
source. For lag k take the ten averages from −k−1 through −k+8. Weight
these continuations by their probabilities and sum. Linearly interpolate
from the ten group centers at −8.5, 7.5, …, 135.5 samples to obtain the
waveform p. The latest value used comes from group −8. Neither the lag
search nor p reads any samples of the current estimate.

### Check agreement on the current hop

Let q be the probability-weighted mean match from the search, clipped
to [0, 1]. Read the available original estimate x and aligned dry mix d.
Use a separate factor for each source, shared by its two channels.

    g = q² max(0, min(1, match(p, x)))
        × min(1, 1.25 sqrt(P(x) / (P(p) + 1e−12)))

A silent original estimate or nonpositive agreement sets g to zero.
The RMS of gp is at most 1.25 times that of x. Also P(x − gp) ≤ P(x)
since g P(p) ≤ 2 mean(xp) whenever g is positive. These limits apply
to this input signal. They give no guarantee of an improvement over
the original model on a true instrument.

Use four extra features for each source. Supply q, match(p, x),
(P(p) − P(x)) / (P(p) + P(x) + 1e−12) and match(p, d) to each
recipient along with the original 24 physical features. Keep the
nine-tap mid and side filters, gate and interpolation from the
adaptive remix. Each recipient also predicts four gains from its
hidden features. Apply 0.35 times tanh and mix the four extra stereo
signals using these gains. Multiply by the destination's original
activity gate and taper the first and last eight samples with a half
cosine. Add the change to the filtered estimates. Form Other by
subtraction. Nothing is fed back to the original models.

### Test the role of the waveform

- `joint` takes gp and two internal messages from the other specialists.
- `local` takes the same signals and uses private neural features.
- `smooth` retains the joint messages, forecast features and factor g.
  Replace p in the added mixture with the current original estimate
  averaged over the same groups of 16 and linearly interpolated, with
  constant extension at the endpoints. Only the waveform input to the
  added mixture changes.

All final projections start at zero. Cache 19 compressed hops before
the preceding filter hop and the full inputs to that filter. Use the
adaptive remix seed, objective, optimizer and isolation floor. Each
of four shards contains 280 original excerpts, 140 solos or mutes and
140 transitions. Run four passes per shard with four inputs per step.
Verify cache hashes and repeat steps 2 and 1,121 from saved state.
Select each final exponential moving average after 2,240 updates.

```sh
python -m stemgenrt.periodic_remix_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.periodic_remix_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.periodic_remix_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --destination "$NEW_GRAPH"
```

Use the registered GPU and plan for training and scoring. Verify all
5,110 original inputs and repeat 104 measurements. Compare against
the release and the private control across the same 213 development
artists and 106 artist pairs. Report the difference from the smoothed
control separately. These panels have guided earlier development.

## Teach the specialists to report spill

The Drums, Bass and Vocals networks each produce a waveform. The dry
signal minus their sum gives Other. A second set of nine-tap stereo
filters can correct the three foreground estimates. Each filter takes
a private code and two short messages. This study gives the messages
specific training targets. It asks if Bass can predict a correction for
Drums more accurately than Drums can predict it from its own features.

### What each message predicts

There are three pairs of foreground specialists. Each member of a pair
describes both outputs in the same order, following Drums, Bass, Vocals.
The sender reads its own hidden features and the same 24 physical
measurements of the original signals as the other two specialists.
All the reports for a frame are produced before any are used.

For each output in the pair let r be the desired waveform minus the
original estimate. Compare r to three candidate signals p, the two
original estimates in the pair and Other. Use mid and side separately,
each with delays of zero and 32 samples. The resulting 24 values are
ordered by output, candidate, stereo mode and delay. Predict each one
with a bounded signed channel. Report targets use the following rule.

    target = 2 mean(r p) / (mean(r²) + mean(p²) + 0.001 P + 1e-12)

P is the power of the stereo dry signal averaged over both channels.
All means use the same 256-sample weights. The first half rises with
the filter's half cosine and the second half falls with its complement.
The weights sum to 128. Each report describes the two hops over which a
coefficient applies. A positive value means that adding a small amount of
p in this mode would reduce the weighted error in that output. Negative
values favor subtraction. The absolute value is at most one because the
energy in r plus or minus p is nonnegative. This score leaves out the
effect on the residual Other.

The reference calculation can see the next hop during training. Exclude
the first and last scored hops so all delayed samples and both halves of
the weight are present. Prediction sees only information available at
the normal streaming deadline. No target samples enter the encoder.
All scored hops still contribute to the waveform and spectral losses.

### Matched comparisons

- `joint` receives the reports for its two pairs from the other specialists.
- `local` uses the same topics and targets. The receiver supplies its own
  prediction of both reports, keeping the frame, filter and size fixed.
- `latent` has the joint routing with the report penalty set to zero.

Use the adaptive remix loss, isolation floor and waveform cache. For the
two supervised arms add twice the mean squared report error to each
example before weighting ordinary and intervention examples. Keep 80%
weight on ordinary excerpts. All three systems use the same initialization
and training order. Their final filter projections start at zero.

Keep the original networks frozen. Train on four shards of 280 ordinary
examples and 280 interventions each. Process four passes per shard with
four physical examples per update and 2,240 updates per arm. Rebuild and
verify the cached feature hashes after a restart. Replay steps 2 and 1,121
from saved optimizer and moving average state. Evaluate the final moving
averages on the registered GPU.

```sh
python -m stemgenrt.spill_remix_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.spill_remix_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.spill_remix_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --destination "$NEW_GRAPH"
```

Check all 5,110 release fingerprints and repeat 104 measurements. Use the
same four development panels and the adaptive filter screen. Report the
paired difference from unsupervised messages separately. On ordinary
excerpts retain the target, prediction and error energies for each
directed message. These diagnostics have no role in selection. Earlier
studies have already used the 213 artists and 106 pairs.

## Distribute the mismatch among four filter proposals

The three foreground models can each make an error, and the remaining
Other signal inherits their combined error. This experiment gives Other
its own proposed correction. It tests whether estimated error power
can guide the division of the mismatch between the four corrections.
The deployed signal for Other still uses physical subtraction.

### Predict the size of the original error

For each mid or side component, calculate the training label for
stem i from the unmodified error relative to its reference waveform.

    v_i = mean(error_i²) + 0.0001 mean(dry²) + 1e-12
    target_i = v_i / sum(v)

Use stereo dry power for both modes. Compute all means with the 256
weights of one filter coefficient, the rising half cosine on the
first hop and its complement on the second. The first scored hop has
the necessary history. The last has no complete subsequent hop, so it
contributes to audio losses only. Targets use reference samples during
training. The predictor has access only to the current streaming inputs.

Each of the three original readouts and one extra readout for Other
predicts an error logit in each mode. Other sees only the 24 physical
waveform measurements. Transform each logit z with 4 tanh(z / 4).
Apply a four-way softmax for each mode to get predicted shares p.
All share projections start at zero, giving equal initial shares.

### Preserve the physical sum

Use the original nine delays and mid and side signals. For the four
outputs, reduce each filter proposal by an activity factor g_i.
Keep the adaptive remix confidence curve for the output's power and
multiply by the common confidence that no output equals the dry input.
Use the same rule for Other. If the physical input is silent, all
activity factors vanish.

For one mode, delay and input, let b_i be a proposed filter coefficient
and s_i = g_i p_i. Define the four corrected coefficients by

    u_i = g_i b_i
    d_i = u_i - s_i sum(u) / sum(s)

Use zero if no output is active. This weighted projection minimizes
sum((d_i - u_i)² / s_i) over active outputs subject to sum(d) = 0.
The Lagrange multiplier for that constraint is shared by all four
coordinates. An inactive output receives zero correction. This describes
a single coefficient, before interpolation with the previous frame.
It cannot guarantee unchanged error on a solo passage.

Carry only the three foreground coefficient histories. The fourth row
equals the negative sum of those rows in exact arithmetic. Apply the
filters to the three foreground outputs and obtain Other by subtracting
them from the aligned dry signal. Preserve the original specialist states.

### Test the allocation rule

- `joint` exchanges the current learned messages and uses predicted shares.
- `local` uses private hidden features and the same learned allocation.
  The projection couples the four filter proposals in every variant.
- `equal` keeps the messages and share supervision. Replace p by equal
  fractions in the projection so only relative activity affects the split.

Add half the sum of squared discrepancies between target and predicted
shares to each example's adaptive remix loss, averaging this penalty over
both modes and complete positions. Use the same waveform cache, isolation
floor, training order and 80% weight on ordinary examples. Every final filter
projection starts at zero. Train on four shards of 280 original excerpts
and 280 physical interventions each, with four passes per shard and
2,240 GPU updates per arm. Repeat updates 2 and 1,121 from saved state
and compare the complete checkpoint histories.

```sh
python -m stemgenrt.allocation_remix_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.allocation_remix_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.allocation_remix_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --destination "$NEW_GRAPH"
```

Score the final exponential moving averages on the registered GPU.
Match 5,110 original input and release fingerprints. Repeat 104 cases.
Use the same paired artist comparisons, solo and mute tests, cue resets
and deck transitions as the adaptive remix on the four development
panels. Check share predictions against equal fractions on ordinary
passages independently of model selection. A better share estimate
does not guarantee that the projected correction is better. The original
errors can be correlated across stems.

## Use the unfinished half of each synthesis frame

The preview experiment in `stemgenrt.preview_remix` uses the original
44.1 kHz separator and its one-hop alignment. When hop t is emitted,
the input for hop t + 1 has already arrived. Each specialist's inverse
transform produces an overlap contribution for both hops. Preserve the
completed original outputs exactly. Divide each still pending spectral
contribution by the usual two-frame denominator. Put the difference
between the incoming stereo audio and these three contributions in
a fourth channel. The pending channels are provisional. The completed
Drums output still includes its waveform branch.

Retain the adaptive bank's original nine taps at delays of 0, 1, 2, 4,
8, 16, 32, 64 and 128 samples. Add nine taps with positive offsets of
1, 2, 3, 4, 6, 8, 16, 32 and 64 samples. Read complete estimates up to
the end of the emitted hop. For the part extending beyond that boundary,
use the first half of the provisional channels. Reduce those channels
together when their total hop energy exceeds that of the four completed
estimates. This limits the energy of the preview. It does not bound the
change at each sample or guarantee the absence of pre-echo.

All three arms see the same physical cues. These include the provisional
channels' power and correlations with the corresponding current estimates
and with Other. Use the original activity gates and interpolate the full
coefficient bank over each hop.

- `joint` reads the new offsets and current peer messages.
- `local` reads the same audio with private hidden features.
- `trailing` keeps peer messages. Its nine extra taps use past delays
  of 3, 5, 6, 7, 10, 12, 24, 48 and 96 samples. The first nine stay fixed.

The frozen training schedule includes 1,120 ordinary excerpts and
1,120 interventions in four shards. Cache one preceding hop of all
features and all eight signals. Verify the physical residual against
the aligned input and the provisional residual against the next hop,
including the zero flush at the endpoint. Run 2,240 updates per arm
on the registered CUDA device and reproduce updates 2 and 1,121 after
reloading their checkpoints. The last filter projections start at zero.

```sh
python -m stemgenrt.preview_remix_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.preview_remix_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.preview_remix_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --destination "$NEW_GRAPH"
```

Use the private recordings and checkpoints specified by the plan. Check
the release waveforms against the protected Drums study. On the four
reused development panels, compare joint with the release and local.
Compare joint with trailing separately to measure the effect of using
the available audio at positive offsets. Keep transitions, individual
stems, physical mutes and solos in the evaluation.

## Reshape a stem with the power of its complement

The modulation experiment in `stemgenrt.modulation_remix` tests whether
peaks in the rest of the mix reveal errors in a source estimate. A DJ
may hear a kick in an exposed vocal or hear the vocal dip on a downbeat.
The hypothesis is that the timing of such a peak is useful even inside
one 128-sample hop. This design does not assume any specific mastering
process or a known compressor setting.

Use the four estimates from the unmodified streaming separator. For
each source, subtract it from the aligned dry signal to get the other
three together. Compute stereo mean power per sample in that complement.
Smooth it with a centered nine-sample moving average, truncating the
window at either edge of the emitted hop. For smoothed power p and its
hop mean m, form the signed contrast (p − m) / max(p + m, 1e-12).

Let w be a taper with 16-sample cosine edges and e the instantaneous
stereo mean power of the source. Subtract the mean of the contrast
weighted by e times w. Multiply the centered contrast by w / 2 and
apply the resulting scalar to both channels of the source. Set the
extra waveform to zero if the total weight falls below 1e-12.

The resulting waveform has zero stereo inner product with its own
source over the hop up to rounding. Each extra sample is bounded in
absolute value by the corresponding original. A delayed or filtered sum
of these waveforms need not share either property. Test the following
three versions with the same peaks, energy coincidences and power
variation available to each filter predictor.

- `joint` uses the four modulated signals and the four original outputs.
  The predictors can exchange neural features between specialists.
- `reflected` reverses each contrast curve in time within its hop before
  centering. It keeps the same physical summaries and peer messages.
  This changes timing while preserving the contrast values as a set.
- `local` uses the aligned waveforms with private neural features.

Reuse the adaptive filter study's exact four-shard inventory, including
one preceding emitted hop for both the input and coefficient histories.
Cache only the original waveforms and frozen features on CUDA. Recompute
the modulated waveforms for the selected arm. Start with zero filter
adjustments and train each arm for 2,240 updates on the registered GPU.
Use the isolation loss floor and time and frequency terms from the
adaptive filter study. Require exact replay of steps 2 and 1,121.

```sh
python -m stemgenrt.modulation_remix_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.modulation_remix_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.modulation_remix_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --destination "$NEW_GRAPH"
```

Use the private inputs recorded in the plan. Require the exact protected
Drums release reference for each evaluation passage. Compare joint
with the release, private control and reflected control on all four
reused artist panels. Inspect individual stems, mutes, solos, cuts
and crossfades. A change against the reflected control measures the
effect of timing in this training run. A single seed cannot establish
robustness to initialization.

## Read the signed waveform history at a lower sample rate

In `stemgenrt.dilated_remix`, a temporal network supplies a second
waveform to each of the three adaptive stereo filters. The working
hypothesis is that more than one cycle of a low note can help separate
a sustained Bass note from a simultaneous kick. The model keeps the
three released specialists frozen. Other remains the dry input minus
the corrected Drums, Bass and Vocals outputs.

Group the four original stereo estimates into nonoverlapping blocks of
16 samples and take each block's mean. Divide all channels by a common
scale for that hop. The scale is the square root of the sum of the
four estimates' mean square powers, with a floor of 1e-12 under the
square root. This gives eight signed four-source inputs per ear per
hop at 2,756.25 groups per second. Group averaging is an inexpensive
low-pass operation. It leaves some energy above the new Nyquist limit.

Apply a shared bias-free projection to 24 channels. Each of seven
residual layers reads its own input at the current time and at delays
d and 2d. Add one half of the tanh of a bias-free linear projection
of those values. Preserve separate activations for the two ears.

- `joint` uses spacings of 1, 2, 4, 8, 16, 32 and 64 groups. Each
  temporal output can use 255 normalized groups spanning 4,080 samples.
- `compact` uses seven unit spacings. Its field is 15 normalized groups
  spanning 240 samples. It has the same parameter and arithmetic counts.
- `local` uses the long field with private neural features. All versions
  see the same unmodified audio, including the four source estimates.

The receptive fields describe the temporal layers. Normalization and
filter prediction can use the complete emitted hop, and the frozen
specialists have their own recurrent states. For every group the
predictor combines its temporal features using one learned row per
source and hop. Apply tanh, then scale by the source activity gate
and half the smaller of the dry and source RMS levels. Interpolate
linearly to each new value over 16 samples. Cap the preceding value
at the current limits when a new hop begins. This bound applies only
to the interpolated path. The short adaptive filters retain their
original limits.

Cache 32 extra hops of normalized input groups for the temporal
history and one preceding hop for the filter and interpolation
histories. Recompute the changing hidden activations at every training
step. Use the original four training shards, the adaptive filter
objective and its isolation loss floor. Both waveform heads start with
zero correction. Train each of the three versions for 2,240 updates
on the registered CUDA device. Verify identical checkpoint replays
at steps 2 and 1,121.

```sh
python -m stemgenrt.dilated_remix_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.dilated_remix_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.dilated_remix_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --destination "$NEW_GRAPH"
```

Use the registered private files and the four development panels.
Retain individual sources, solos, mutes, hard cuts and crossfades.
Check all reference outputs against the protected Drums evaluation.
For each test also save half the squared energy of the difference
between Drums and Bass errors and half the energy of their sum.
These two quantities must add to the two individual error energies.
Keep this diagnostic separate from the primary four-stem screen.

## Protect one physical control per foreground stem

In `stemgenrt.selective_remix`, apply the eight-input overlap filter
to the three frozen specialists. Keep each estimate close to one
physical reference. For Drums and Bass that reference is zero, which
tests removing each true source before separation. For Vocals it is
the dry waveform, which tests a singer in isolation.

These choices reflect the largest recurring control losses in the
earlier overlap experiment. They allow different kinds of correction
on ordinary mixes. Continue to measure the opposite interventions,
the remaining outputs and Other. Those quantities have no guarantee
under this design.

### Bound a proposed correction

For each 128-sample stereo hop, let a be an original foreground
estimate and b its filtered proposal. Use a raised cosine that rises
from zero at sample 0 to one at sample 8. Reflect it at the far
edge. The resulting weights w are one between the two tapers.

With c equal to the chosen reference, form the following quantities
by summing over samples and both channels.

    budget  = max(1e-18, sum w (a - c)^2)
    request = max(1e-18, sum w (b - c)^2)
    scale   = sqrt(budget / max(budget, request))
    output  = a + w ((b - a) + (scale - 1) (b - c))

Before the taper is applied, scaling around c restricts the weighted
energy of the new error to the original budget. Convexity of the
squared norm then bounds the energy of the error after tapering,
apart from the small numerical floor and rounding. Check the actual
FP32 hop after tapering. Keep the original hop of that stem if its
error would rise by more than 0.02 dB. An exact zero must remain
zero under that check. Always form Other by subtraction.

### Compare the three models

- `joint` uses the three selected bounds and shares neural features.
- `local` uses the same bounds with private neural features.
- `tapered` uses the joint features and the same edge window. It
  applies the full proposal inside the window without projection.

Start all three versions with zero correction. Use the same feature
cache and training order as the overlap filters. Store one preceding
hop for the original sources and preceding coefficients. Train through
the deployed transformation, including the taper, with the adaptive
filter objective and its isolation loss floor. Keep the original
specialists frozen. Take 2,240 CUDA updates per arm across four shards.
Check exact recovery at updates 2 and 1,121.

```sh
python -m stemgenrt.selective_remix_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.selective_remix_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.selective_remix_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --destination "$NEW_GRAPH"
```

Use the registered private files and the four development panels.
Retain individual sources, solos, mutes, hard cuts and crossfades.
Check all reference outputs against the protected Drums evaluation.
For each test also save half the squared energy of the difference
between Drums and Bass errors and half the energy of their sum.
These two quantities must add to the two individual error energies.
Keep this diagnostic separate from the primary four-stem screen.

On every evaluation input, check each selected radius in float64 on
all emitted hops, including the warmup when present. The independent
tolerance is 0.025 dB plus an absolute squared energy of 1e-30 at
silence. Record the largest ratio for each protected stem. Other,
the inverse control for each foreground stem and the full-mix error
still enter the original screen.

## Learn short waveform corrections inside a streaming hop

In `stemgenrt.atom_remix`, combine two paths after the three frozen
specialists produce an output hop. The first path is the original
nine-delay overlap filter. The second path learns to redistribute
waveform components inside the hop. Recompute Other by subtracting
the three updated foreground estimates from the dry input.

### Analyze and synthesize the current block

Use eight stereo signals per hop. These are the four original
estimates, the Drums waveform branch and the three weighted differences
between overlapping spectral estimates. Zero-pad each edge by 16
samples inside the transform. Analyze nine 32-sample windows, spaced
16 samples apart. The sine window has squared weights that add to
one on each pair of overlapping halves.

Initialize a 32 by 32 matrix with an orthonormal type II discrete
cosine transform. Normalize each learned row by its length, flooring
its squared norm at 1e-10. Each analysis produces 32 signed projections
per window, input and channel. The local features are eight stereo log
energies relative to the mean energy of the four original estimates
and four alignments with their sum.

Combine a learned projection of those features with one set of
coefficients per hop from each specialist. Bound each signed weight
by 0.20 before applying the existing activity gate. Use the same
weights for each ear. Apply the synthesis matrix and the sine window,
sum the two contributions at each sample and taper the outer eight
samples. This path starts at zero. The learned rows need not remain
orthogonal because they only contribute an additive correction.

### Compare learned and fixed transforms

- `joint` learns the transform, ties analysis to synthesis and uses
  hidden messages from all three specialists.
- `local` uses the same carriers and transform with private features.
- `cosine` gets the joint messages and learns the same synthesis
  matrix. Its analyzer stays fixed at the original cosine transform.

Use the overlap filter cache, training order and control loss floor.
Each batch contains two ordinary excerpts, an isolated or muted example
and a transition. Run all three arms from matching initial values.
Take 2,240 CUDA updates per arm across four shards. Verify exact recovery
at steps 2 and 1,121. Both training and music evaluation require CUDA.

```sh
python -m stemgenrt.atom_remix_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.atom_remix_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.atom_remix_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --destination "$NEW_GRAPH"
```

Use the registered private files and the four development panels.
Retain individual sources, solos, mutes, hard cuts and crossfades.
Check all reference outputs against the protected Drums evaluation.
For each test also save half the squared energy of the difference
between Drums and Bass errors and half the energy of their sum.
These two quantities must add to the two individual error energies.
Keep this diagnostic separate from the primary four-stem screen.

## Predict whether a stem is absent, mixed or dominant

The occupancy model keeps the three original separators fixed. Each
foreground predicts an adaptive stereo correction and three logits on
the same emitted hop. Each readout receives its own recurrent code,
two routed messages and physical features from the eight overlap
signals. Use the existing nine delays with raised-cosine interpolation.
Compute Other as the dry input minus the three corrected foregrounds.

### Define the three labels during training

For one stereo foreground let A be the mean square of its reference and
B the mean square of the dry input minus that reference, both over a
128-sample hop. If A + B is at most 1e-12, assign the mixed label.
Otherwise set r = A / (A + B). Give absence a weight of
max(0, 1 − r / 0.08)², dominance a weight of
max(0, 1 − (1 − r) / 0.08)² and the remaining weight to mixed.
The complement can include phase cancellation. The labels describe
local power even in ordinary recordings and crossfades.

Apply soft cross entropy to the interval starting at the first
evaluated hop. The previous hop supplies the first filter history
and receives no classification target. For each example add 0.10
times the classification loss to the time and frequency loss. Keep
the natural and intervention weights of 0.8 and 0.2.

- `joint` uses the two peers’ messages and the occupancy labels.
- `local` keeps the same messages private and uses the same labels.
- `latent` uses the same peers and waveform operations as joint. Its
  three logits learn only through the audio objective.

### Use the probabilities during playback

Let x denote the original estimate and y its filtered proposal. The
three probabilities are the softmax of the current logits. The mixed
path uses y. The other two paths use a reference c of zero for absence
or the dry input for dominance. Compute all squared lengths below with
the same edge weights w, tapering the outer eight samples of the hop.

Scale y − c down to the length of x − c if longer. Floor squared
lengths at 1e-18 before the division. Discount the endpoint probability
by the smaller of 1 and twice the squared distance from x to the
**opposite** endpoint divided by the sum of the two squared distances.
Use a floor of 1e-18 in the denominator. Call the result q. This stops
a mistaken label from pulling a silent estimate to the dry signal.
Multiply the scaled difference by 1 − 0.5 max(0, 2q − 1)² and add c
to get the branch output.

Weight all three changes from x by the original probabilities. Multiply
their sum by w and add x once. The conditional paths individually
constrain distances to different references. The blend has no general
guarantee on a solo or mute. Retain both checks on every artist panel.

All filter and classifier output projections start at zero. The initial
probabilities are equal and the trained paths initially reproduce the
release. Train three arms for 2,240 updates each using four CUDA feature
shards and identical input order. Verify exact checkpoint recovery at
steps 2 and 1,121. Both fitting and music evaluation require CUDA.

```sh
python -m stemgenrt.occupancy_remix_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.occupancy_remix_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.occupancy_remix_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --destination "$NEW_GRAPH"
```

Compare the final moving averages with the release on the four
development panels. Measure the joint arm against the private and
latent arms. Keep the solo, mute, transition and cue screens. Record
the sum and difference energies of Drums and Bass errors separately.

## Share reductions in solo and mute error across time

The credit experiment addresses a conflict between ordinary playback
and two physical controls. For a foreground that is absent, its ideal
output is zero. For an isolated foreground, its ideal output is the dry
input. The same unknown input can contain several instruments. The
model always computes distances to **both** endpoints.

Use the frozen specialists, the eight carriers from the overlap model
and the same interpolated mid and side filters. Each output bank starts
at zero. Compute Other as the dry input minus the three foregrounds.
Other has no individual bound. Retain its tests in the final decision.

### Start with a correction that respects both limits

Work on one 128-sample stereo hop per foreground. Let x denote the dry
input, p the original estimate and q the filter proposal. Use a
raised-cosine taper w over eight samples at both edges. Project q into
the two balls centered on zero and x with radii given by the distances
from p. Weight each squared sample by w for these distances.

If projecting onto one ball satisfies the other limit, use that result.
Otherwise the two spheres meet in the plane through p perpendicular
to x. Keep the component of p along x and constrain the length of the
perpendicular component of q to that of p. A floor of 1e-18 stabilizes
division. Apply the taper to the resulting change and add it to p.
Call this estimate z. Convexity of squared error means that a decrease
under the weighted measure before tapering gives a decrease under
the ordinary measure after tapering. Recheck both endpoint energies
in FP32 and use p if either exceeds its limit by more than 0.005 dB.

### Carry only measured reductions forward

For one endpoint let E denote squared distance over the full hop.
The saving s is max(0, E(p) − E(z)). The full request y is
p + w(q − p). Its additional cost is max(0, E(y) − E(z)). Each
endpoint of each foreground has a separate list of 16 prior savings.
Silence in the input contributes no savings, including the delayed
first output block.

- `joint` uses the other specialists’ messages. The current allowance is
  half the present saving plus half the mean of the 16 prior savings.
- `local` keeps the messages private and uses the identical allowance.
- `instant` uses the same messages as joint. Its allowance is just the
  present saving. This tests the value of sharing across time.

Move from z toward y by the largest fraction up to one that each
allowance can pay for, using the smaller fraction across the two
endpoints. Recheck that the result stays within E(z) plus the
allowance and a second rounding tolerance of 0.005 dB relative to
E(p). Keep z if this check fails.

In exact arithmetic the increase above E(z) is at most the fraction
times the cost by convexity. In a stream starting with empty state,
every saving is distributed at most once through any prefix. This
bounds the summed energy at both endpoints from the start. It allows
a single later hop to exceed the original. A slice starting partway
through a continuous stream may spend savings from outside the slice.
The CUDA audit checks every prefix from the initial reset in float64
with a total allowance of 0.025 dB for rounding. It separately checks
each hop of the instantaneous control. Measured solo and mute scores
on the actual evaluation interval remain part of the original screen.

### Fit and recover

Preserve 17 preceding emitted hops in the CUDA feature cache. One
provides the first filter history and 16 supply the previous savings.
Recompute these savings from the current coefficients at every
optimizer step. All three arms have the same targets, intervention
weights and optimizer schedule. Use 2,240 steps per arm across four
shards and repeat the updates at steps 2 and 1,121 from checkpoints.
Fitting and music scoring both require the registered CUDA device.

```sh
python -m stemgenrt.credit_remix_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.credit_remix_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.credit_remix_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --destination "$NEW_GRAPH"
```

Compare the final moving averages with the release on the four
development panels. Measure the joint arm against the private and
instantaneous arms. Keep the solo, mute, transition and cue screens. Record
the sum and difference energies of Drums and Bass errors separately.

## Train a bounded spectral correction for file decks

This experiment uses a track the host can already read ahead. The
release supplies its usual four stereo estimates. A separate model
corrects them before the DJ moves the faders. Keep the existing live
input path for audio arriving in real time.

Compare three 19,384-parameter models initialized with a zero transfer.
All use 2,048-sample Hann windows spaced 512 samples apart. For each
frequency band the model learns twelve complex coefficients shared by
the left and right channels. They move sound from all four estimates
into Drums, Bass and Vocals. Recompute Other by subtracting the three
foregrounds from the aligned dry signal. Per-frame energy attenuates
moves into a quiet foreground and changes to a nearly isolated one.

- The centered model (`joint`) reads the current analysis frame and
  three frames on each side.
- The trailing control (`local`) reads the current frame and the six
  preceding frames. The overlap itself still needs file preview.
- The level control (`levels`) uses the centered frames. It hides stereo
  width and relative phase from the coefficient network. The transfer
  still uses complex spectra.

The address generator excludes the previous exchange and mask schedules
as well as the earlier reserved ranges. Use 2,240 new passages from
198 recordings by 70 artists. Each of eight shards contains 140
commercial, 70 MUSDB and 70 MoisesDB passages. A passage includes
88,064 warmup samples, 65,536 supervised samples and 4,096 samples of
reserved tail. Cache the aligned frozen estimates with 4,608 samples
before and 3,072 after the scored interval. No tail labels enter the
loss. Each optimizer step uses two ordinary excerpts, one stem solo or
mute, and one hard cut or equal-power fade with a distinct third artist.

Use four passes through each shard, 4,480 updates per arm and the same
initialization for all arms. Dedicate 20 percent of the ordinary audio
objective to the squared error of the Drums minus Bass signal. Keep the
waveform and compressed complex spectrum terms for the other 80 percent.
The control loss keeps the tighter time-domain floor for the isolated
or muted example. Combine ordinary and control losses in a four-to-one
ratio. Replay steps 2 and 1,121 from saved optimizer states. Verify
input, source, parent and replay hashes before comparing final moving
averages. Fitting and music scoring require the registered CUDA device.

```sh
python -m stemgenrt.window_remix_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.window_remix_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.window_remix_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --windows 1 --destination "$NEW_GRAPH"
```

Compare all arms on the same 5,110 physical inputs in four development
panels. Use zero padding at file ends. Check the original estimates
against the frozen records, replay 104 inputs and verify a second file
partition on 40 complete streams. Keep the audio thresholds for solos,
mutes, jumps, cold starts, cuts and fades. The separate file screen
allows up to 4,096 required input samples for one 512-sample group
including release alignment. It grants no live-input or host approval.

For an additional fader check, measure squared stereo errors for
Drums plus Vocals, Bass plus Vocals, the three foregrounds together,
and Drums minus Bass plus Vocals. Together with the individual
energies and the Drums and Bass sum and difference, these recover
all entries of the three-by-three foreground error matrix. Use the
last two moves to check the reconstruction. Each fixed fader mix has
a three-element vector of gains relative to Other. Its error against
an edit of the same dry input is the quadratic form on that vector.
The smallest and largest generalized eigenvalues of the reduction
against the release describe the weakest and strongest constant
moves. This diagnostic does not select an endpoint or change the
trained model.

## Track low notes across overlapping windows on file decks

A shared correction can improve the Drums and Bass sum while the two
individual faders still sound wrong. The sideband experiment adds a
second correction specifically for their difference. Its contribution
is equal and opposite in the two outputs. It leaves Vocals alone. The
128-band correction is still free to change all three foregrounds.
The combined model trains both paths from zero output weights.

### Analyze the lowest positive frequencies

For each of the first ten positive bins of the 2,048-point spectrum,
retain 19 previous complex values per instrument and channel. The
analysis hop is 512 samples. Estimate the phase change over 16 hops
from the sum of four complex products of current and delayed spectra,
pooling all four sources and both channels in the same bin. Add one
percent of the mean paired energy and a small positive floor to the
real part to stabilize the angle near silence.

A 16-frame transform divides the 86.13 Hz frame rate into intervals of
5.38 Hz. Express the angle in turns and subtract its corresponding phase
ramp from the frames before this transform. In each transform, time zero
is three frames before the latest input. With this origin, summing all
16 complex values restores the original coefficient at time zero. The
network gets the shifted frequency as a sine and cosine pair. Neighbors
wrap around the grid so changing the phase by a full turn only relabels
the slots.

- The primary model (`joint`) uses the estimated phase change.
- The matched control (`local`) fixes the shift to zero.
- The shorter model (`short`) tracks the same shift as the primary
  model. Its transform includes only the target frame and three on
  either side. Zeroes occupy the nine remaining positions.

Each slot combines source energy, stereo width, Drums and Bass phase,
frequency and the central features of the shared correction. Learn
four complex weights, shared across stereo channels. Bound each real
and imaginary component to 0.35 in magnitude. Scale their combined
output down when a foreground is absent or isolated or the current
bin is weak relative to its history. Add the result to the Drums
spectrum and subtract it from the Bass spectrum. The ordinary
overlap and dry residual calculations follow.

### Matched optimization and comparison

Reuse the 2,240 ordinary addresses, their controls and their ordering
from the preceding prepared-file study. Each step has two natural
excerpts, one solo or mute and one cut or fade. Cache an extra 9,728
samples before the scored interval and 3,072 after it. Check the crop
against a full uninterrupted pass. Keep the 20 percent weight on the
Drums minus Bass term within the ordinary music objective and the
four-to-one weighting of ordinary and control losses.

Use the same initialization for all arms, 4,480 updates each and
recovery replays at steps 2 and 1,121. Only the registered CUDA device
can train or score music. Compare all three moving averages with the
release on the same 5,110 inputs. Use the full file screen including
the 0.20 dB gain over release, 0.05 dB gain over the fixed grid,
per-stem, solo, mute and transition requirements. Preserve the six
additional fader error measurements for the three-foreground analysis.
Report the Drums minus Bass change against both controls and the
earlier file model. The two extra comparisons are descriptive.

```sh
python -m stemgenrt.sideband_remix_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.sideband_remix_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.sideband_remix_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --windows 1 --destination "$NEW_GRAPH"
```

## Share evidence across frequencies on a prepared file deck

A kick and a sustained bass note can overlap at low frequencies while
the kick's attack extends across the spectrum. This study tests whether
letting each band read simultaneous evidence from distant bands improves
the estimates. Use the centered 2,048-sample file model with its usual
seven windows of local context, 512-sample stride and 128 bands. The new
layer acts just before the twelve complex transfers for each band.

Each of two attention heads uses six coordinates. Normalize each band's
32 features by the square root of their mean square plus 0.0001. Project
them into queries, keys and values. Divide the query-key dot products
by the square root of six, then apply a softmax over sending bands. The
output projection adds the two received vectors to the original features
after concatenation. Each deck and frame gets a separate calculation.

- `joint` can read all 128 bands with weights that depend on the music.
- `local` keeps only the current band and up to four on each side in the
  attention step. Both versions retain the same frequency convolutions
  before attention, including the existing offsets of nine bands.
- `fixed` can read all bands. Queries and keys come from a Fourier
  encoding of band index with 16 sine and cosine pairs. The preferences
  can change during training and stay the same across frames at playback.
  Values still depend on the current music.

All arms use the same 20,920 parameters and initialization. The final
transfer starts at zero, so each model initially returns the original
stems. The new layer adds no recurrent state or extra file preview.

Reuse the centered file experiment's schedule, exclusions and objective.
Each of the eight shards has 140 commercial, 70 MUSDB and 70 MoisesDB
excerpts. Use all 2,240 training cuts from 198 recordings and 70 artists.
Each includes 88,064 warmup samples, 65,536 scored samples and a 4,096
sample tail. Cache 4,608 samples of preceding and 3,072 of following
context around the scored interval. Only the central interval contributes
to the loss.

Each update pairs two original examples with a solo or mute and a
transition involving a third artist. The ordinary loss assigns 20 percent
to the difference between Drums and Bass. The other 80 percent uses
waveform and compressed complex spectrum errors. Combine the ordinary
and control terms in a four-to-one ratio. Run four passes per shard,
4,480 updates per arm. Replay steps 2 and 1,121 with restored optimizer
and random states. Verify the cached features, model and input hashes
and use the registered CUDA device for fitting and music evaluation.

```sh
python -m stemgenrt.attention_remix_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.attention_remix_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.attention_remix_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --windows 1 --destination "$NEW_GRAPH"
```

Compare all arms on the same 5,110 physical inputs in four development
panels. Use zero padding at file ends. Check the original estimates
against the frozen records, replay 104 inputs and verify a second file
partition on 40 complete streams. Keep the audio thresholds for solos,
mutes, jumps, cold starts, cuts and fades. The separate file screen
allows up to 4,096 required input samples for one 512-sample group
including release alignment. It grants no live-input or host approval.

For an additional fader check, measure squared stereo errors for
Drums plus Vocals, Bass plus Vocals, the three foregrounds together,
and Drums minus Bass plus Vocals. Together with the individual
energies and the Drums and Bass sum and difference, these recover
all entries of the three-by-three foreground error matrix. Use the
last two moves to check the reconstruction. Each fixed fader mix has
a three-element vector of gains relative to Other. Its error against
an edit of the same dry input is the quadratic form on that vector.
The smallest and largest generalized eigenvalues of the reduction
against the release describe the weakest and strongest constant
moves. This diagnostic does not select an endpoint or change the
trained model.

## Protect isolated sources on a prepared file deck

The released foregrounds can include two estimates close to the input
and a residual that cancels one copy. A decision based on how loud the
other estimates are can mistake that for a full mix. Compare the
synthesized foregrounds directly with the original stereo input after
overlap-add, before the user moves any fader.

Start with the 128-band file model and its 2,048-sample windows. For
each 512-sample interval let x be the aligned input, p a released
foreground and q the proposed replacement. Compute each distance over
both channels. Weight the squared samples with a 16-sample sine-squared
taper at both ends and unit weight in the interior.

- `joint` uses three earlier and three later frames around the current
  one. Project q into the intersection of two balls centered on silence
  and x, with radii equal to the weighted distances of p to those points.
- `local` uses the same constraints with six earlier frames and the
  current frame. Both models receive stereo and phase information.
- `solo` uses the centered context with only the ball around x. This
  tests what the additional constraint on silence costs or contributes.

If z is the projected replacement, return p + w(z − p) for taper w.
The squared distance to either protected reference at each sample is
convex. Its sum is therefore at most the sum for p plus the weighted
change from p to z. The latter is nonpositive by construction. Verify
the realized unweighted energy for each block and foreground. Revert
that foreground to p if floating-point error exceeds 0.005 dB. This
bounds distance to the stated references over whole aligned blocks.
It makes no assumption about the correct instrument identity and gives
no such guarantee for Other, arbitrary sub-blocks or a requested remix.
Recompute Other by subtracting the three final foregrounds from x.

All three models share the 19,384 parameters of the original file
architecture. The zero transfer starts at the released estimates.
Training and playback apply the same projection. Only playback uses
the exported graph. No ground-truth stem or fader setting enters the
projection.

Reuse the centered file experiment's schedule, exclusions and objective.
Each of the eight shards has 140 commercial, 70 MUSDB and 70 MoisesDB
excerpts. Use all 2,240 training cuts from 198 recordings and 70 artists.
Each includes 88,064 warmup samples, 65,536 scored samples and a 4,096
sample tail. Cache 4,608 samples of preceding and 3,072 of following
context around the scored interval. Only the central interval contributes
to the loss.

Each update pairs two original examples with a solo or mute and a
transition involving a third artist. The ordinary loss assigns 20 percent
to the difference between Drums and Bass. The other 80 percent uses
waveform and compressed complex spectrum errors. Combine the ordinary
and control terms in a four-to-one ratio. Run four passes per shard,
4,480 updates per arm. Replay steps 2 and 1,121 with restored optimizer
and random states. Verify the cached features, model and input hashes
and use the registered CUDA device for fitting and music evaluation.

```sh
python -m stemgenrt.guarded_remix_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.guarded_remix_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.guarded_remix_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --windows 1 --destination "$NEW_GRAPH"
```

Compare all arms on the same 5,110 physical inputs in four development
panels. Use zero padding at file ends. Check the original estimates
against the frozen records, replay 104 inputs and verify a second file
partition on 40 complete streams. Keep the audio thresholds for solos,
mutes, jumps, cold starts, cuts and fades. The separate file screen
allows up to 4,096 required input samples for one 512-sample group
including release alignment. It grants no live-input or host approval.

For an additional fader check, measure squared stereo errors for
Drums plus Vocals, Bass plus Vocals, the three foregrounds together,
and Drums minus Bass plus Vocals. Together with the individual
energies and the Drums and Bass sum and difference, these recover
all entries of the three-by-three foreground error matrix. Use the
last two moves to check the reconstruction. Each fixed fader mix has
a three-element vector of gains relative to Other. Its error against
an edit of the same dry input is the quadratic form on that vector.
The smallest and largest generalized eigenvalues of the reduction
against the release describe the weakest and strongest constant
moves. This diagnostic does not select an endpoint or change the
trained model.

Independently check the final stereo output in double precision. Each
physical input contributes 128 complete scored blocks. Measure distances
to the input and silence for the two main models, and to the input for
the single-limit model. Add 1e-24 to both energies for the ratio and
allow 0.0051 dB for roundoff. Save each passage's largest ratio per arm
and protected reference. These checks cover the three foregrounds across
9,811,200 comparisons before counting replays.

## Train for moving faders on a prepared file deck

A fixed mix can hide a local error. If the separator improves the first
half of a passage and loses just as much on the second half, an artist
average can look unchanged. A DJ can expose only the second half.

Use the same centered model with two foreground distance limits in
each arm. The inner `GuardedRemix("joint")` always reads seven centered
frames. The outer label chooses a training objective. All three arms
have 19,384 trainable parameters. Start from identical weights and zero
transfer. Keep the released specialists frozen.

- `local` keeps the previous waveform, spectrum, Drums minus Bass and
  physical intervention terms.
- `static` adds a penalty for one setting of four gains shared by all
  65,536 samples of the ordinary passage.
- `joint` lets the worst setting change every 8,192 samples, about
  186 ms at 44.1 kHz. Use one set of gains for both stereo channels.

Use the original dry recording as the anchor for Other in both the
reference remix and the model remix. Form a row for each of the three
foreground errors. For each group compute the difference of two 3 by 3
matrices of error inner products, candidate minus release. Divide by
the dry energy of the entire passage, with a mean power floor of 1e-12.

For four linear fader gains between zero and one, let t contain each
foreground gain minus the Other gain. The extra normalized error is
t transposed times the difference matrix times t. Equal gains give
zero, so the maximum cannot be negative. A positive maximum spans the
full gain range because scaling the differences scales the error
quadratically. Complementing all four gains preserves the result.
Enumerate the six choices of two gains at opposite ends, then check
corners, concave edges and an interior maximum on each remaining
square. A flat maximum extends to a boundary. Keep the gain selection
out of the backward pass and differentiate the error at that setting.
Choose zero if no positive increase exists.

For the static arm maximize after adding the eight matrices. For the
joint arm add the eight maxima. Call the result E. Add the mean of
`0.06 * log1p((E / 0.01) ** 2)` to the ordinary loss. Leave the
physical control loss unchanged. The ordinary term still receives
80 percent of the total weight. The additional loss and its derivative
are zero when the estimate equals the release.

Use the same 2,240 ordinary excerpts from 198 recordings by 70 training
artists. Keep the eight shards, four passes, exclusion intervals and
two ordinary examples per step. Pair them with one physical solo or mute
and a transition involving a third artist. Use the same 4,608 preceding
and 3,072 following context samples around the scored crop. Take 4,480
CUDA updates per arm, replay steps 2 and 1,121 from saved states and
verify all cached inputs and sources before scoring.

```sh
python -m stemgenrt.moving_remix_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.moving_remix_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.moving_remix_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --windows 1 --destination "$NEW_GRAPH"
```

Compare all arms on the same 5,110 physical inputs in four development
panels. Use zero padding at file ends. Check the original estimates
against the frozen records, replay 104 inputs and verify a second file
partition on 40 complete streams. Keep the audio thresholds for solos,
mutes, jumps, cold starts, cuts and fades. The separate file screen
allows up to 4,096 required input samples for one 512-sample group
including release alignment. It grants no live-input or host approval.

Compute the same whole-passage stereo error energies as the protected
file experiment. On 426 ordinary passages and 424 transitions also save
the three squared errors and three cross products per interval. Include
direct energies of Drums plus Bass plus Vocals and Drums minus Bass
plus Vocals as independent checks. Evaluate in double precision on CUDA.
Count eight values for each of eight intervals and four outputs per
passage, including the release. Check all 217,600 values and reconcile
each set with the whole-passage measurements.

Check each foreground's distance to both the input and silence on all
128 complete blocks per scored input and all three candidate models.
This gives 11,773,440 checks before replays. Retain the previous 0.0051
dB tolerance. These checks cannot guarantee an improvement on an
arbitrary remix. Use the interval diagnostics only for analysis.

For an exploratory target, seek at least 25 percent less mean worst
extra error than the original objective across 213 artists. Require
the reduction on both unrestricted trajectories and a second test
with gains 0, 0.5 and 1, allowing at most two faders to move by one
level each per interval. Count the artists with excess above 1 percent
of dry energy. Require that count to stay level or fall in both tests.
Also retain at least 90 percent of the original objective's four-stem
gain over the release on every panel. Compare with the fixed penalty
separately. Keep the existing audio screen and timing review independent.

## Train the centered model with a variable foreground energy limit

A stem can improve when the correction restores energy in a kick
or bass note. The fixed limit on distance to silence forbids this
on every block. Test a measurable condition for raising the limit.
Keep the distance to the dry recording protected throughout.

Run the same centered 128-band model in three arms. For each completed
512-sample block let x be the stereo input and p a released foreground.
Use the same squared norm for both channels together. The allowance
is a fraction of the energy in p.

- `local` keeps the exact two limits of `GuardedRemix("joint")`.
  The name identifies the comparator. All three arms use the same
  centered seven frames.
- `uniform` permits up to twice the released foreground energy, about
  3.01 dB above it. Zero stays zero.
- `joint` varies the extra fraction between zero and one. Divide the
  smaller of the power in p and the power removed by subtracting p
  from x by the power in x. Here power means summed squared samples.
  Floor the denominator at 1e-18. Map this evidence linearly from
  1/16 through 1/4 onto the unit interval and clamp it there. For the
  resulting t, use the extra fraction `t² (3 − 2t)`.

This requires both energy in the estimate and a reduction in input
energy when that estimate is removed. A phase cancellation or a quiet
copy of a loud signal can fail one of these tests. A false positive
can still pass both tests. Check the physical solos and mutes.

Use the original 16-sample edge taper as the weight in the two squared
distances. Project the proposal onto the intersection of the two
allowed balls. When neither individual projection is feasible, project
onto the common circle. Increasing the squared radius about silence
by E moves the circle center toward x by `E x / (2 ||x||²)` in the
weighted geometry. Interpolate from p with the taper and verify both
unweighted limits. Fall back to p if the result exceeds the 0.005 dB
roundoff allowance. Form Other from the same input and the three
completed foregrounds.

Use the waveform, spectrum, Drums minus Bass and physical intervention
losses from the original protected model. Keep all three objectives
identical to isolate the effect of this limit. The released models
stay frozen. The transfer starts at zero with 19,384 trainable
parameters. No fader trajectories or identity labels enter the model.

Use the same 2,240 ordinary excerpts from 198 recordings by 70 training
artists. Keep the eight shards, four passes, exclusion intervals and
two ordinary examples per step. Pair them with one physical solo or mute
and a transition involving a third artist. Use the same 4,608 preceding
and 3,072 following context samples around the scored crop. Take 4,480
CUDA updates per arm, replay steps 2 and 1,121 from saved states and
verify all cached inputs and sources before scoring.

```sh
python -m stemgenrt.lifted_remix_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.lifted_remix_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.lifted_remix_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --windows 1 --destination "$NEW_GRAPH"
```

Compare all arms on the same 5,110 physical inputs in four development
panels. Use zero padding at file ends. Check the original estimates
against the frozen records, replay 104 inputs and verify a second file
partition on 40 complete streams. Keep the audio thresholds for solos,
mutes, jumps, cold starts, cuts and fades. The separate file screen
allows up to 4,096 required input samples for one 512-sample group
including release alignment. It grants no live-input or host approval.

Compute the same whole-passage stereo error energies as the protected
file experiment. On 426 ordinary passages and 424 transitions also save
the three squared errors and three cross products per interval. Include
direct energies of Drums plus Bass plus Vocals and Drums minus Bass
plus Vocals as independent checks. Evaluate in double precision on CUDA.
Count eight values for each of eight intervals and four outputs per
passage, including the release. Check all 217,600 values and reconcile
each set with the whole-passage measurements.

Independently reconstruct both limits from the release and dry audio
in double precision. Check every scored stereo foreground on 128
blocks per input. Add 1e-24 to each energy in a ratio. Allow 0.0051 dB
over the permitted value on each of 11,773,440 comparisons before
replays. Count how often the adaptive allowance opens or reaches full
size. Count how often either relaxed arm grows beyond the original
limit plus the same roundoff margin and how often the uniform arm
does so when the adaptive allowance would be closed. These counts
cover 1,962,240 foreground blocks.

For a separate exploratory target, seek a four-source improvement of
at least 0.20 dB over the strict comparator on each commercial panel
and no drop on either studio panel. Require all physical solo and mute
checks to pass. Across all 213 artists, allow at most five whose worst
fixed fader move adds error greater than one percent of dry energy
relative to the release. Keep the existing file screen, confidence
intervals and moving-fader diagnostics separate.

## Learn how much of a rejected correction to keep on a prepared deck

The protected transfer can discard a useful correction. Estimate how
far to move from the protected foreground toward the proposed sound.
Make a fresh decision for every 512-sample stereo block and every
foreground. Neither deck needs a persistent instrument identity.

Call the released foreground p, the stereo recording x and the strictly
protected foreground L. Use both limits and the 16-sample edge taper
of `GuardedRemix("joint")` to compute L. Take the vector from L to
the original tapered proposal. Limit its length to 40 percent of the
smaller of the norms of p and p − x. Use both channels together.

Let P, R and X be the respective squared norms of p, p − x and x.
Divide the smallest of P, R, X − P and X − R by X, with the
denominator floored at 1e-18. Map the result linearly from 1/64 to
1/8, clamp to the unit interval and call it t. Multiply the shortened
vector by `t² (3 − 2t)` to obtain D. This keeps the original distance
limits near silence, near the full recording and when removing either
component would materially increase the energy.

All three arms have the same centered seven-frame context.

- `local` uses L.
- `blend` uses L + 0.5 D.
- `joint` computes L + g D. Choose one gain g in the unit interval per
  stereo foreground and block.

If the maximum gain is c and the smooth multiplier is s, each output
distance is at most `1 + 0.4 c s` times its original radius, up to
roundoff. Check both squared distances after synthesis and allow
0.005 dB for roundoff. Fall back to L for a failed check. Always form
Other by subtracting the three foregrounds from the aligned recording.

Pool the proposed filter coefficients in eight equal frequency regions.
Concatenate 192 averages and 15 values describing the three foregrounds.
These include two relative powers, log change size and the two cosines
of the change with L and L − x. A 32-unit hidden layer with SiLU
activation feeds three sigmoid outputs. Start the final layer at zero.
The first learned gain is one half.

After the context crop, set the target for each gain to the closest
point to that foreground's reference on the segment. For a reference y,
clamp the inner product of D and y − L divided by the squared length
of D to the unit interval. Weight the regression by
`||D||² / (||D||² + 1e-5 X)` with denominators floored at 1e-18.
Zero displacement gives zero training weight.

Add 0.10 times the mean weighted squared regression error to the
waveform, spectral, Drums minus Bass and physical intervention objective.
Train the decision head in all three arms. Detach its inputs and targets
from the transfer. Only the learned arm uses the head in the audio path.
Each arm trains 19,384 transfer parameters and 6,755 decision parameters.
The released models stay frozen. No reference enters playback.

Use the same 2,240 ordinary excerpts from 198 recordings by 70 training
artists. Keep the eight shards, four passes, exclusion intervals and
two ordinary examples per step. Pair them with one physical solo or mute
and a transition involving a third artist. Use the same 4,608 preceding
and 3,072 following context samples around the scored crop. Take 4,480
CUDA updates per arm, replay steps 2 and 1,121 from saved states and
verify all cached inputs and sources before scoring.

```sh
python -m stemgenrt.advantage_remix_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.advantage_remix_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.advantage_remix_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --windows 1 --destination "$NEW_GRAPH"
```

Compare all arms on the same 5,110 physical inputs in four development
panels. Use zero padding at file ends. Check the original estimates
against the frozen records, replay 104 inputs and verify a second file
partition on 40 complete streams. Keep the audio thresholds for solos,
mutes, jumps, cold starts, cuts and fades. The separate file screen
allows up to 4,096 required input samples for one 512-sample group
including release alignment. It grants no live-input or host approval.

Compute the same whole-passage stereo error energies as the protected
file experiment. On 426 ordinary passages and 424 transitions also save
the three squared errors and three cross products per interval. Include
direct energies of Drums plus Bass plus Vocals and Drums minus Bass
plus Vocals as independent checks. Evaluate in double precision on CUDA.
Count eight values for each of eight intervals and four outputs per
passage, including the release. Check all 217,600 values and reconcile
each set with the whole-passage measurements.

Independently reconstruct both limits from the release and dry audio
in double precision. Check every scored stereo foreground on 128
blocks per input. Add 1e-24 to each energy in a ratio. Allow 0.0051 dB
over the permitted value on each of 11,773,440 comparisons before
replays. Count six events on
each of the 1,962,240 foreground blocks. These events cover partial
or full permission and growth in each distance beyond the strict
allowance for each of the two relaxed arms.

On ordinary music and transitions, recompute the learned model's
proposal and require bitwise playback agreement. For each of the
2,550 foreground passages save stereo error at zero, half, full,
learned and reference-selected movement. Also save the active block
count and sums of predicted and optimal gains. The reference choice
uses isolated targets after playback. It estimates the opportunity
on this segment and cannot be used during a set.

For a separate exploratory target, seek a four-source improvement of
at least 0.20 dB over the strict comparator on each commercial panel
and no drop on either studio panel. Require all physical solo and mute
checks to pass. Across all 213 artists, allow at most five whose worst
fixed fader move adds error greater than one percent of dry energy
relative to the release. Keep the existing file screen, confidence
intervals and moving-fader diagnostics separate.

## Keep pressure on large errors during fader moves

A louder foreground can improve a drum break and expose more leakage
on a solo. Measure both outcomes while testing a training penalty
whose derivative stays large when the error becomes severe.

Use the centered transfer with 19,384 trainable parameters and frozen
release outputs. Keep the original distance limit to the dry input on
every 512-sample stereo block. Recompute Other from the aligned input
after the projected changes to Drums, Bass and Vocals.

- `local` reproduces the two strict limits and the original training
  loss of `GuardedRemix("joint")`.
- `log` allows up to twice the original power in each foreground. Use
  the same moving fader loss as in `MovingRemix("joint")`.
- `joint` allows the same doubling of power. Use a one-sided Huber
  penalty for moving faders. Both relaxed arms use the projection
  and taper of `LiftedRemix("uniform")`.

For each ordinary crop let e be the increase in squared stereo error
relative to the release under the worst sequence of four gains.
Choose each gain continuously from zero to one. Maximize the increase
separately on eight consecutive intervals of 8,192 samples. Solve all
six squares of the gain problem as in the earlier moving fader loss.
Sum the maxima, then divide by the full crop's dry energy with a
mean-square floor of 1e-12. Equal gains give zero, so e is nonnegative.

The logarithmic term is `0.06 log(1 + (e / 0.01)²)`. Its slope peaks
at 6 when the excess reaches one percent of dry energy, then decays.
The Huber term is zero up to e = 0.001. Set
`t = max(0, (e − 0.001) / 0.005)`. Use `0.03 t²` up to t = 1 and
`0.06 (t − 0.5)` thereafter. Its slope with respect to e reaches
12 at e = 0.006 and stays there. This comparison changes the shape
and strength of the loss together.

Average the penalty over the two ordinary examples and add it to
the ordinary term. Keep all waveform, spectrum and Drums minus Bass
losses. Keep weights of 0.8 for ordinary music and 0.2 for physical
interventions. The gains are used only during training and scoring.
No extra inference weights, preview or track history are required.

Use the same 2,240 ordinary excerpts from 198 recordings by 70 training
artists. Keep the eight shards, four passes, exclusion intervals and
two ordinary examples per step. Pair them with one physical solo or mute
and a transition involving a third artist. Use the same 4,608 preceding
and 3,072 following context samples around the scored crop. Take 4,480
CUDA updates per arm, replay steps 2 and 1,121 from saved states and
verify all cached inputs and sources before scoring.

```sh
python -m stemgenrt.huber_remix_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.huber_remix_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.huber_remix_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --windows 1 --destination "$NEW_GRAPH"
```

Compare all arms on the same 5,110 physical inputs in four development
panels. Use zero padding at file ends. Check the original estimates
against the frozen records, replay 104 inputs and verify a second file
partition on 40 complete streams. Keep the audio thresholds for solos,
mutes, jumps, cold starts, cuts and fades. The separate file screen
allows up to 4,096 required input samples for one 512-sample group
including release alignment. It grants no live-input or host approval.

Compute the same whole-passage stereo error energies as the protected
file experiment. On 426 ordinary passages and 424 transitions also save
the three squared errors and three cross products per interval. Include
direct energies of Drums plus Bass plus Vocals and Drums minus Bass
plus Vocals as independent checks. Evaluate in double precision on CUDA.
Count eight values for each of eight intervals and four outputs per
passage, including the release. Check all 217,600 values and reconcile
each set with the whole-passage measurements.

Independently reconstruct both limits from the release and dry audio
in double precision. Check every scored stereo foreground on 128
blocks per input. Add 1e-24 to each energy in a ratio. Allow 0.0051 dB
over the permitted value on each of 11,773,440 comparisons before
replays. Count growth beyond the original limit plus that same
roundoff margin in each relaxed arm, in both and in each arm alone.
These counts cover 1,962,240 foreground blocks.

For a separate exploratory target, seek a four-source improvement of
at least 0.20 dB over the strict comparator on each commercial panel
and no drop on either studio panel. Require all physical solo and mute
checks to pass. Across all 213 artists, allow at most five whose worst
fixed fader move adds error greater than one percent of dry energy
relative to the release. Keep the existing file screen, confidence
intervals and moving-fader diagnostics separate.

## Separate stereo center and width on a prepared deck

The earlier centered transfer can move a complex fraction of any input
estimate to any foreground, with the same weights on left and right.
That ties the amount moved from the center of the stereo field to the
amount moved from its edges. Test whether relaxing that constraint
improves the four stems while keeping the mono mix usable.

Use the same four aligned frozen estimates, 2,048-sample window,
512-sample step, 128 frequency bands and seven centered frames as the
protected file model. Keep both distance limits on every foreground.
After overlap-add, apply the original taper and the strict projection
toward both silence and the dry signal. Recompute Other by subtracting
the three corrected foregrounds from the same aligned stereo input.

All arms have the same 20,560 parameters, shared initialization and
waveform, spectrum and Drums minus Bass objectives. The additional
layers are present in all training states. Multiply unused paths by
zero so all gradients exist and the optimizer can replay every step.

- `local` uses the original linked stereo projection of
  `GuardedRemix("joint")`. Hide the new cues and the second head.
- `split` applies different complex transfers to the sum and
  difference of the left and right inputs. Hide the new cues.
- `joint` also adds twelve stereo features to the first layer.
  They summarize the phase and magnitude of shared width between
  each pair of input estimates.

Use half the sum for mid and half the difference for side. Both heads
start at zero and produce 24 real values per band. Interpret them as
three by four complex matrices. Each real and imaginary coefficient
uses 0.6 times the hyperbolic tangent. Multiply the output of each
matrix by the same foreground activity factors. Add the two results
for left and subtract side from mid for right. The matrix for each
axis acts only on its own input. A mono signal cannot produce stereo
difference if all four input estimates and the histories are mono.

For each unordered pair of sources, multiply the first channel
difference by the complex conjugate of the second and halve the
result. Average over the bins of a band. Divide the real and imaginary
parts by the product of both sources' stereo root powers, using the
same energy floor as the linked model. Swapping left and right
leaves these products unchanged.

Use the same 2,240 ordinary excerpts from 198 recordings by 70 training
artists. Keep the eight shards, four passes, exclusion intervals and
two ordinary examples per step. Pair them with one physical solo or mute
and a transition involving a third artist. Use the same 4,608 preceding
and 3,072 following context samples around the scored crop. Take 4,480
CUDA updates per arm, replay steps 2 and 1,121 from saved states and
verify all cached inputs and sources before scoring.

```sh
python -m stemgenrt.axis_remix_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.axis_remix_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.axis_remix_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --windows 1 --destination "$NEW_GRAPH"
```

Compare all arms on the same 5,110 physical inputs in four development
panels. Use zero padding at file ends. Check the original estimates
against the frozen records, replay 104 inputs and verify a second file
partition on 40 complete streams. Keep the audio thresholds for solos,
mutes, jumps, cold starts, cuts and fades. The separate file screen
allows up to 4,096 required input samples for one 512-sample group
including release alignment. It grants no live-input or host approval.

Compute the same whole-passage stereo error energies as the protected
file experiment. On 426 ordinary passages and 424 transitions also save
the three squared errors and three cross products per interval. Include
direct energies of Drums plus Bass plus Vocals and Drums minus Bass
plus Vocals as independent checks. Evaluate in double precision on CUDA.
Count eight values for each of eight intervals and four outputs per
passage, including the release. Check all 217,600 values and reconcile
each set with the whole-passage measurements.

Independently reconstruct both limits from the release and dry audio
in double precision. Check every scored stereo foreground on 128
blocks per input. Add 1e-24 to each energy in a ratio. Allow 0.0051 dB
over the permitted value on each of 11,773,440 comparisons before
replays. All three arms use both strict limits.

On the same 850 ordinary and transition passages, record the energies
of the mono fold-down and the stereo difference. For a waveform with
channels L and R, accumulate half the squared sum and half the squared
difference. The former measures sending the usual mono average to
both speakers. Their sum must recover the stereo energy. Check the dry
input, all four targets, all four errors and three foreground error
pairs. Reject error products that imply negative energy.

Keep the original stereo eligibility, energy floor and artist weights
for both axes. Report paired intervals for each model against the
release, for the full model against linked stereo and for the
additional phase cues against separate transfers alone. Resample
artists for ordinary audio and artist pairs for transitions. The
exploratory mono target requires a nonnegative four-stem mean against
the linked control in each panel. A club's loudspeaker and room
response are outside this measurement.

For a separate exploratory target, seek a four-source improvement of
at least 0.20 dB over the strict comparator on each commercial panel
and no drop on either studio panel. Require all physical solo and mute
checks to pass. Across all 213 artists, allow at most five whose worst
fixed fader move adds error greater than one percent of dry energy
relative to the release. Keep the existing file screen, confidence
intervals and moving-fader diagnostics separate.

## Correct live audio inside the current 128-sample call

The hop experiment uses the three frozen streaming specialists. At
44.1 kHz it accepts one stereo hop of 128 samples and emits one hop.
Training and evaluation use the reference graph with 128 samples of
alignment. Discard one hop and flush with a single zero hop. For live
deployment, use the inline output in the deployment guide. It emits
the same waveform with 127 samples of alignment. Including acquisition,
the signal delay is 255 samples (5.782 ms). No correction reads another
call or waits for the rest of a track.

### Recover the useful part of a short spectrum

Use two previously emitted hops, the newly emitted hop and the
provisional contributions that the spectral decoders have just written
to their overlap states. Divide the latter by the same fixed overlap
denominator as the originals. Use the incoming mixture to reconstruct
the provisional fourth stem. Cap the combined power of those four
provisional signals at the combined power of the four emitted signals.
The Drums waveform branch contributes only to completed estimates.

Apply a rising half cosine to the first 256 samples and a falling one
to the last 128. Leave samples 256 through 383 flat. Compute a 512-point
real Fourier transform for each source and channel. Group the first 256
bins in sets of one, three, eight and twenty bins, with eight bands at
each width. Use per-source levels, stereo width, six complex pairwise
correlations, relative energy and frequency coordinates. A relative
floor of 0.001 and an absolute floor of 1e-7 stabilize the local phase
features when spectral power is small.

Project 32 features to 24 channels. Use the adjacent bands, six prior
feature frames and the current frame, then offsets of two and five
bands in both directions. Share a complex three-by-four transfer
between stereo channels. Its last layer starts at zero. Set the
Nyquist correction to zero. After inverse transformation keep only the
flat 128 samples of each change. No overlap from a later call enters
the result. Compute Other by subtraction after all three corrections.

### Compare three causal variants

All three use the same moving-fader Huber objective and the same
network size. The distance to the aligned dry signal bounds solo
error. The distance to zero bounds power when a stem is absent.
Apply both constraints to each 128-sample stereo foreground separately.
Taper the change over eight samples at each end. Recheck the two
energies after tapering and revert that foreground to its original hop
if either exceeds its bound by more than 0.005 dB.

- `local` keeps both squared distances at or below their original values.
- `joint` allows up to twice the original foreground power and retains
  the solo constraint. This is the primary candidate. The extra power
  can allow more leakage, so the measured mute checks still apply.
- `trailing` uses the same bounds as `joint` with zeros in place of
  the provisional decoder contributions.

### Train and verify the live model

Keep eight extra hops of estimates before each scored passage. The
first two supply sample history and the next six supply feature
history. Recompute the latter with the current weights at every update.
The feature history never receives target audio. Use the streaming
study's 1,120 ordinary examples, 280 solos, 280 mutes and 560
transitions. The ordinary term includes the Drums minus Bass error and
a penalty for the largest error increase over eight successive groups
of four independent fader gains. Evaluate this penalty only in training.
The common loss also retains the physical control terms.

Use 2,240 updates per arm with four shards and exact replay at steps
2 and 1,121. The optimizer, evaluation and preparation of the music
features all require the registered CUDA device. A change to inputs or
programs invalidates the run. Preserve the latest completed checkpoint
on interruption. Resume only after confirming the device and the plan.

```sh
python -m stemgenrt.hop_remix_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.hop_remix_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.hop_remix_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --destination "$NEW_GRAPH"
```

Compare the final moving averages across four artist panels. Include
cold starts, seeks, solo and mute controls, cuts and fades. Audit both
energy limits on every completed foreground hop in double precision.
These are development data. Audio quality, timing and listening are
separate requirements.

## Learn finer bass corrections from earlier output

This experiment leaves all three streaming models frozen. Every
128-sample call uses the two short histories, the newly completed
estimates and the capped provisional spectral tails already available
in the same call. It can also inspect summaries of earlier output.
It never needs the subsequent input block.

### Compare two frequency resolutions

Keep all 256 non-Nyquist bins from the existing 512-point spectrum.
For each of the eight source channels, multiply the current 128 samples
by a fixed 128 by 64 sinusoid matrix. Store 32 complex coefficients and
one energy value per hop. Combine the fourteen preceding summaries with
the current projection and the tapered partial projection. Rotate each
term by its position in a 2,048-sample analysis. This gives bins 0 through
31 at about 21.53 Hz spacing. The left taper is constant within a hop,
with amplitude 0.5 minus 0.5 times the cosine of the phase at its center.
It reaches one after ten hops.

The two spectra give 32 short bands and 16 bass bands. Sort the bands
by center frequency before exchanging local and temporal features.
Keep the short band's position first on a tie. Reuse the same 24-wide
network for all 48 bands and undo the permutation before applying the
complex coefficients. Each transfer acts on left and right equally.
The complete short correction and the low-frequency residual add.
The latter requires only the emitted 128 samples of the inverse
transform. Suppress its contribution to a stem when its current energy
falls below one quarter of its mean energy over the preceding history.

### Compare the controls

* **Local** uses both resolutions. Neither the distance to silence nor
  the distance to the dry input may increase on any foreground hop.
* **Joint** retains the dry limit. Extra foreground power depends on
  two measurements relative to dry stereo power. Take the smaller of
  the power estimate and the power removed by subtracting that estimate
  from the dry signal. Allow no increase up to 1/16 and up to double
  the initial power from 1/4 onward. Use cubic smoothstep in between.
* **Shallow** uses the joint limits and the same current estimates and
  tails. It uses only two preceding estimates in its spectrum and
  energy comparison. Keep six prior network frames in all three cases.

Check both distances again after applying the edge taper. Fall back
to the original estimate on a failed check. During evaluation recompute
the allowance independently using double precision on the actual
stereo waveform. A single hop cannot borrow power from a later one.

### Train and evaluate

Cache 20 preceding hops so every training step recomputes the six
prior embeddings with its current weights and fourteen prior estimates.
The optimizer sees 1,120 scheduled ordinary passages and 1,120
corresponding controls. The latter comprise 280 solos, 280 mutes,
280 cuts and 280 fades. Each arm takes 2,240 updates. Retain the same
moving-fader Huber penalty. Require exact replay of steps 2 and 1,121.
Use only the registered CUDA device. Preserve the completed checkpoint
on interruption and check the plan and input hashes again on restart.

```sh
python -m stemgenrt.lowband_remix_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.lowband_remix_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.lowband_remix_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --destination "$NEW_GRAPH"
```

Use the same four development panels, artist weights, confidence
intervals and physical controls as in the live hop study. Compare
Joint against the release and Local. Report the effect of the extra
history separately against Shallow. Quality and playback deadlines
must both be checked before any change to deployment.

## Condition live transfer on existing worker states

The three frozen separators already return their last GRU outputs on
every call. Use these signals to adjust how the short spectral model
redistributes sound. The audio, optimizer schedule, targets, controls
and power rules match the live hop experiment. The model never needs a
later call or a prepared track.

### Reuse the recurrent outputs

Read the final layer of global states 2, 7 and 11 in Drums, Bass and
Vocals order. Concatenate their 192, 160 and 192 values. Feed both
the current vector and its difference from the preceding vector to a
32-unit layer with SiLU, followed by 96 bounded outputs. On the first
call, use the worker's initial state for the preceding vector. The
analysis shares the worker computation. Each deck keeps its own state.

For each of the 24 channels apply a gain of one plus tanh and an offset
of half tanh to all 32 frequency bands. Apply one pair of vectors before
the first neighbor operation and a second pair just after temporal
mixing. The existing frequency and time layers, the 512-point analysis,
the partial decoder terms and the six preceding feature frames stay in
place. The network has 49,296 parameters and a budget of 420,352 dense
multiply-adds per hop, including the two modulations and the complex
transfer. Measure transform, activation and scheduling costs separately.

* **Local** uses the worker states. Enforce the two strict distance
  limits for every foreground, to silence and to the dry signal.
* **Joint** keeps the dry limit. Allow up to twice the original
  foreground power on each stereo hop.
* **Blind** uses Joint's distances. Set both modulations to identity.
  Its spectral path matches the shorter model for the same weights.

All three start from the same weights. Apply the power checks again on
the tapered waveform and revert the affected hop on failure. Measure
the difference between Joint and Blind on the same artists to isolate
the effect of the worker states. Compare Joint against Local and the
release using the existing four-panel quality rules.

### Train and replay

After the common warmup, keep eight preceding output hops. The first
two supply spectral history and the next six rebuild the temporal
history with current weights. For each aligned estimate cache its
worker outputs. The preceding vector for the first rebuilt feature
comes from the second history hop. No target enters this calculation.

Use the registered CUDA device for all optimizer updates and replays.
Retain the latest completed checkpoint on interruption and recheck the
plan, all sources, inputs and device before an authorized resume.
There are 1,120 ordinary inputs paired with 280 solos, 280 mutes, 280
cuts and 280 fades. Retain the moving-fader penalty for ordinary music,
2,240 updates per arm and exact replay at steps 2 and 1,121.

```sh
python -m stemgenrt.worker_remix_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.worker_remix_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.worker_remix_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --destination "$NEW_GRAPH"
```

The default deployment graph emits the live alignment directly.
Training and waveform audits keep the original synthesis alignment
internally. Compare the same physical samples after trimming 127
samples from the live path or 128 from the internal reference.

## Joint waveform and spectral correction for live input

The hybrid transfer reads the same three worker states as the worker
model. It uses them to predict stereo filters for each boundary of
the current hop. It keeps the spectral model's original frequency
network and applies the two changes together before enforcing either
distance limit.

### Waveform filters

Read the most recent global GRU layer of Drums, Bass and Vocals in
that order. The previous and current vectors each have 544 numbers.
A shared network maps each vector through 96 hidden units to 408
coefficients. Each set forms two banks of three outputs by four
inputs with 17 taps. The modes are mid and side. The tap offsets
are zero and both signs of 1, 2, 4, 8, 16, 32, 64 and 128 samples.

Read samples from the last completed hop, this estimate and the
partial synthesis terms already returned in this call. Cap those
partial terms at the current estimate's total energy. A positive
offset that crosses the estimate boundary uses the capped partial
values. A later worker call can never supply a sample. Both filter
banks see the same signals. Crossfade their outputs over 128 samples
and apply the spectral activity gates. Recompute the two endpoints
from the worker states so no filter prediction enters the next call.

* **Joint** adds this waveform change to the spectral proposal. Keep
  the distance to the original mixture and allow twice the original
  power of each foreground stem.
* **Local** runs the same model with the strict power limit.
* **Spectral** sets every time-domain coefficient to zero with the
  Joint limits. For identical spectral weights this reproduces the
  shorter spectral transfer.

Use the same taper and post-projection checks as the original
spectral model. Recompute Other as the ordered residual after both
changes. The 103,176 trainable parameters add 669,696 dense
multiply-accumulates per hop, counting both sets of coefficients.
The two additional state tensors still contain 6,656 floats total.

### Training and replay

The live separator receives one stereo signal from the DJ mixer.
For transitions, apply the same fade or cut to the two songs and to
their corresponding reference stems before running the three workers.
The model cannot access the individual player outputs or fader positions.

The worker cache already contains the aligned previous and current
summaries. Retain eight preceding output hops. Two supply the initial
spectral context and the next six rebuild the band embeddings with
the current weights. No gradients or state travel back into the three
original workers.

Use the registered CUDA device for every update and replay. Preserve
the last completed checkpoint on interruption. Check the plan,
inputs, sources and GPU before an authorized resume. Train each
variant for 2,240 steps with the same moving-fader penalty, replay
steps 2 and 1,121 and evaluate the final exponential moving average.
Use 1,120 ordinary inputs paired with 280 solos, 280 mutes, 280 cuts
and 280 fades. Evaluate waveform changes against Spectral separately
from the two power limits.

```sh
python -m stemgenrt.hybrid_remix_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.hybrid_remix_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.hybrid_remix_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --destination "$NEW_GRAPH"
```

The default graph consumes and emits 128 samples per channel with
127 samples of alignment, for 255 samples including acquisition at
44.1 kHz. Raw internal waveform measurements use 128 samples of
alignment. Trim the respective prefixes to compare the same signal.

## Cross-stem attention for one live stereo signal

The [DeFormer paper](https://arxiv.org/abs/2612.27220) studies how
interactions between latent instrument estimates affect source
separation. This experiment tests a small, independent implementation
with the existing released workers and four output stems. It uses
the same training examples and targets as the preceding live
experiments. No external weights, teacher or additional labels enter
training.

### Current-band comparison

The separator receives the left and right channels of a single mixed
signal. Drums, Bass and Vocals process each block in parallel. Their
latest estimates and the remaining signal give four estimates in
each of 32 frequency bands. The shared encoder sees six previous
feature frames and the current frame. Its 24 contextual features
include the relative phases of the stereo estimates.

Each stem has its own projection. Append that estimate's band energy
share, log power, side fraction and total energy share to the context.
For the three workers, add an independent projection of the last
global recurrent layer and its change since the previous block. Other
uses the residual features directly. There is no fourth worker.

In each band, split the 16 outputs per stem into a four-value query,
a four-value key and an eight-value message. Normalize each query
and key by the square root of one plus its mean square. Divide the
pairwise dot products by two. A fifth score of zero supplies a choice
that contributes no message. Apply softmax across these options and
add the weighted messages to each receiver's own message. The
messages and the final projected change each use a hyperbolic
tangent. A 32-to-24 projection adds that change to the common band
features before the wider frequency layer. The existing complex
transfer, foreground limits and exact residual assembly follow.

### Controls

* **Joint** allows each receiver to select all four estimates and
  the zero option. The foreground power limit is twice the original
  power. The distance to the input cannot increase beyond the
  existing numerical tolerance.
* **Local** permits each receiver to select its own message and the
  zero option. The shared encoder and final projection are unchanged.
  This isolates communication through the attention weights while
  preserving the same number of parameters and the same power limits.
* **Strict** uses the Joint attention pattern with the original
  foreground power as its ceiling.

The primary comparison evaluates Joint against both Local and the
released separator. The Joint versus Strict comparison measures the
effect of the power ceiling. Score all four panels with the same
artist pairs, fades, cuts, isolated stems and absent stems. Report
the commercial subset separately. The architecture contains 31,384
trainable parameters and adds 486,400 dense multiply-accumulates per
hop, counting both attention products. This count excludes transforms,
normalization, nonlinear operations, scheduling and memory movement.

### Checking which messages matter

For diagnostic inference only, construct `RoutingProbe` from
`stem_attention_remix_evaluation` using a frozen Joint adapter.
This copies its coefficients and leaves the trained model unchanged.
All probes keep the original direct path for each stem.

* `equal` assigns 0.2 to each of the four messages and the zero option.
* `flat_cross` keeps each receiver's own and zero weights, then divides
  the remaining probability equally among the other three stems.
* `drop_cross` keeps the own weight and sends the other three messages
  to zero without renormalizing.

Use the same input features, worker states and history for each
comparison. These interventions test sensitivity of fixed weights.
The separately trained Local control tests whether learning the
cross-stem connections improves quality.

### Training, recovery and export

Use the registered CUDA device for every fit, replay and optimizer
update. Verify the original plan digest, data and source bindings
before an authorized resume. Recover the last complete checkpoint
with optimizer, moving average, random state and input position.
A device failure ends training. Keep the same initialization seed,
1,120 ordinary inputs, 280 solos, 280 mutes, 280 cuts, 280 fades and
moving-fader objective in all three variants. Train 2,240 steps per
variant and replay steps 2 and 1,121. Only the final moving average
enters evaluation.

```sh
python -m stemgenrt.stem_attention_remix_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.stem_attention_remix_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.stem_attention_remix_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --destination "$NEW_GRAPH"
```

The public streaming module, default ONNX export and inline C++ path
use 127 samples of alignment. Including acquisition, signal delay
is 255 samples at 44.1 kHz. The internal training tensors use
synthesis coordinates. The reference export retains those coordinates
for comparison only. Pairing the same physical samples after alignment
gives the same waveform.

## Fresh excerpts on repeated training visits

The visit experiment tests whether the model benefits from a wider
range of music at the same number of updates. It keeps the live
cross-stem attention model, initialization, frozen workers, targets, moving
fader loss, artist splits and validation program. Only the start
times of training passages change.

A fixed schedule covers 1,120 addresses across 175 songs by 70
artists. Each address has four visits and keeps the same recording,
view and donor index. The first visit always uses the original
start. For later visits, `stemgenrt.live_visits` packs disjoint
intervals on a 4,096-sample grid within the same recording. Exclude
reserved intervals, earlier specialist inputs and the original
passages, including their warmups. A deterministic hash distributes
the available intervals across addresses. If there is no fresh
interval for a slot, reuse its first passage.

The registered schedule has 4,480 slots and 3,960 distinct
recording and offset pairs. There are 520 fallbacks. Each slot
provides one ordinary input and one controlled input. A transition
uses both its source and donor offsets from the same visit. Mix
them into **one stereo waveform** before separation. Each input
has 88,064 warmup samples and 65,536 scored samples.

### Cache and recovery

Keep a single group of 280 pairs on the registered GPU at any
time. Each of four shards has four visits of 140 updates. Record
each cache's source shard, visit, offsets, donor offsets and
feature hashes in ascending address order. A checkpoint binds the
receipts through its last completed update. At the boundary between
visits the next update loads the new cache. The preceding
checkpoint still authenticates the earlier caches.

The original fixed-cache trainer retains its four receipts and
560 updates per shard. Training plans select the matching cache
layout. A digest for one layout cannot resume a checkpoint of the
other. Repeating the first visit to each shard should reproduce
the original feature digests. The first 140 updates should match
the fixed-cache run exactly.

Use the registered CUDA device for every update and replay. Keep
the last complete checkpoint if the GPU becomes unavailable. A
resume uses the same command with the same authenticated plan
and allocated records directory.

```sh
python -m stemgenrt.visit_remix_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.visit_remix_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.inline_output --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --destination "$NEW_GRAPH"
```

Evaluate the three final exponential moving averages on the same
registered four panels. Check the first part of transitions, full
passages, solos, mutes, fader changes, recovery and signal timing
before considering a release change.

## Frequency-specific worker states in a live stereo mix

The next section describes the full frozen-worker protocol supported
by `band_state_remix_training`. The active short comparison uses
`recurrent_screen_training`, described under joint recurrent training
below. Each procedure has its own plan and checkpoint format.

The cross-stem attention model already projects the global states
of the Drums, Bass and Vocals workers. This experiment also reads the
last layer of their local GRUs. These states describe narrower parts
of the spectrum and arrive in the same call as the estimates. No new
network processes the input signal.

### Band alignment

Use one bias-free linear projection per worker, shared by its bands.
Drums and Vocals each have 20 vectors of length 96. Bass has 17 of
length 80. Each projection returns 16 values. Add a weighted average
of these values to the matching global worker projection before
computing queries, keys and messages. Initialize all three local
projections to zero. Other still uses the residual estimate.

The correction uses a 512-point Fourier transform and the workers
use 1,024 points. For each correction bin `k`, count the worker bin
`2k` twice and its two neighbors once. Skip negative frequencies.
Sum these counts over the bins in each correction band, group them
by worker band and normalize each row to sum to one. These fixed
maps route the current local state. Its previous value is unused.

* **Joint** aligns each local projection with its output frequencies.
* **Local** is the rotated control. It shifts each of the same three
  maps by 16 rows, half of the 32 output bands. This permutation
  preserves all projected values and their total energy. Both arms
  can use all four messages, including communication across stems.
  Both cap foreground power at twice its original value.
* **Strict** uses the Joint maps and caps foreground power at its
  original value.

The three arms have 35,736 trainable parameters each. The refinement
uses 598,784 dense multiply-accumulates per hop including 83,200 in
the local projections and 29,184 for dense routing. The native
implementation skips zero routing coefficients. The counts exclude
transforms, activations, normalization and state management.

Keep the repeated schedule of 1,120 ordinary training inputs, the
same 175 recordings, initialization seed, targets, fader objective,
four development panels and final moving average. Frozen worker
features now include 5,200 additional FP32 values per call. A cache
of 280 pairs with 520 calls per input uses 6,056,960,000 more bytes
on the GPU. The cache is for training only.

### Training and checking the comparison

Use the registered CUDA device for all 2,240 updates in each arm,
including the separate reproducibility checks at steps 2 and 1,121.
Verify the plan, source, checkpoint and data hashes before an
authorized recovery. Resume from the last complete checkpoint with
the same optimizer state, data position, moving averages and random
state. Stop if the registered GPU becomes unavailable.

```sh
python -m stemgenrt.band_state_remix_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.band_state_remix_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.band_state_remix_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --destination "$NEW_GRAPH"
```

Compare Joint with the rotated control, the unmodified release and
the earlier cross-stem attention model trained on these same input
excerpts without the local projections. Check solos, mutes, fades
and cuts in addition to ordinary separation. A gain against rotated
routing alone is insufficient to justify adding the projections.

For diagnostics, `band_state_remix_evaluation.StateProbe` copies a
frozen Joint adapter. Use `no_local` to remove all three local terms,
`pooled` to average each worker's terms over its 32 output bands, or
`rotated` to shift the terms by 16 bands. The `no_drums`, `no_bass`
and `no_vocals` probes remove one local term at a time. Every probe
retains the global projections, worker estimates and attention
weights learned during training. The attention probabilities can
change with the features. Probes measure dependence on a feature
with fixed weights. Use the separately fitted rotated control to
test how much a network can compensate during training.

## Joint recurrent training at fixed stereo latency

This screen tests two separate questions. Does the current band state of
each worker help? Does adapting the three workers together improve what
the four outputs can recover? Use a single stereo mixer output throughout.
All four candidates start from the same trained per-band attention head.
The new local projections start at zero, preserving its initial estimates.

| Arm | Information supplied to attention | Trainable parameters |
| --- | --- | --- |
| `global` | Global worker observations, local values zeroed | Attention head |
| `rotated` | Global and local, shifted by 16 output bands | Head and local projections |
| `aligned` | Global and local, routed by physical frequency | Head and local projections |
| `joint` | Same aligned observations | Same head and all 12 existing worker GRUs |

Each worker has two local and two global GRUs. In the joint arm, all
four reference waveforms contribute to the same loss. Gradients can
change the workers as well as the final estimates. The other three
arms reuse frozen recurrent features within an update. The encoders,
mask decoders and waveform synthesis weights remain fixed. The joint
arm recomputes its own history every update. Warm-up is detached and
the last 520 hops retain gradients, including the eight preceding hops
needed for the refinement. No frames from a future call enter inference.

The spectral features and the preview energy limit use exact square
roots in the forward pass. During recurrent training a ratio of exactly zero has a zero
subgradient. This avoids an undefined derivative on silence, hard cuts
and empty frequency bands while retaining the original gain for quiet
signals. Inference performs no extra calculation.

### Training and recovery

Use page 1 of the visit schedule, the second visit to the first shard.
It covers 109 songs by all 70 training artists. Each of 140 updates
contains two ordinary passages, a mute or solo of the first, and one
fade or cut involving the second. A transition is mixed into a stereo
waveform before separation. Use the existing joint objective with its
moving-fader penalties, identical examples, order and head learning
rates in every arm. The head peaks at 0.0003. The recurrent weights
peak at 0.00006. Both rates ramp for ten steps and follow a cosine to
one tenth of peak. Clip the norm of each trainable group at 0.5. Use
the final moving average with decay 0.95.

The screen requires its own registered plan and the recorded release
workers, worker-state reference, starting attention checkpoint, visit
schedule and bound recordings. Training and scoring require the named
CUDA device. Replay updates 2 and 71 from independent reloads. Compare
the full model and optimizer state, random state and history. Save
atomic recovery snapshots every ten steps and at the replay boundaries.
Only an authorized recovery can resume the exact same run. Stop on a
pause or loss of CUDA.

```sh
python -m stemgenrt.recurrent_screen_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.recurrent_screen_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.recurrent_screen_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --destination "$NEW_GRAPH"
```

### What qualifies for a longer trial

Use two passages from each of 213 held artists and all 106 pairings for
cuts and fades. For solo and absent-stem tests take the first four
artists from each collection in each panel. These 1,362 inputs include
512 physical controls. Repeat the first artist and pair in each panel.
Check the input, label and release waveform hashes against the original
recordings. Both screens score one stereo example at a time. Use the
original 32,768-sample blocks from the first warm-up sample through
the final zero hop. CUDA batch size and block boundaries can change
floating-point predictions, especially on nearly silent estimates.
The training crop still detaches warm-up at the original boundary.

Report mean four-stem gain for active
artists with 20,000 paired resamples. The subsets and the single
training seed limit the conclusions.

In each panel, require at least 0.20 dB over the starting model and
0.05 dB over the same aligned model with frozen workers. Both lower
confidence bounds must be positive. Also require a positive gain over
the worker-state reference. Allow at most 0.05 dB loss on any one
stem or transition type, and 0.10 dB loss on any of the named or
remaining-stem control measurements against the starting model.
Passing the screen calls for a full evaluation. It cannot qualify
a model for deployment.

Report a separate stretch goal on the sum of squared errors across
the four outputs and all ordinary passages. A ratio of 0.01 to the
starting model is a 100-fold error reduction, or 20 dB. For outputs
that sum to the mixer signal, the squared difference between the
mixer signal and the sum of the references, divided by four, is a
lower bound on this error. The bound allows the entire mismatch to
be split equally across the outputs. It says nothing about how much
of the remaining error a causal estimator can recover.

## Does a change in the mix reach the right output?

A separator can reconstruct the input perfectly and still put a change
in the wrong instrument. In this study each training update includes a
physical intervention. Halve one reference stem and subtract the removed
part from the original stereo mix. The other three references stay the
same. Repeat for the other ordinary recording using a different stem.
Process both new mixtures independently, starting from their own warm-up.

The two arms have exactly the same examples. Their common loss uses
the original two passages, a solo or mute and a fade or hard cut.
Both also receive the two attenuated passages. Let `e` and `f` be the
four signed stereo waveform errors on a passage and its quieter version.
The additional quadratic cost distinguishes the arms.

| Arm | Cost before normalization |
| --- | --- |
| `direct` | Half the sum of the squared errors on the two versions |
| `response` | Half the squared difference between the error vectors |

Both costs have the same diagonal coefficients. Subtracting the inner
product between errors gives the response cost. A fixed bias common to
both versions therefore contributes zero to this term. Changing the
wrong instrument raises it even if the estimates still sum to the input.
The common objective still measures the absolute error.

Sum over the four outputs and average over stereo channels and samples.
Divide by the power of the removed signal plus one tenth of the original
mix power, floored at 1e-10. Set the additional cost to zero when the
removed signal power is at most 1e-12 or the original stem power is
at most 0.001 of mix power. Average over the two pairs and multiply
by 0.20 before adding this term to the joint moving-fader loss.

### Training and evaluation

Use the same 140 steps, passage addresses, source checkpoints and
holdouts as the recurrent screen. The first intervention cycles through
Drums, Bass, Vocals and Other in that order. The second uses the source
two positions ahead, wrapping around. Each stem changes 70 times,
independently of the older mute and solo labels. No training intervention
is selected by a prediction, an error or a held-out result.

Both arms train all 7,866,572 worker parameters and the existing 35,736
attention parameters. The workers include the analysis encoders, masks,
local and global recurrences and the Drums waveform path. The analysis
and synthesis windows remain fixed. Use a peak learning rate of 0.00006
for all worker parameters and 0.0003 for the attention head. The ten-step
ramp, cosine schedule, group clipping at 0.5, AdamW settings and final
moving average with decay 0.95 match the earlier screen. Only the
registered CUDA device may perform a fit or optimizer update.

Write a complete, atomic recovery image every ten updates and on both
sides of updates 2 and 71. At each replay point, keep the image from the
previous step intact until two executions agree. Restore all module
weights, moving averages, optimizer tensors, random states, sample
identities and history for the second execution. Keep the hashes of the
pre-step checkpoint and both results in the endpoint. Stop on a pause
or loss of CUDA. Resume only on explicit authorization with the same
registered source, data and runtime.

```sh
python -m stemgenrt.stem_response_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.stem_response_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.stem_response_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm response --destination "$NEW_GRAPH"
```

Compare the ordinary passages of 213 held artists, all 106 artist pairs
and the fixed physical controls. The 256 full removals in the 512
controls allow a separate response measurement. For every eligible
removal, compare the change in all four predicted waveforms with the
known removed signal. Report the response along the correct signal, the
error on its own channel and the change in all three wrong outputs.
Divide summed energy by summed removed-signal energy. Omit sources whose
energy is at most 0.001 of mix energy or 1e-10. A missing observation has
no reported ratio. The diagnostics reuse the same predictions and play
no role in candidate selection.

For a longer trial require at least 0.20 dB over the starting attention
model and 0.05 dB over Direct on every panel. Both 95% paired intervals
must exclude zero in the favorable direction. Also require a positive
gain over the earlier recurrent model and the worker-summary model.
Allow at most 0.05 dB loss per stem or transition and 0.10 dB loss per
named or remaining-stem control against the start. Keep the independent
hundredfold error criterion and full evaluation requirement. All four
panels have been examined in earlier studies. Confirmation on new
recordings and real-time device tests remain necessary.

## Can one worker use another worker's history?

[DeFormer's source interaction](https://arxiv.org/html/2612.27220v1#S4.SS2)
motivated a smaller causal test. Each of the three existing specialists
still takes the same stereo signal. Place one attention operation between
its two recurrent layers. Keep the final four-stem attention readout in
both arms. This experiment changes the information entering the second
recurrent layer and adds no further analysis frame.

The first layer makes a query for each frequency band from the current
local and global representation. Keys and values come from the preceding
hop's first local GRU output. For multiple hops, prepend layer zero of
the initial state to the trajectory and discard the final value. The
first query after a reset therefore receives zero values. A one-hop
graph reads the saved state directly.

Use separate bias-free projections for Drums, Bass and Vocals. Their
20, 17 and 20 bands give 57 positions. Each query, key and value has
width eight. Scale the dot product by the inverse square root of eight.
Add a frequency preference of minus half the squared distance in octaves
between band centers, floored at −4.5. Compute the center as the midpoint
of the band's bin edges. Apply softmax over positions and project each
message back to the receiver's width. Add it to the first layer's output.
Initialize that last projection to zero.

| Model | Messages available between recurrent layers |
| --- | --- |
| `self` | Only the receiver's own bands |
| `cross` | All 57 bands |
| `masked` | Restrict the trained cross model to its own bands during scoring |

The first two variants train from identical parameters with independent
optimizer and moving-average states. Masked playback copies the trained
weights unchanged. Compare against both the separately trained control
and the same model with incoming peer messages blocked.

Use the same 140 updates, original passages, edits, targets and response
loss as the paired attenuation study. All 7,866,572 worker parameters,
35,736 readout parameters and 8,704 new parameters train together. The
new group uses the same warm-up, cosine decay and 0.5 gradient limit,
with a peak rate of 0.0015. Use the previous rates for workers and
readout. Both arms save and restore all three AdamW parameter groups
and repeat updates 2 and 71 from complete checkpoints. The state
includes the training cursor, runtime, random streams, input identity
and moving averages. Train and replay only on the registered GPU.
A pause or CUDA failure requires explicit authorization to resume.

```sh
python -m stemgenrt.latent_exchange_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.latent_exchange_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.latent_exchange_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm cross --destination "$NEW_GRAPH"
```

Keep the same 1,362 held recordings and 256 source removals. Score each
recording separately with 32,768-sample blocks and check the release
waveform hashes. In every panel require at least 0.20 dB over starting
attention and 0.05 dB over self attention with both lower paired bounds
above zero. Require a positive mean against masked playback, the preceding
response model and the worker summary model. Retain the limits on
individual stem, transition and control losses. Report the ratio of
pooled squared errors separately. All comparisons are development tests.
A passing candidate needs confirmation on fresh recordings.

## Can a different backing improve a single-input separator?

The complementary blend study trains every parameter of the three workers
and the joint attention readout used for paired stem response. Each of the
two models has 7,902,308 trainable parameters. The interlayer exchange is
a separate reference model. The blend controls and the additional mixtures
are used only for training.

Use the original sixteen training visits and order. These provide 3,960
distinct excerpts from 175 recordings by 70 artists, with 1,467 different
artist pairings. Every passage includes 88,064 warm-up samples and 65,536
supervised samples. The optimizer sees 2,240 updates per model. Each
update includes two unmodified stereo passages from different artists, a
solo or mute, a cut or fade, two complementary blends and one additional
example with a single instrument exposed.

For recordings A and B, form the two mixes `c A + s B` and `c B - s A`
with cosine and sine gains. Both channels get the same gains. Rotate all
four labels independently using their assigned angles. Use a common
rotation for the discrepancy between the recorded audio and the sum of
the labels. This keeps each instrument's combined energy across both
examples constant up to float rounding.

* `shared` uses the same rotation for all instruments.
* `separate` gives each instrument a different rotation. The angles have
  absolute values 11.25, 33.75, 56.25 and 78.75 degrees. Both arms have
  identical counts for every angle and sign on every source.

Keep the moving-fader objective on the four original examples. Add a
blend loss weighted by 0.45. Three quarters of this term supervise the
remixed waveforms directly. The remaining quarter compares each estimate
with the same rotation of the estimates on the two original recordings.
Compute both losses relative to the combined source power of the original
pair with a floor of 1% of the dry power.

The additional example uses the more energetic occurrence of the chosen
instrument from the two original tracks. Retain its level and either remove
the rest or lower it by 24 dB. Include the complete warm-up. Each of the
eight settings occurs 280 times. The extra loss has weight 0.15 and is zero
when the chosen instrument is absent or below the activity floor.

Use FP32 AdamW on CUDA. Ramp the readout and worker rates to 0.0003 and
0.00006 over 80 updates, then decay each to one tenth of its peak. The
moving average uses 0.99. Save the complete training state atomically at
least every 20 steps. Repeat steps 2, 141, 1,121 and 2,101 after restoring
the preceding checkpoint. Three repeats cross a page boundary. Verify the
audio hashes and offsets of every consumed page and require exact optimizer,
random state and parameter replay.

```bash
python -m stemgenrt.stem_blends_training fit --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.stem_blends_training score --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.stem_blends_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm separate --destination "$NEW_GRAPH"
```

The trajectory reports use the first ordinary excerpt of 32 fixed control
artists at steps 140, 560, 1,120, 1,680 and 2,240. They never select the
checkpoint, change the learning rate or update the parameters. Evaluate
the final moving averages on all 1,362 stereo inputs. Check the release
hashes and reproduce the final trajectory measurements.

Each panel must improve by 0.20 dB over starting attention and 0.05 dB
over shared blending. Both comparisons need positive lower bounds. Also
require positive gains over the previous worker, response and interlayer
models. Allow at most 0.05 dB loss per stem or transition and 0.10 dB on
each solo or mute control. Report total squared error separately.

## Which stem should carry a strong frequency component?

The assignment experiment compares a single new fit with the completed
`separate` blend model. Both start from the same three frozen specialists
and trained attention head. Every new fit trains the 7,902,308 parameters
of the three workers and their correction together. At playback this is
the same single-input model. The extra supervision only runs in training.

Use all 2,240 updates of the separate-blend recipe above. The first update
has no new term. Check its losses and the two gradient norms exactly against
the saved control history. For subsequent steps add 0.75 times the following
objective on the two original recordings and both complementary blends.
The physical controls and exposed-source loss stay unchanged.

1. Transform each estimate and each stereo reference with 1,024 and 4,096
   sample sine windows, 75% overlap and zero padding at the edges. Scale the
   one-sided coefficients to preserve squared waveform energy. Sum both
   channel powers for each source.
2. At each time and frequency choose the reference instrument carrying
   more than half the source power. Ignore ties. Increase its confidence
   linearly from zero at 50% to one at 90%. Weigh each frame according
   to its weakest instrument's energy share across frequencies, from zero
   when it is silent to full weight at 1%.
3. Project each of the four estimated spectra onto the leading reference.
   Use the real part of the complex stereo inner product divided by total
   reference power with a small floor. Apply a softmax across the four
   outputs with temperature 0.25. Compute a target distribution with the
   same projection of the four references. This accounts for overlap,
   correlated signals and polarity. A missing output can receive a gradient
   even when its own predicted power is zero.
4. Minimize the KL divergence from the target distribution to the estimated
   distribution. Weight cells by the leading power, confidence and activity.
   Normalize per passage and leading instrument with a floor equal to 1%
   of total reference power. Average over instruments, recordings and scales.
   The original waveform losses still supervise errors perpendicular to the
   selected stereo direction.

### Reproduction and recovery

The plan includes `blend_source` with the path and SHA-256 of the previous
plan. Bind the earlier recovery image, final endpoint, page receipts, five
previews, result and 319 measurement files as inputs. The earlier optimizer
and fitted weights serve as evidence. The candidate starts from the original
initialization and uses its own CUDA optimizer.

```bash
python -m stemgenrt.stem_assignment_training fit \
  --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.stem_assignment_training score \
  --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
```

Use the registered GPU and environment. The recovery file binds the current
data pages, network, AdamW state, moving average, random state and history.
An explicitly resumed run checks those records before continuing. Restore
and independently repeat updates 2, 141, 1,121 and 2,101 from the prior
recovery image. Match all four replays, including the data transitions.
The five previews never influence selection or training.

Score all 1,362 stereo cases and check every common model waveform against
the earlier result. In addition to the usual artist, transition and physical
control checks, measure the passages where each instrument carries at least
1% of the sum of all four reference energies. Require more than half of
these passages to improve against each comparator in each panel, with at
least 0.20 dB pooled improvement over starting attention and 0.05 dB over
the matched separate-blend control. This passage-level condition does not
require every instrument to play at the same instant. Report the hundredfold
squared-error target separately from these screening criteria.

## Balancing music and physical controls

This experiment asks whether training on solo and muted instruments dominates
the updates to the three source specialists. Compare against the completed
`assignment` run above. Both models use the same initial weights, 2,240
batches, input order, source-specific rotations, losses and optimizer
settings. Only the new `balance` candidate is trained here. A solo or
mute is an intervention on a training example. The live model still
receives one stereo mix.

Use two groups of parameters, the output correction and the three workers
together. On step 1, reproduce the assignment control's unmodified update.
Check the batch, exposure, rotation, learning rates, losses and gradient
norms against the saved row. Starting with step 2, differentiate two sums
with respect to the same weights using a single forward pass.

* The music sum uses 0.8 times the ordinary loss, 0.45 times the combined
  blend loss and 0.75 times the assignment loss.
* The intervention sum uses 0.2 times the control loss and 0.15 times the
  exposed-source loss. These examples include mixer transitions.

For each parameter group separately, let u and v denote the unit gradients
of the two sums, and let c be their dot product. Set r to
`0.175 + 0.825 * max(0, -c)`. The factor 0.175 is the ratio of the two
sums of coefficients, 0.35 divided by 2. Rescale `u + r * v` to the norm
of the original sum of gradients. Keep the original sum if one term is
zero. Stop on exact opposition. Apply the original per-group clipping,
AdamW and moving average. All optimizer steps, including replays, require
the registered CUDA device.

The proposed vector has nonnegative dot product with both derivatives.
AdamW can rotate it, so the history also records the dot products of
the normalized **actual** displacement (old parameters minus new) with
both unit gradients. Each update adds two records in the order given by
`stem_balance.GROUPS` and `stem_balance.FIELDS`. The initial control
step uses zeros for these 24 diagnostics.

### Identical recordings and recovery

Bind the previous plan in `assignment_source` and retain its `blend_source`.
Include both runs' complete page digests, checkpoints, endpoints, previews
and scores. For compatible 16-bit and 24-bit commercial ALAC containers
the reader seeks to aligned offsets, decodes five stereo streams and
restores the common role order. Unsupported timelines and unaligned
offsets use the original full decoder. Each training page must match
both prior page receipts, apart from the new plan digest, before an
update can use it. An incomplete or changed recording stops the run.

```bash
python -m stemgenrt.stem_balance_training fit \
  --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.stem_balance_training score \
  --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.stem_balance_export \
  --plan "$PLAN" --sha256 "$DIGEST" --endpoint-sha256 "$ENDPOINT_DIGEST" \
  --arm balance --destination "$DESTINATION" --native
```

Use the same checkpoint and restart procedure as the assignment experiment,
including independent replays of steps 2, 141, 1,121 and 2,101. Confirm each
of the 1,362 physical inputs and all shared outputs against the matched run.
The dense-music and artist screens now use `assignment` as their matched
control. Also require positive mean ordinary gain over `separate` in each
panel. Keep the control, transition, per-source and hundredfold error
checks. The five development previews do not select a checkpoint.

Omit `--native` for the full float32 export. The two backward passes and
the audio reader are training tools. Neither adds weights, state or future
audio to the separator. The model uses 128 samples for acquisition and
127 for alignment, or 255 samples at 44.1 kHz (5.782 ms). The host must
also meet the separate 128-sample callback deadline.

## Recovering the same music after different lead-ins

A live mixer can switch songs without a cue or reset signal. This experiment
asks whether the separator can learn to recover from an unfamiliar lead-in.
Use the completed `balance` run as the fixed control. Keep its initial
weights, recordings, source rotations, fader settings and optimizer schedule.

The first of the 2,240 CUDA updates uses the control's seven stereo inputs.
Check the complete loss and gradient log against that control. Starting
with update 2, include an eighth input. Pick one of the two unedited excerpts
and replace the beginning with the other excerpt. Finish the switch 0 to
127 samples before the 65,536 scored samples. Use one abrupt cut and three
equal-power fades lasting 10, 100 or 500 ms. Left and right use the same
coefficients. Each batch uses one switch. The original and altered views
have independent recurrent states, identical scored input and identical
ground truth. Keep the 88,064-sample warm-up and 520 gradient hops.

### Training loss

For each stereo estimate, form three orthogonal contrasts of the four
outputs. With D, B, V and O denoting Drums, Bass, Vocals and Other, use
`(D-B)/sqrt(2)`, `(V-O)/sqrt(2)` and `(D+B-V-O)/2`. These leave out the
common sum, which the separator already reproduces. Treat each contrast
and each 4,096-sample section independently. Compute the stereo mean squared
errors a and b of the original and altered views against the same reference.
Compute g as the mean squared difference between the two views. Let L be
the mean power across the four reference stems in that section plus 1% of
the passage mean, floored at 1e-10.

* Reconstruct the new view using `log1p(4*b/L)`.
* Move the higher-error estimate toward the lower-error estimate. Detach
  the lower-error estimate and multiply `log1p(4*g/L)` by the detached
  confidence `abs(a-b)/(a+b+0.01*L)`. A tie gives zero transfer.
  Either lead-in can win, even within one section.

Average over contrasts and sections. Add 0.375 times each term to the
music loss before gradient balancing. Retain the control's initial gradient
ratio of 0.175 to isolate the change to the music objective. The edit
objective and all its inputs stay fixed. A descent direction in the output
space alone does not guarantee that the next optimizer step improves the
waveform or generalizes to other tracks.

### Run and verify

Bind `balance_source`, its `assignment_source` and its `blend_source`.
Check the recordings on all 16 pages against all three runs. Retain the
optimizer, moving average and random states and replay steps 2, 141, 1,121
and 2,101 independently. The deterministic `history_view` in each saved row
records the selected excerpt, fade length and offset. Eight diagnostics
follow the control fields in the order given by `stem_history.COLUMNS`.
The first update records no alternate view and eight zeros. Reproduce
all eight reference outputs on each of the 1,362 evaluation inputs.

```bash
python -m stemgenrt.stem_history_training fit \
  --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.stem_history_training score \
  --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.stem_history_export \
  --plan "$PLAN" --sha256 "$DIGEST" --endpoint-sha256 "$ENDPOINT_DIGEST" \
  --arm history --destination "$DESTINATION" --native
```

Omit `--native` to export the float32 graph. Use only the final moving
average. Keep the artist, dense music, transition, physical control and
per-source screens. Compare with `balance` and additionally require positive
mean ordinary gain over `assignment` in every panel. Report whether pooled
error falls to 1% of the starting model in each panel.

During playback the separator receives one continuous stereo signal.
No reference audio, alternate history, transition marker, reset detector
or extra model is used. At 44.1 kHz, 128 samples of acquisition plus
127 of alignment give 255 samples or 5.782 ms. The processor still has
only 128 samples of time to finish a callback. Check this separately on
the deployment host.

## Learning from pairs of instruments

A DJ mixer supplies just one stereo signal. During training, the isolated
instruments let us compare that recording with two simpler stereo
mixtures. The first contains Drums and Other. The second contains Bass and
Vocals. A single set of weights estimates all four outputs on each input,
with separate recurrent states. Each extra input is the unscaled sum of
its two isolated references. The ordinary input is the recorded mixture.

Use the completed `balance` trial as the control. Keep its source rotations,
intervention examples, loss terms, gradient balancing, initial weights and
schedule. The first update uses the control's seven rows. Check its full
objective and gradient record. For each of the remaining 2,239 steps,
construct two additional inputs for each of the two ordinary excerpts.
Use identical grouping in the 88,064 warm-up samples and the 65,536 scored
samples. The batch now contains eleven rows. Only the training procedure
has access to the source grouping.

### Direct supervision and transfer

Evaluate each section of 4,096 samples independently. Mean squared power
includes both channels and all four output positions. Let L be the
reference power in the section plus 1% of the mean reference power for
that excerpt, floored at 1e-10. For each simpler mixture, keep its two
targets and silence the other two. Let P be the power of these four
targets, including the zeros, plus 1% of L and floored at 1e-10.

* Supervise every output of both simpler mixtures. For their respective
  mean squared errors e, average `log1p(4e/P)`.
* To guide the ordinary recording, take each predicted stem from the
  simpler mixture that contains it. Subtract the corresponding ordinary
  prediction, subtract the mean of these four differences at every
  stereo sample, then halve the result. Call this proposed change d.
  Its sum across stems is zero, even when the reference stems do not sum
  exactly to the recorded mix.
* Measure the mean squared error before and after adding d to the full
  prediction. Call the two errors a and b. Freeze the resulting midpoint
  and the confidence `max(0, a-b)/(a+0.01L)`. Multiply this confidence by
  `log1p(16g/L)`, where g is the squared error of the ordinary prediction
  against the frozen midpoint. Average over sections and recordings.

Add half the direct term and the full transfer term to the music loss
before balancing derivatives. An accepted change has positive alignment
with the waveform correction toward the target. A shared network update
may still increase the error on a given input.

### Recovery and evaluation

Bind the same `balance_source`, `assignment_source` and `blend_source`
on every page. Check the full training history, moving averages and
replay digests. The four replayed updates are 2, 141, 1,121 and 2,101.
Each new record contains `parts_view` with the update number, row indices
and extra view count. The first has a null view and eight zeros in place
of the measurements from `stem_parts.COLUMNS`. Use only the final moving
average. Require all eight control methods to reproduce their earlier
scores on each of the 1,362 physical inputs. Keep the panel, dense music,
transition and isolated source tests fixed.

```bash
python -m stemgenrt.stem_parts_training fit \
  --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.stem_parts_training score \
  --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.stem_parts_export \
  --plan "$PLAN" --sha256 "$DIGEST" --endpoint-sha256 "$ENDPOINT_DIGEST" \
  --arm parts --destination "$DESTINATION" --native
```

Omit `--native` for a float32 graph. Deployment uses one ordinary
separator, one stereo signal and one recurrent state per worker. Input
acquisition and alignment still take 128 and 127 samples, respectively.
At 44.1 kHz the signal delay is 5.782 ms. Each 128-sample callback still
has a separate processing deadline of 2.9025 ms.

## Changing the backing while one instrument stays fixed

This trial trains on two versions of the same passage. One instrument
stays at its ordinary level. The other three follow opposite gains. Both
versions are stereo. At inference the separator receives the ordinary
mixer output alone.

Use the completed `balance` trial as the comparison. Start from the same
weights and optimizer settings. Reuse all 16 visits, 2,240 pairs and
3,960 distinct excerpts. The first optimizer update must reproduce the
control. On later updates keep the seven existing inputs and add two
versions of each of the two unmodified recordings. This adds 8,956 inputs
for 24,636 in total. Every input has its own recurrent history.

### Making the alternate versions

For a physical mix X, choose one isolated stem S. Cycle through Bass,
Vocals, Other and Drums starting at the second update. Start two positions
later in this cycle for the other recording. If the requested stem has
less than 1% of summed reference energy in the scored interval, take the
most energetic stem. Use one gain g for both channels. Form

- A = S + g (X − S)
- B = S + (1 − g) (X − S)

The residual difference between X and the four labels follows the backing.
Leave S intact in both sets of labels and multiply the other three by the
corresponding gains. Use g = 1 throughout the 88,064-sample warm-up.
Switch the backing at one quarter of the 65,536-sample scored interval
and fade it back over 8,192 samples centered at three quarters. Include
the endpoints of the raised cosine. Reverse the order of the cut and
fade after every four visits through each recording position.

### Supervision on the original and alternate mixes

Treat the 16 sections of 4,096 samples separately. E denotes mean squared
amplitude over the four stems, both channels and one section. The main
scale is the reference energy plus 1% of its mean over the passage. Clamp
the scales from below at 1e-10.

1. Give each alternate estimate its own target. Use log1p of four times
   the squared error divided by the alternate target energy plus 1% of
   the main scale. Average over both versions.
2. A + B − X equals S. Test this identity on the estimates of each stem.
   Only the anchor output should contain S in the difference. Use log1p
   of eight times the error energy divided by three times the sum of the
   isolated target energy and 10% of the main scale. The factor three
   accounts for the three participating estimates. All three receive
   derivatives.
3. Let a and b be the alternate estimates. To propose a target for the
   ordinary recording, use (1 − g) a + g b for the anchor. For the other
   stems use (g a + (1 − g) b) / (g² + (1 − g)²). Move halfway from
   the ordinary predictions to the proposal. Subtract the mean movement
   across the four outputs so their sum is unchanged. Keep only sections
   where this reduces total error. Weight each by the positive reduction
   divided by the original error plus 1% of the main scale. Use log1p of
   16 times the squared distance to the new target divided by the main
   scale. The target and section weights are detached.

Weight the three averages by 0.5, 0.5 and 1.0. Add them to the music
objective before balancing its gradients against the intervention loss.
Keep the control's two CUDA parameter groups, schedule and moving average.
Record the planned changes, substitutions, errors and accepted fractions.

Restore the saved states and repeat updates 2, 141, 1,121 and 2,101 on
the registered GPU. Verify the audio for every page and all control
outputs across the 1,362 scored inputs. Export requires the approved
record and checkpoint hashes. Deployment qualification remains separate.

```bash
python -m stemgenrt.stem_backing_training fit \
  --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.stem_backing_training score \
  --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.stem_backing_export \
  --plan "$PLAN" --sha256 "$DIGEST" --endpoint-sha256 "$ENDPOINT_DIGEST" \
  --arm backing --destination "$DESTINATION" --native
```

Omit `--native` for a float32 graph. Deployment uses one ordinary
separator, one stereo signal and one recurrent state per worker. Input
acquisition and alignment still take 128 and 127 samples, respectively.
At 44.1 kHz the signal delay is 5.782 ms. Each 128-sample callback still
has a separate processing deadline of 2.9025 ms.

## Training on the earlier part of each clip

The `extension` trial continues the balanced separator. It asks how much
a second training pass on previously unscored target intervals can add.
It also changes the amount of history per training example. The comparison
alone cannot separate the effects of more updates, different targets and
shorter training history.

Start from the complete final moving average of `balance`. Check its
fingerprint against both the student and the new moving average. Initialize
fresh AdamW moments and repeat the 2,240-update schedule on the registered
GPU. Keep the assignment objective, gradient balancing, stem rotations,
exposure levels and all seven independent stereo inputs per update.

### Using the context for supervision

Sample ranges include their left endpoint and exclude their right endpoint.

| Pass | Context | Supervised samples |
| --- | --- | --- |
| Balance | [0, 88064) | [88064, 153600) |
| Extension | [0, 22528) | [22528, 88064) |

Use the same 16 pages and verify their audio fingerprints before training.
Check the full 153,600-sample windows against recording bounds and interval
exclusions. Check artist exclusions and held panels. Count exact repeats
once and reject overlap between distinct windows. The 3,960 distinct
prefix targets contain 259,522,560 samples per channel, about 98.1 minutes.
They already contributed to recurrent state during the balance pass.

Rebuild cuts and fades from the two original stereo recordings and their
labels. Simply cropping the previous transition would omit its change.
Align the trajectory to the new boundary. The incoming mix starts at
sample 22,591 for a cut. A fade spans the full supervised interval.
Apply identical gains to the stereo channels and the four labelled stems.
Keep 176 real hops before the boundary. Select the louder instance of the
designated exposure stem using the new targets, and record both energies.
The separator sees a single stereo recording in every forward pass.

### Verification and export

Use the original registration and recovery protocol. The additional
`balance_source` record identifies the completed plan by path and SHA-256.
Bind its full model, endpoint, page receipts, previews and evaluations.
Record the new target addresses, donor, mode and initial fingerprint in the
recovery history. Repeat updates 2, 141, 1,121 and 2,101 from saved states.
Check all 1,362 control inputs and the same five previews. Select the
final moving average independent of the previews. Evaluation still uses
88,064 samples of context. Timing requires a separate host measurement.

```bash
python -m stemgenrt.stem_extension_training fit \
  --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.stem_extension_training score \
  --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.stem_extension_export \
  --plan "$PLAN" --sha256 "$DIGEST" --endpoint-sha256 "$ENDPOINT_DIGEST" \
  --arm extension --destination "$DESTINATION" --native
```

Omit `--native` for a float32 graph. Deployment uses one ordinary
separator, one stereo signal and one recurrent state per worker. Input
acquisition and alignment still take 128 and 127 samples, respectively.
At 44.1 kHz the signal delay is 5.782 ms. Each 128-sample callback still
has a separate processing deadline of 2.9025 ms.

## Separating drums from bass at different timings

The `offsets` trial asks whether the separator still assigns low notes to
the correct instrument when the phase of the bass changes relative to the
drums. Playback always takes the stereo output of one mixer. The isolated
stems and all timing choices are available only while building training
examples.

Use the same full `balance` moving average, fresh AdamW state, 16 pages,
2,240 CUDA updates, learning rates and supervision on samples [22528, 88064)
as in `extension`. Both runs start from the same weights. Keep the seven
original views and their losses. The first update uses just those views.
From update 2 onward, add two remixes of each of the two ordinary inputs.

### Choosing two delays per recording

First find the complete 4,096-sample frame with the largest harmonic mean
of drum and bass power below 250 Hz. Use half-overlapping sine windows
and break ties by taking aligned frames first. For delay selection only,
weight the scored drum signal by one plus eight times the squared sine
window at this position. This emphasizes one shared low-frequency event
while retaining evidence from the rest of the excerpt. Never apply this
weighting to the audio fed to the separator or to the training targets.

Take the weighted drums and include 1,024 extra samples of real history
for the bass. Zero-pad the two signals to 131,072 samples. Compute their
stereo cross-correlation in float64 for frequencies above DC and below
250 Hz at 44.1 kHz. Divide by the product of the two filtered signal norms,
with a lower bound of 1e-10. A positive lag compares the drum sample at
time n to the bass sample at time n minus the lag.

Use delays from 32 through 1,024 samples in steps of 32. Choose the
ordered pair with the largest difference in correlation, at least 128
samples apart. Break ties by choosing the earliest high-correlation offset
and then the latest low-correlation offset. Both correlations can have the
same sign. The zero-delay score is recorded separately.

Move both bass channels together over the whole input, including the
history. Subtract the original bass, add the delayed bass and update only
its reference. Insert silence before the first bass sample. The scored
region has more than enough history for every offset. Preserve any residual
in the supplied mix. Each remix has an independent recurrent state.

### Training objectives

Add three terms to the music gradient before balancing it against the
physical interventions. Use mean squared power, a 1% stabilizing reference
and an absolute floor of 1e-10.

| Term | Weight | What it measures |
| --- | ---: | --- |
| Direct | 0.5 | Per-stem waveform error in all four new remixes |
| Contrast | 1.0 | Energy in the drum error minus the bass error, divided by the square root of two before squaring |
| Alignment | 0.5 | Drum changes at the same times and bass changes at matching source samples |

The contrast term covers frequencies below 250 Hz including DC. Use
4,096-sample sine windows with 50% overlap and both edge half-frames.
Normalize by the joint low-frequency drum and bass power plus the floor.
Give the originals and remixes equal total weight. For the alignment term,
compare the last 64,512 drum samples and match the first 64,512 original
bass samples to their delayed positions. No comparison wraps around.

Store both window starts, all four shifts, six correlations, the losses and the
unscaled error statistics alongside the prefix addresses. Repeat updates
2, 141, 1,121 and 2,101 from checkpoints. Verify the endpoint against all
1,362 controls and use the final moving average regardless of preview
results. The paired comparison with `extension` measures the joint effect
of extra views and extra losses. It cannot isolate their separate effects.

```bash
python -m stemgenrt.stem_offsets_training fit \
  --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.stem_offsets_training score \
  --plan "$PLAN" --sha256 "$DIGEST" --output "$RECORDS"
python -m stemgenrt.stem_offsets_export \
  --plan "$PLAN" --sha256 "$DIGEST" --endpoint-sha256 "$ENDPOINT_DIGEST" \
  --arm offsets --destination "$DESTINATION" --native
```

Omit `--native` for a float32 graph. Deployment uses one ordinary
separator, one stereo signal and one recurrent state per worker. Input
acquisition and alignment still take 128 and 127 samples, respectively.
At 44.1 kHz the signal delay is 5.782 ms. Each 128-sample callback still
has a separate processing deadline of 2.9025 ms.
