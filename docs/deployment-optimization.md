# Independent-model deployment experiments

Alternative execution graphs can preserve the independent models' training
weights and complete 13-state interface. Conversion creates a new candidate and
a transformation report. The released graph is preserved.

The accompanying model definitions, training recipes, objectives, augmentation,
checkpoint recovery and evaluation remain in this source distribution. These
execution experiments use the same learned models and training recipe. Each
candidate needs numerical, quality and physical Mac timing checks before use.

## Produce a candidate

Use the existing ONNX development dependencies and an authenticated original
FP32 independent-model export:

```sh
python scripts/optimize_independent_model.py \
  --source /path/to/independent.onnx \
  --sha256 EXPECTED_SOURCE_SHA256 \
  --variant layout-fp32 \
  --output /path/to/new-candidate.onnx
```

| Variant | Transformation | Numerical status |
| --- | --- | --- |
| `layout-fp32` | Specialize fixed layouts while retaining the original recurrence | Same FP32 operations; runtime qualification remains required |
| `fused-fp32` | Replace twelve explicit recurrences with standard ONNX GRU operations | Same learned recurrence; FP32 rounding can differ |
| `fused-layout-fp32` | Also collapse redundant reshape paths under the fixed tensor dimensions | Same arithmetic as the fused candidate, subject to runtime optimization |
| `fused-layout-global-int8` | Also quantize twelve global input/output projection matrices | Approximate output; requires quality and preservation evaluation |

The default `layout-fp32` variant retains every original recurrent operation.
It proves the six gate-slice shapes in each cell from the validated recurrence
and the public hidden-state dimensions, then specializes only fixed layouts.

For optional GRU fusion, the converter checks the exact exported recurrence before replacing it.
PyTorch's reset/update/candidate gate order becomes ONNX's
update/reset/candidate order. Both bias vectors are retained separately, with
`linear_before_reset=1`. Public names, shapes and types are preserved. Layout
simplification uses statically inferred shapes. A transpose becomes a reshape
only when the order of all non-singleton axes is unchanged.

The integer variant uses dynamic unsigned activations and symmetric signed
weights in [-64, 64], with one weight scale per matrix. It selects the two global
input and two global output projections in each specialist. Recurrent weights,
band encoders and heads, waveform processing, FFTs and synthesis stay FP32.
The range bounds avoid signed-pair saturation and 32-bit dot-product overflow
for these matrices. They do not establish quality or cross-platform trajectory
agreement.

Conversion marks every result `quality_measured=false` and
`native_host_qualified=false`. It does not change download URLs, packaged models,
training endpoints, default inference or plugin assets.

## Validate and measure

Use independent native PyTorch references for every output/state, covering
silence, transients, nonzero state, reset and EOF. Keep state continuous through
long music excerpts. Check the literal residual arithmetic and alignment.
For integer candidates, distinguish agreement with an integer reference from
the intended difference against FP32.

Evaluate ordinary development mixtures, target-absent rejection and isolated
target preservation. Good mean SDR can coexist with worse isolated-target
reconstruction. Keep test-set results out of candidate selection.

Operator profiling and uninstrumented timing use separate sessions. Python
timings include interpreter and allocation overhead. The
[native independent probe](../examples/native_independent/README.md) provides a
pinned runtime, preallocated buffers, one-thread paced measurements and native
waveform/state preflight. Compare variants with balanced run order, retain raw
samples, and count every missed 128-sample deadline. Separate compute time from
arrival-to-completion latency. Several shorter segments with intervening resets
do not constitute one continuous endurance run.

Run the same authenticated packet on physical M4 and M4 Pro machines. Linux
timing is diagnostic only. The complete plugin callback/worker path and installed
AU/VST3 behavior need their own qualification after quality and worker checks.

References: [ONNX GRU](https://onnx.ai/onnx/operators/onnx__GRU.html),
[ONNX Runtime profiling](https://onnxruntime.ai/docs/performance/tune-performance/profiling-tools.html),
[ONNX Runtime quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).


## Parallel synthesis for joint mask models

Six experimental joint exports support this layout. The first exchanges
stereo mask estimates at each frequency. The second includes the current
recurrent band description in those messages. The third compares phase
and power across the existing short and long windows. The fourth uses frame
activity checks with stereo masks trained on polarity changes. The fifth
synthesizes each output channel from both input channels using a complex
matrix at each frequency. The sixth trains the fourth architecture on
relative errors over combinations of stem faders. No gains are required
during inference. All six use the same 13-state interface.
Use a trusted FP32 export of the `joint` arm and the
digest from its export record. Choose a new output directory.

```sh
python -m stemgenrt.partition_mask_workers "$NEW_GRAPH" "$NEW_DIRECTORY" --sha256 "$GRAPH_DIGEST"
```

The partitioner traces the dependencies of the original operators. It
checks the three recurrent state groups and the final order of residual
summation. It retains the original nodes and parameters and adds no
trainable weights. The accompanying training methods and recovery logic
remain those of the [parent architecture](training.md).

| Stage | Sessions | Responsibility |
| --- | --- | --- |
| 1 | 0, 1, 2 | Process Drums, Bass and Vocals in parallel. Each worker prepares private estimates and outgoing messages. |
| 2 | 3, 4, 5 | After all messages for the hop are available, each worker corrects and synthesizes its own stem. |
| 3 | 6 | After synthesis, the Bass worker constructs Other and assembles all four outputs. |

Use the manifest's exact input and output names. Give each session one
runtime thread and keep the same three workers alive throughout playback.
A hop begins with an immutable snapshot of the input and old states.
Read intermediate values only after their producing stage finishes.
Commit all next states and the four waveforms together after stage 3.
Never mix results from different hop indices, decks or playback epochs.
Use separate storage for each deck. Invalidate in-flight work on a seek,
clear all state, and discard the first output hop after restarting.
Flush one zero hop at the end and crop to the original length.

The partitioner compares all waveform and state bytes after 16 deterministic
synthetic calls on the CPU, including a restore and a reset. It writes no
graphs when that check fails. Session parallelism still requires independent
timing and concurrency tests. Keep waits off the audio callback. Count
missed simultaneous deck deadlines, include wake-up delays, and validate
the actual mixer, driver and target hardware under sustained load before
considering a release.

## Paired Drums and Bass correction

Export the joint filter and one trained contrast head together with
`python -m stemgenrt.rhythm_contrast_export`. Supply the registered
transfer plan, both checksums, the arm and a new graph destination.
The export validates the earlier filter checkpoint and the selected
transfer moving average. Keep the released graph unchanged.

Use 16 FP32 state tensors per deck. The first 13 are the original
specialist states. The next two hold prior sources and filter coefficients.
The final 2 × 128 tensor holds the windowed contrast tail. Each call
consumes one stereo block of 128 samples at 44.1 kHz. Drop the first
output block, flush one zero block and crop to the requested length.
Reset the whole state on seek. Do not carry another deck's history
across a track change.

The contrast readout reuses both existing transforms. Its inverse basis
contains 128 rows and 256 columns. With both channels the inverse
calculation costs 65,536 dense multiply-accumulates per hop. The full
transfer adds 316,544 including this calculation. Counting the frozen
adaptive filter gives 597,888 extra dense multiply-accumulates and
1,496 additional state floats over the original specialists. This count
excludes activation, indexing, normalization and scheduling costs.

There is no additional lookahead. Processing two independent streams
still requires a two-deck deadline measurement on the intended host.
Keep this experimental graph outside the release manifest.

## Overlap remix

The experimental overlap model keeps the original 13 state tensors,
then a prior hop of eight stereo inputs and the previous coefficient
bank. The extra tensors have shapes `[1,8,2,128]` and `[1,1,2,3,72]`,
a total of 2,480 FP32 values per deck. Three difference signals reuse
the existing spectral synthesis and the fourth extra input is the
Drums waveform branch. Keep the previous block of original signals,
including the differences. Never feed corrected audio back as history.

The model adds 172,448 parameters and 360,832 dense multiply-accumulates
per 128 samples. This count excludes pointwise operations, physical
feature calculations and scheduling. The graph still uses 128 samples
of alignment with one flush block, a 256-sample algorithmic latency at
44.1 kHz. Save all 15 states and isolate them by deck. Reset on a seek
or restore a matching cue. Keep the graph outside the release manifest
pending playback, host and listening checks.

## Activity remix

Keep the original thirteen states, the last four stereo estimates
`[1,4,2,128]`, the last filter bank `[1,1,2,3,36]` and the previous
31 feature rows `[1,31,24]`. The 1,984 additional FP32 values occupy
7,936 bytes per deck. Save and restore all sixteen tensors together.
History uses the original estimates and never reads revised output.
After a seek use a matching saved state or reset the complete stream.

The added readout and filter bank have 182,600 parameters and use
315,904 dense multiply-accumulates per hop. This estimate excludes
feature arithmetic, memory traffic and scheduling. The oldest feature
is 31 hops behind the current one. The added lookahead is zero. The
stream still has 128 samples of graph alignment, one flush hop and
256 samples of algorithmic delay at 44.1 kHz.

The separate linked-fader experiment needs access to both original
and filtered audio on the same sample grid. A conventional four-stem
export exposes only the final estimates. Retain the intermediate
originals explicitly to test these controls. The validation helper
synchronizes the device and is unsuitable for use in an audio callback.
The release manifest and its 13-state API stay unchanged.

## Streaming rotations

The rotation remix uses the same fifteen state tensors as the adaptive
remix. In addition to the thirteen released states, retain the previous
unmodified source block `[1,4,2,128]` and previous filter weights
`[1,1,2,3,36]` for each deck. These add 1,240 FP32 values or 4,960 bytes.
All three rotations operate inside the emitted block and leave no state.
On a discontinuity, reset the whole stream or load an appropriate full
state for that model. The release API stays unchanged.

The 148,040 additional parameters control the existing filter bank.
Count 281,344 dense multiply-accumulates plus 57 inner products of
256 values per hop, for a total of 295,936. This estimate excludes
pointwise arithmetic, memory traffic, synchronization and scheduling.
The model keeps the 128-sample graph alignment, one flush hop and
256-sample algorithmic delay at 44.1 kHz. Use the matching delayed dry
signal for the residual calculation. Never feed the corrected estimates
back into a specialist.

Check FP32 outputs and state on the intended runtime. A change in
reduction order can affect an energy check near its threshold. Norm
preservation applies to complete stereo hops in ideal arithmetic.
It does not imply stable energy for gain changes inside a hop or
establish listening quality. Test playback deadlines separately.

## Streaming transfers at two time scales

The multiscale remix retains the fifteen state tensors of the adaptive
filter model. The two additional states beyond the release contain the
previous original output [1,4,2,128] and filter coefficients
[1,1,2,3,36]. Together they occupy 1,240 FP32 values per deck. Keep
the states separate for each deck. Clear the full state when jumping
or restore it from history that matches the exact model and input.

The extra transform reads the current and previous emitted signals.
It needs no additional lookahead or future samples. The graph alignment
remains 128 samples, with one flush hop and 256 samples of total
algorithmic delay at 44.1 kHz. Recompute Other using the corresponding
delayed dry signal. A boundary taper sets the additional transfer to
zero at the two endpoints of the current hop. The nine-tap branch can
still alter those samples.

The two-scale branch adds 6,588 learned parameters. Its dense cost per
hop includes 180,224 long and 129,024 short transform multiply-accumulates,
4,608 context projections and 352 × 412 operations for the stereo
products, feature projections, readouts and transfers. Including the
adaptive filter gives 154,628 additional parameters and 740,224
multiply-accumulates per hop above the release. This estimate omits
pointwise math, memory traffic and scheduling. Measure streaming output,
state restoration and callback deadlines on the target system.

## Stream the pairwise remix

Use the experimental `pairwise_remix_export` graph with its own weights.
The model reuses the three released specialists. The 13 original states,
previous unmodified hop and previous filter coefficients are specific
to the playing deck. Reset them together. The 1,240 extra FP32 values
and the trained filters have the same shapes as in the adaptive remix,
but the coefficients now describe directed transfers. Keep the models
and their states separate.

Each 128-sample call at 44.1 kHz may use the complete aligned output
hop in its distance checks. The transfer stage adds no lookahead.
Keep the original 256-sample signal latency and one-hop flush. Apply
the user’s faders after separation. A prepared cue needs the correct
state for its exact playback history.

The model adds 148,040 learned parameters. The joint and local models
add 312,064 dense multiply-accumulates per hop including the dot
products in the distance checks. The orthogonal control adds 313,856.
These counts omit elementwise operations, division, square roots, data
movement and scheduling. Test the complete graph and all states at
resets, cue changes and normal playback on the target host before use.
The release defaults stay unchanged.

## Stream the periodic remix

Use the experimental `periodic_remix_export` graph for one stereo
128-sample hop at 44.1 kHz. Keep all 16 state tensors separate for
each deck. Preserve the original 256-sample signal delay and one
flush hop. Reset the three extra states together with the released
states when starting cold or seeking. A prepared cue can use only
the exact saved history for that playback stream.

The extra states hold the previous original hop, the previous
filter coefficients and 152 averages per channel of each original
estimate. They occupy 2,456 FP32 values. The forecast from past
samples and the current hop's agreement check add no lookahead.

The model adds 153,812 learned parameters. The joint and local
models add 324,724 dense multiply-accumulates per hop, including
the search and agreement dot products. The smoothed control adds
334,964. The counts exclude data movement, elementwise operations,
nonlinearities and scheduling. Verify audio, all states and deadlines
on the target host. The default release stays unchanged.

## Prepare successive hops from one file deck

Use `file_remix_export` to export the original specialists or a fitted
adaptive or periodic remix. This graph groups consecutive hops belonging
to one deck. The recurrent layers still run in time order. Two decks need
two independent sets of state and two audio queues. Keep the faders after
the queues so their settings can change during playback.

```sh
python -m stemgenrt.file_remix_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --hops 8 --destination "$GRAPH"
```

Use the corresponding adaptive or periodic training plan and final
endpoint. Select `--arm release` to emit only the unchanged independent
model from that checkpoint set. Supported group sizes are 1, 2, 4, 8, 16
and 32 hops. Each group contains 128 times that many stereo samples.
The graph has a separate experimental interface. Do not install it as a
one-hop plugin replacement.

1. Provide `audio_chunk` as FP32 with shape [1, 2, samples] and initialize
   all states from the shapes in the graph metadata. Use zeros for a cold
   start. Clear all state and pending audio on a seek unless a prepared cue
   matches the exact playback history.
2. Read `separated_chunk` with shape [1, 4, 2, samples]. Both remix graphs
   also return `original_chunk` for the same samples. All following outputs
   are the next states. Only the states are inputs to the next call.
3. For a file of N samples, pad to the next whole group that can hold at
   least N + 128 samples. Concatenate outputs in order, discard the first
   128 samples once and keep the next N. Do this for both stem buffers.
   Align the physical dry signal with the cropped outputs.
4. Apply current gains as the audio is consumed. Allow time to compute the
   whole group. Eight hops at 44.1 kHz span 23.22 ms. Grouping does not
   change the separator's one-hop output alignment or permit a future
   block to affect a preceding hop. A live input would have to wait for
   the group to fill.

The graph uses the ONNX GRU operator for several recurrent steps. Its
rounding can differ from the one-hop implementation. Check all outputs,
state, transitions, resets and device deadlines on the playback host.

## Export the spill reports and adaptive filters

The experimental spill remix predicts two signed messages per specialist.
It uses each report to form the filter coefficients for that hop. The
messages do not persist. Only the current estimates, physical measurements
and hidden codes enter the prediction. The training references never run
in the exported graph.

The 165,464 parameters of the readout add 298,624 dense multiply-adds per
hop, excluding pointwise operations and scheduling. Use the original 13
specialist states and the two adaptive remix histories. Preserve all 15
states separately for each deck, including 1,240 floats of filter history.
The 128-sample hop, one-hop output alignment and 256-sample algorithmic
delay stay fixed. Reset on a discontinuity or restore an exact cue.

The file export command also accepts a registered spill remix endpoint
and any of its three arms. File preparation and the live one-hop interface
have different scheduling requirements. Both need listening and timing
checks on the target host. Keep the released model unchanged.

## Export four proposals for stereo filters

The allocation remix predicts an adjustment and two error shares for
each stem including Other. Project the proposed coefficients in each
mode and retain the three foreground rows. Carry the 13 original
states and the two adaptive filter histories for each deck. They
include 1,240 floats of filter history. Reset on a seek or restore the
appropriate state from the same file, model and preprocessing.

The joint readout adds 158,200 parameters and 291,328 dense multiply-adds
per hop. This excludes pointwise arithmetic, normalization, scheduling
and I/O. The one-hop graph retains 128 samples of output alignment and
256 samples of algorithmic latency. The separate file exporter can
group up to 32 successive hops. It requires advance access to file audio.
Neither interface has been qualified on a DJ host.

### Moving the playhead on a prepared file

A file deck can keep the separator running in the recording's original
sample order. The player then reads the separated channels at the
requested positions. For a comparison, move the stereo input first and
run the same separator in playback order. Both routes use the same
pre-roll, model weights, output times, fader targets and physical dry
signal. This tests signal quality. It assumes that the required part of
the file is already available.

```python
from stemgenrt import deck_transport as transport

# audio can contain several channels or sources, with time last.
first = transport.read_file(audio, "faster", cue=88064, offset=0, length=128)
second = transport.read_file(audio, "faster", cue=88064, offset=128, length=128)
```

The offset is in output samples. These moves use 44.1 kHz audio.

- Slower and faster use 23/25 and 27/25 of the recorded speed. Both
  change pitch. A 129-tap Hann-windowed sinc reads the 25 fractional
  phases. The faster path sets the cutoff to 97% of the new Nyquist
  frequency in input coordinates. Each phase has unity DC gain.
- Beat and half-beat repeat the previous 22,050 and 11,025 samples.
  These are fixed durations, equivalent to one and half a beat at
  120 BPM. At each wrap a complementary half-cosine fade mixes the
  next 128 original samples with the loop start.
- Reverse plays back from the last sample before the cue at unit speed.

The CUDA evaluation function `measure` takes a registered plan, a
stereo input, four aligned references and a callback that renders the
release and the joint adaptive filters from a clean state on each call.
All six calls start from the same 88,064 samples of history. The last
256 gesture samples and any following zero padding are excluded. Every
move uses the same 57,344 scored samples. Also inspect the first 4,096
samples and 4,096 samples starting at 48,384, away from loop seams.
Each output preserves Other as the residual of the three named tracks
against the moved dry signal. Report both the summed error products of
the named channels and direct squared errors for individual faders and
linked Drums and Bass.

The reference interpolator allocates buffers. Keep it off an audio
callback. Live microphones, pitch-preserving tempo changes and cue
availability require separate tests. This procedure does not update
the weights or qualify a playback host.

### Change tempo with a common grain sequence

For a tempo move, `stemgenrt.deck_tempo` changes the spacing between
short sections of unresampled audio. It aims to preserve the pitch
within the sections. A splice can still affect pitch, timing and attack
clarity. Listen on the intended material before choosing this mode.

```python
from stemgenrt import deck_tempo

# dry has shape [2, frames]. sources has shape [4, 2, frames].
# Both are aligned float32 file buffers without gradients.
plan = deck_tempo.place(dry, "tempo_up", cue=88064, length=57344)
changed_mix = deck_tempo.read(dry, plan)
changed_stems = deck_tempo.read(sources, plan)
opening = deck_tempo.read(sources, plan, offset=0, length=128)
```

Use `tempo_up` for 108% playback speed and `tempo_down` for 92%.
The first 1,024 output samples come directly from the cue. For grain
number i, multiply 1,024 i by the speed and round to the nearest
integer. Add the cue to get a nominal file position. Search the 769
integer offsets from −384 to +384 around that position. Score each
stereo slice against the last 1,024 samples of the preceding grain.

Use the inner product of the two stereo waveforms divided by the
product of their norms with a 1e−30 lower bound. Subtract 0.01 times
the squared offset divided by 384². The best position starts the next
2,048-sample grain. Ties use the earliest candidate. Crossfade across
1,024 samples with complementary half-cosine weights. Provide enough
real file audio for the last complete grain and search range.

Use the exact same placement for both ears, all estimates and every
reference. Selecting positions independently for each stem can put
different parts of the track under the same fader move. Recompute
Other from the changed dry signal and the three named outputs when
the physical sum is required. Keep the selector and tensor reads off
the callback. They allocate and search in file space.

Use `deck_tempo.measure` with the same CUDA plan, stereo file, references
and frozen render callback as `deck_transport.measure`. It retains all
five moves and adds both tempo changes without repeating the initial
native render. The table measures separation against the shared
timeline. It cannot establish the fidelity of the time change itself.

## Schedule a prepared deck from the mixer position

The [C++17 file queue](../examples/native_independent/file_deck.h)
keeps one bounded history per deck. Only the worker runs the model.
The audio thread reads copies of the required source blocks, applies
resampling and mixes with the latest faders. A faster playhead asks for
new audio more often. A loop within the history makes no new requests
beyond its furthest read.

Construct the queue off the audio thread. In this example the producer
runs groups of eight hops. A block contains one 128-frame hop of four
stereo outputs, organized by stem, then ear, then sample. A frame means
one stereo input pair. All indices are relative to the prepared cue.

```cpp
#include "file_deck.h"
using namespace stemgenrt::file_deck;
using Stems = std::array<float, 4 * 2 * hop>;
using Player = Deck<Stems, 8>;

// Set up with the true number of file frames from the cue.
Player player(44100 * 180, 512, 16);
```

Before starting playback, call `next()` on the worker until it returns
no job. This prepares at least 16 hops, or the entire remaining file if
shorter. Continue checking on the worker with a bounded wake-up delay.

1. A job starts at input frame `job.input * hop`. Fill eight hops with
   zeros and read `job.input_samples` valid frames into the beginning.
   This count can be zero on a final flush. Use the same recurrent
   history across groups.
2. Call the grouped graph and copy its `separated_chunk` output into
   `std::array<Stems, 8> blocks`. Copy channel `c` of hop `j` from offset
   `(c * 8 + j) * hop` into offset `c * hop` of `blocks[j]`. Include all
   eight outputs, even the first delayed one. The queue drops that hop
   exactly once. Keep a separate dry buffer for physical passthrough.
3. Call `player.publish(job, blocks)` exactly once. A false result
   indicates a stale or altered job. Stop that stream and reinitialize
   both its queue and separator before continuing. The returned model
   states must never advance twice for one job.

On the audio thread, request all the indices for a single callback
together. Include the interpolation filter support and both sides of
any loop seam. A fixed-size index array can repeat indices. Allocate
the result space with the deck and reuse it. For ordinary forward
playback, one output hop needs only one index. With the shared tempo
map above and callback boundaries aligned to the cue, each of the
two overlapping slices spans at most two native hops. Request the
first and last hop of each slice together. Verify sufficient lead for
both, including the jump at the next grain. The marker test covers
extreme placement offsets with ideal worker availability.

```cpp
Status read_hop(Player& p, Index i, std::array<Stems, 1>& audio) noexcept {
  return p.read({i}, audio);
}
```

Use only `player.valid_samples(i)` samples per channel at the end.
The status `ready` means the copies are complete. On any other status
the queue clears the entire result. Choose a safe fallback for the
current callback without waiting. A `pending` read advances the
worker target and can be retried. An `expired` read is older than the
retained history. A `seek` is too far ahead or spans more history
than the queue holds. An `invalid` index is outside the file. These
last three statuses leave demand unchanged.

History includes the newest requested hop. With this configuration the
queue holds 535 blocks, including at most seven extra from a grouped call.
It retains about 1.49 s of native audio. The 46.4 ms target lead does
not delay fader reads. Cold starts still take time to prepare and a live
input cannot provide future samples. Set lead and history for the largest
speed, wake-up delay, reverse span, loop and filter support you need.
Ensure the worker can sustain the required rate on the target system.

Use one producer, one consumer and one separator history per deck.
Keep a queue bound to its file and cue. For a seek, prepare a new deck
with the correct history, switch at a callback boundary and retire the
old instance only when neither thread can still access it. The queue
does not manage thread lifetime, disk reads or model errors.
Run `tests/test_file_deck_clock.py` with a C++17 compiler to check
markers, endpoint padding, cache wrap and concurrent reads.

## Export the streaming preview filters

Use `stemgenrt.preview_remix_export` with the trained endpoint and a
fresh output directory. Feed one stereo hop of 128 samples per call.
The first emitted hop is a delayed prefix. Supply a final zero hop and
trim partial files to their original length. The algorithmic latency
remains 256 samples. Positive tap offsets use only data available in
the current call, including the pending spectral contributions.
No worker needs to read a future input block.

Keep the 13 original state tensors and two more tensors per deck.
The previous four completed stereo estimates occupy `[1,4,2,128]`.
The previous mid and side filter bank occupies `[1,1,2,3,72]`.
This adds 1,456 FP32 values. Save the entire state at a cue and restore
it only for a matching graph, file and position. Never put a corrected
output back into the separator.

Each arm adds 172,448 parameters and an estimated 360,832 dense
multiply-accumulates per hop. The count omits the measurement and
normalization of waveform statistics, pointwise operations and host
scheduling. Evaluate playback, listening and timing on the intended
device before considering any change to the release.

## Export the amplitude modulation filters

Export an experimental FP32 graph with `stemgenrt.modulation_remix_export`.
Feed 128 stereo samples per call at 44.1 kHz. Drop the first delayed hop,
flush a final zero hop and trim any final padding. All smoothing and time
reversal use only the current emitted hop. The algorithmic latency remains
256 samples.

Keep each deck's 13 original separator state tensors and two additional
tensors. The last four estimates and their four modulated signals occupy
`[1,8,2,128]`. The previous filter coefficients occupy `[1,1,2,3,72]`.
There are 2,480 additional FP32 values. The 72 inputs per stereo mode
include the eight signals at delays of 0, 1, 2, 4, 8, 16, 32, 64 and 128
samples. Use the first three outputs and compute Other by subtraction.
Preserve all states for an exact cue restore with a matching graph and
stream. Reset them on a new deck load.

Each version adds 172,448 parameters and an estimated 360,832 dense
multiply-accumulates per hop. Power measurements, moving averages,
normalization, pointwise operations and host scheduling are excluded
from that estimate. Multiplication can introduce new frequencies.
Check for audible sidebands and verify callback timing on the intended
device before any deployment change.

## Export the dilated temporal filters

Use `stemgenrt.dilated_remix_export` for experimental one-hop FP32
playback. Supply 128 stereo samples per call at 44.1 kHz. Omit the
first emitted hop, feed a final zero hop and trim any partial block.
The 256-sample algorithmic latency includes no extra delay for the
temporal layers. Their longer context comes from previous inputs.

Each deck has the 13 original states and four more tensors. Save the
original estimates in `[1,4,2,128]`, the short filters in
`[1,1,2,3,36]`, the packed layer inputs in `[1,2,254,24]` and the
last interpolation values in `[1,1,3,2]`. The seven layers reserve
2, 4, 8, 16, 32, 64 and 128 history slots each, in that order.
The compact control reads only the last two slots per layer.
An exact restore uses every state with the matching graph, track
and location. Reset all states on an unrelated load.

Each version adds 167,216 parameters, 13,438 FP32 state values and
an estimated 484,480 dense multiply-accumulates per hop. The estimate
excludes grouping, nonlinearities, interpolation, memory movement
and scheduling. Check for aliasing and audible noise from changes
in the interpolation limits. Measure actual deadline behavior on
the deployment device before considering a release change.

## Export the selective overlap filters

Use `stemgenrt.selective_remix_export` with the final checksummed
endpoint and the matching arm. The FP32 graph consumes 128 stereo
samples per call at 44.1 kHz. Discard the first delayed output block,
flush a final zero block and trim to the file length. The 256-sample
algorithmic latency stays unchanged.

Keep the original 13 states plus the two overlap tensors with shapes
`[1,8,2,128]` and `[1,1,2,3,72]`. Store all 15 states separately for
each deck. Reset on an unrelated seek or restore a matching cue.
Only the original eight waveforms can enter the next filter bank.

The three versions each add 172,448 parameters and 2,480 state values.
Count two weighted and two unweighted stereo products per protected
foreground output. This gives 363,904 dense multiply-accumulates per
hop for the guarded models and 360,832 for the taper control. This
estimate excludes physical feature construction, other pointwise
operations, memory copies and scheduling. Measure callback deadlines
and listen to the returned signals on the target host before any
release decision.

## Export the short waveform transform

Use `stemgenrt.atom_remix_export` with a matching final endpoint and
arm. The FP32 graph consumes 128 stereo samples at 44.1 kHz per call.
Keep 15 state tensors per deck. The first 13 belong to the original
specialists. Store the previous carriers as `[1,8,2,128]` and the
previous filter coefficients as `[1,1,2,3,72]`. Neither path feeds
a corrected sample back into a specialist.

Discard the initial delayed output block. Flush one block of silence
at the end and trim to the original sample count. The transform uses
only already available estimates within one output hop. Its final
16 samples of padding are zeros. The original 256-sample algorithmic
latency is unchanged.

Each arm adds 248,288 parameters and 2,480 state floats. Per stereo
hop the overlap filter accounts for 360,832 multiply-accumulates,
the two transforms for 202,752, the modulation networks for 156,672
and the eight-input projection for 13,824. The total of 734,080
excludes feature construction, normalization, pointwise operations,
copies and host scheduling. Check actual callback times and listening
quality on the deployment host before considering a release.

## Export conditional stereo filters

Use `stemgenrt.occupancy_remix_export` with the matching training plan
and endpoint. Each FP32 call accepts 128 stereo samples at 44.1 kHz.
Keep the 13 original states, the preceding eight stereo carriers of
shape `[1,8,2,128]` and the last filter coefficients of shape
`[1,1,2,3,72]` separate for every deck. Start with zero state. Discard
the first returned block, flush one block with zeros and trim the tail
to the exact input length. Algorithmic delay remains 256 samples.

The three current condition predictions have no history of their own.
They require only the specialist features and original signals
available at the present call. No classifier labels or audio changes
feed back into the specialists.

Each arm adds 173,321 parameters and 2,480 state floats. The overlap
bank costs 360,832 multiply-accumulates per hop. Add 864 for the
prediction heads and 4,608 for 18 stereo products to get 366,304.
This count excludes feature construction, pointwise operations,
normalization, data movement and scheduling. Test actual callback time
and audio quality on the target device before considering deployment.

## Export stereo filters with temporal error limits

Run `stemgenrt.credit_remix_export` with the matching plan and training
endpoint. Advance a separate state for each deck. The interface accepts
one stereo hop of 128 samples at 44.1 kHz. There are 16 state tensors.

- Keep all 13 original states.
- Carry the last eight stereo signals in `[1,8,2,128]` and the last
  filter coefficients in `[1,1,2,3,72]`.
- Carry the previous savings in `[1,16,3,2]`, oldest hop first.
  The last axis is ordered as silence then dry input. The instantaneous
  control writes this state but ignores past reductions when deciding
  how far to move.

Initialize every state to zero. Never transfer savings from one deck
to another. Discard the first returned block and flush once with zeros
at the end. Trim to the input length. The algorithmic delay remains
256 samples. The extra state stores 2,576 floats. The 16-hop history
covers about 46 ms of past audio.

The overlap bank adds 172,448 parameters and 360,832 dense
multiply-accumulates per hop. The temporal limits use 31 weighted
inner products for the two-ball projection, one dry energy and 24
endpoint energies. Counting each stereo product over 256 values adds
14,336 operations for a total of 375,168 multiply-accumulates. These
counts exclude pointwise operations, tapering, buffering, selection,
storage and scheduling. Measure real callback times on the target
hardware. Keep the original solo, mute and listening checks.

## Apply complex corrections to completed file stems

Run `stemgenrt.window_remix_export` on the separate file model using the
matching training plan and endpoint. The graph runs after the frozen
release separator on a locally readable deck. Use a separate history per
deck. The audio callback may apply faders to the prepared stems.

1. Advance the original three models with their 13 states. Drop the
   first 128 samples and flush with one final zero hop. Pair every
   group of completed estimates with the exact dry samples at the same
   position. The graph expects dry audio shaped `[1,2,N]` and estimates
   shaped `[1,4,2,N]` in Drums, Bass, Vocals, Other order.
2. Set `N` to 512 times the exported number of windows, one of 1, 2,
   4 or 8. Initialize all five histories to zero on first use. Advance
   them in graph order, including across partial groups padded at the
   end of a file.
3. Discard 3,072 initial samples from the correction output. Supply
   at least that many zeros across **both** inputs to finish the file,
   rounding up to a complete group. Return exactly the track length.
   On seek, restore histories for that position or reset and pre-roll
   both stages together. Keep the release and correction states aligned.

The extra histories hold six groups of dry and separated audio, three
complex spectra, nine feature frames, three attenuation vectors and
the pending overlap contributions. They total 135,177 FP32 values.
The grouped transform uses 128 frequency bands. Their widths are
1, 3, 8 and 20 bins in runs of 32. Nyquist receives no correction.
The 19,384 learned parameters use an estimated 638,976 dense and complex
projection multiply-accumulates per original 128-sample hop. This count
excludes transforms, nonlinear functions, feature construction, overlap,
memory transfers and host scheduling.

The first 3,072 output samples fall across group boundaries. With a
single fixed group size, these are the dry input requirements at
44.1 kHz, including the release hop. The full group column counts
the first N usable samples buffered across calls.

| N | Input until first usable sample | First usable output count | Input until full group |
| ---: | ---: | ---: | ---: |
| 512 | 3,712 | 512 | 3,712 |
| 1,024 | 4,224 | 1,024 | 4,224 |
| 2,048 | 4,224 | 1,024 | 6,272 |
| 4,096 | 4,224 | 1,024 | 8,320 |

The shortest group needs about 84.2 ms of input and the largest
needs about 188.7 ms for a full group. A host also needs time for
computation, scheduling and any output queue. The original live
separator remains unchanged.

## Prepare the low-frequency correction on a file deck

The graph from `stemgenrt.sideband_remix_export` consumes the released
estimates and aligned dry track directly. Use the same four group sizes,
3,072-sample correction alignment and end padding as the prepared-file
graph above. Select one correction graph per deck. The low-frequency
version already includes the common 128-band transfer.

Preserve all six FP32 histories for each deck. The additional
`low_history` holds 19 frames for ten complex bins, four estimates and
two channels. Its shape is `[1,19,10,4,2,2]`, with real and imaginary
components last. The six correction histories total 138,217 floats.
Keep them synchronized with the 13 release histories. After seeking,
load all histories for that position together or reset and pre-roll.
Do not transfer a history between tracks.

The model adds 22,512 parameters and an estimated 785,056 dense and
projection multiply-accumulates per 128-sample release hop. This
includes the temporal basis and phase rotation. Measure actual cost
with the transforms, nonlinear features, buffering and host included.
The shortest group still requires 3,712 readable samples including
release alignment. Use the existing live separator for incoming audio.

## Use the frequency attention graph for a prepared file

Export with `stemgenrt.attention_remix_export`. Pass the aligned dry
track and original four stereo estimates from the released separator
to a single correction graph. Use the centered file model's five
states, 3,072-sample alignment and zero padding. Each deck keeps its
own 135,177 state values. Save all states together at a cue and restore
them at the same track position. Clear both stages and pre-roll the
new track when the old states no longer apply.

One call takes 512, 1,024, 2,048 or 4,096 samples. The smallest group
still requires 3,712 readable samples including release alignment.
Finish the separation before applying the DJ's faders. Use the existing
live path for unbuffered audio.

The two heads add 1,536 projection weights and an estimated 147,456
multiply-accumulates per original 128-sample hop. Total estimated cost
for the correction is 786,432 per hop, or 5.93 percent of the released
models' dense count. This estimate includes all attention scores and
weighted value sums even for the nearby control. It excludes softmax,
normalization, transforms, feature construction, overlap and memory
traffic. Verify actual timing with both decks, cues, controller input
and audio hardware before using the graph in a set.

## Bound foreground changes on a prepared file deck

Export with `stemgenrt.guarded_remix_export`. Pass the aligned dry
track and original four stereo estimates from the released separator
to a single correction graph. Use the centered file model's five
states, 3,072-sample alignment and zero padding. Each deck keeps its
own 135,177 state values. Save all states together at a cue and restore
them at the same track position. Clear both stages and pre-roll the
new track when the old states no longer apply.

One call takes 512, 1,024, 2,048 or 4,096 samples. The smallest group
still requires 3,712 readable samples including release alignment.
Finish the separation before applying the DJ's faders. Use the existing
live path for unbuffered audio.

The projection operates inside the graph on the final stereo samples.
Keep the dry waveform and released estimates on the same sample clock
with identical gain. Every 512-sample block uses its own pair of distance
limits in the joint model. A change to one deck cannot finance a larger
correction on the next deck.

The dense layers and complex transfers cost an estimated 638,976
multiply-accumulates per original 128-sample hop, or 4.82 percent of
the release count. This measure excludes the distance calculations,
projection, transforms, feature construction, overlap and memory traffic.
The release estimate can itself be wrong. Check solos, mutes and fader
positions by ear, then verify timing with two decks, cue jumps and the
intended audio device before a set.

## Play the model trained with moving faders

Export with `stemgenrt.moving_remix_export`. The graph takes aligned
dry stereo audio, the released stereo stems and five state arrays. All
three objectives export the same centered architecture. The search over
gains runs during training. Playback needs no labels, fader trajectories
or future control messages.

Each deck maintains its own 135,177 state values. Preserve all five
states together at cue points. Clear and pre-roll both stages when
seeking without an exact snapshot. Use 512, 1,024, 2,048 or 4,096
samples per call. The correction delays output by 3,072 samples and
needs at least 3,712 readable samples including release alignment at
the smallest group size. Keep both foreground limits active. Use zero
padding for the file tail and mix the completed stems at the current
fader gains. Keep the released path for unbuffered live input.

Dense layers and complex transfer cost an estimated 638,976 extra
multiply-accumulates per 128-sample hop. This excludes both distance
checks, transforms, overlap-add, projection and memory traffic. A
training objective cannot guarantee a processing deadline. Measure
two-deck playback on the target host before use in a set.

## Play the centered model with a variable energy limit

Use `stemgenrt.lifted_remix_export` and select `joint` for the adaptive
limit. Supply the aligned dry input and original stereo estimates.
The graph computes the allowance on each completed 512-sample block.
The input and the original foregrounds share the 3,072-sample delay.
The correction reads no extra history or preview for the allowance.

Keep the five state arrays and 135,177 values separate per deck.
Preserve them together at cue points or clear and pre-roll both stages
at a seek. Feed 512, 1,024, 2,048 or 4,096 samples per call. Zero-pad
at the file end. The smallest group still requires at least 3,712
readable samples including release alignment. Apply current fader
gains after correction. Keep the released path for unbuffered input.

The extra 638,976 dense and complex multiply-accumulates per 128-sample
hop exclude transforms, overlap-add, energy reductions, conditional
projection and memory access. Measure sustained two-deck playback on
the target host. The file experiment grants no deployment approval.

## Play a centered model with a learned correction gain

Export `stemgenrt.advantage_remix_export` with `--arm joint` to
include the per-foreground decision. The other arms skip the decision
head during playback. Supply the aligned dry stereo stream and its
released stems. Use the same 3,072-sample delay for both. The gain
uses the current completed stereo block and the same centered features
as the correction. It adds no state or preview.

Keep the five state arrays and 135,177 values separate per deck.
Preserve them together at cue points or clear and pre-roll both stages
at a seek. Feed 512, 1,024, 2,048 or 4,096 samples per call. Zero-pad
at the file end. The smallest group still requires at least 3,712
readable samples including release alignment. Apply current fader
gains after correction. Keep the released path for unbuffered input.

The extra computation per 128-sample hop is an estimated 640,656
dense and complex multiply-accumulates for the learned arm and
638,976 for each control. These counts exclude transforms, overlap-add,
feature pooling, energy reductions, projections and memory access.
Measure sustained two-deck playback on the intended hardware. This
file experiment grants no deployment approval.

## Run the protected file correction in C++17

This playback option implements `GuardedRemix("joint")` from the
two-limit experiment. It expects completed estimates from the same
first stage. Use the existing `guarded_remix_training` plan and its
final checkpoint. The learned correction gain in the next experiment
has its own graph and a different interface.

```sh
python -m stemgenrt.prepared_transfer_export --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --destination "$NEW_TRANSFER"
```

The command prints the file size, SHA-256, source model identity,
recorded first stage, state shapes and alignment. Verify the file hash
with that receipt before loading the transfer. Keep the receipt with
the matching first stage. The file contains a 16-byte format tag, the
six dense weight matrices in input-major order with their biases,
the analysis window, frequency positions and projection taper. The
values use little-endian IEEE binary32. Use an ordinary floating-point
build without fast math. The numerical tests disable contraction.

Include `stemgenrt/prepared_transfer.h` from the source tree or installed
package. Construct a separate instance per deck outside the audio
callback. Allocate the instance and any saved states on the heap.

```cpp
#include <fstream>
#include <memory>
#include "stemgenrt/prepared_transfer.h"

using Transfer = stemgenrt::prepared::Transfer;

std::unique_ptr<Transfer> open_transfer(const char* verified_path) {
    std::ifstream file(verified_path, std::ios::binary);
    return std::make_unique<Transfer>(Transfer::read(file));
}
```

Call `deck->process(dry, estimates, output)` on the preparation worker.
Supply three disjoint contiguous FP32 arrays. Use 512 samples per channel
in each array. Store the dry input as two channels. For both stem arrays
use Drums, Bass, Vocals, Other order with left then right inside each
stem. All inputs must be finite. The call reuses deck storage and does
no file access. It adds 3,072 samples of alignment. Discard the first
six output blocks, pad the last input block and feed six additional
zero blocks to flush the end. Trim to the file length.

For a cue, save a copy of `deck->state()` together with the release
separator state at the same position. Restore both on the same model
and check the return value of `deck->restore(saved)`. Alternatively,
call `deck->clear()`, reset the release model and pre-roll both stages.
Keep each instance on one worker and send completed audio through the
deck queue. Apply current faders to the aligned outputs. Check the
actual host's scheduling and reserve. The shortest group still needs
at least 3,712 readable input samples. This path assumes advance file
access and has no live-input qualification.

## Play the model trained with the Huber penalty for fader moves

Use `stemgenrt.huber_remix_export` with `joint` for the Huber loss
or `log` for the logarithmic control. Both graphs use the uniform
twofold power allowance. The `local` comparator has a strict limit.
Supply the original stereo estimates and the aligned dry input.
The output delay is 3,072 samples after release alignment. Each
graph runs independently of the current fader settings.

Keep the five state arrays and 135,177 values separate per deck.
Preserve them together at cue points or clear and pre-roll both stages
at a seek. Feed 512, 1,024, 2,048 or 4,096 samples per call. Zero-pad
at the file end. The smallest group still requires at least 3,712
readable samples including release alignment. Apply current fader
gains after correction. Keep the released path for unbuffered input.

The extra 638,976 dense and complex multiply-accumulates per 128-sample
hop exclude transforms, overlap-add, energy reductions, conditional
projection and memory access. Measure sustained two-deck playback on
the target host. The file experiment grants no deployment approval.

## Mix two prepared decks with independent playback rates

Use `stemgenrt/prepared_mixer.h` for separated file audio that has
already been aligned and trimmed to the playhead. It accepts the
512-sample output groups of the protected transfer and other aligned
stereo four-stem models. It has no dependency on a specific set of
weights. This example uses eight groups of storage per deck.

```cpp
#include <memory>
#include "stemgenrt/prepared_mixer.h"

using Mixer = stemgenrt::prepared::Mixer<8>;
auto mixer = std::make_unique<Mixer>();
```

Use one preparation worker per deck and one audio consumer. Allocate
the mixer and input buffers before starting the threads. Use deck
indices zero and one. Count groups independently from zero after
discarding each model's initial alignment delay.

- On each worker, check `mixer->accepts(deck, index)` before running
  the next group. If full, wait off the audio thread. Fill a
  `Mixer::Block` with contiguous finite samples, indexed by stem,
  then channel, then sample. Use Drums, Bass, Vocals, Other order.
  Call `mixer->publish(deck, index, block)`. Advance the index only
  after a successful write. Supply adjacent zero padding at the end.
- On the consumer, call `mixer->mix(rates, gains, output)` once per
  128-sample callback. Use `Mixer::Rates`, `Mixer::Gains` and
  `Mixer::Stereo` for the three arrays. Each rate is an integer
  number of source samples consumed per callback from 64 to 192.
  Use 128 for normal speed. This is linear interpolation with pitch
  changes. Include the crossfader in each finite gain. Store gains
  in deck, stem, output sample order. Output contains the summed left
  channel followed by the summed right channel. Reserve headroom.
- Check the returned `valid` and `missing` fields. An invalid rate
  silences the mix and leaves both positions unchanged. Bit zero or
  one of `missing` signals that the corresponding deck lacked data
  at the start of a valid call. Only the unavailable side goes silent.
  Both playheads continue. Each read includes a guard sample at the
  next position, including at integer phases. A producer catching up
  after a gap must continue computing every group in sequence.
- On a seek, stop both workers and the consumer before calling
  `mixer->clear()`. Reset or restore the separators at matching
  positions and prefill the queues before playing. The mixer alone
  cannot restore model histories. Never clear it during playback.

Eight output groups cover 4,096 samples of track audio, about 92.9 ms
at normal speed. The centered protected model needs 7,296 readable
input samples to fill that queue including first-stage alignment.
The current gains are applied when the audio is read. Measure actual
device latency, wake times and starvation on the intended host. The
tests cover finite samples, ordering, resets, overflow rejection,
variable rates and missing audio. They do not certify a buffer size.

## Play a file with independent transfers for stereo center and width

Export `stemgenrt.axis_remix_export` with `joint` for both stereo cues
and separate complex coefficients. Use `split` to omit the added cues
or `local` to link the coefficients. Give the model the aligned dry
deck and its four completed stereo estimates. Keep stereo throughout
file preparation, including for a mono PA. If needed, fold the
finished mix to mono after applying the four faders.

Use a separate set of five state arrays per deck, with 135,177 values.
The graph accepts 512, 1,024, 2,048 or 4,096 samples per call. It adds
3,072 samples after the original 128-sample alignment. The smallest
call requires 3,712 readable input samples. Zero-pad at the end and
trim to the actual duration. Restore all state at matching cue points
or clear and pre-roll the two stages on a seek.

Counting both heads and the additional cue projection gives 675,840
dense and complex multiply-accumulates per 128-sample hop. Measure
the full cost on the host including transforms, cue calculations,
overlap, memory access and final protection. The prepared file graph
has no live input or host approval. The earlier optimized C++ kernel
supports only its original linked model.

## Run the live spectral transfer without an extra queue

`stemgenrt.hop_remix_export` can write a single experimental ONNX
graph or, with `--native`, a small binary for the C++17 class
`stemgenrt::live::Transfer` in `stemgenrt/hop_transfer.h`. The
native binary contains the six layers, windows, frequency coordinates,
synthesis denominator and variant number. Check its SHA-256 and the
three worker identities in the export receipt before use. Load and
construct one transfer per stream outside the audio callback.

Use the original three worker partitions on each 128-sample stereo
input. After they finish, pass the following to `process` in order.

1. Supply the previous stereo input (zero initially) and current stereo input.
2. Pass three pointers to the completed Drums, Bass and Vocals audio.
3. Pass three pointers to the corresponding **new** spectral numerator
   tails. Their zero-based indices in the 13-state graph are 3, 8 and 12.
   Each contains 256 contiguous floats in channel-major order. Neither
   the Drums waveform tail nor any samples from a subsequent call belong here.
4. Supply a disjoint buffer for four channel-major stereo outputs in
   Drums, Bass, Vocals, Other order.

Each call consumes and returns exactly 128 samples per channel.
Clear all workers, both transfer states and the previous input together
at reset. A snapshot must also preserve all three parts. The transfer
adds 6,656 state floats for the last two output hops and six prior
feature frames. The ONNX graph exposes them after the original 13
states. The native code packs each stereo pair into one complex
transform, uses fixed storage and writes the result within this call.

### Emit the first known sample immediately

For inline playback, finish **both** the original and corrected paths
with this stateless operation, inside the same timed callback.

```cpp
stemgenrt::live::Transfer::emit_inline(
    audio, {drums_tail, bass_tail, vocals_tail}, drums_wave_tail, output);
```

Here `audio` is the current stereo input. Pass the three newly returned
spectral tails (3, 8 and 12), the newly returned Drums waveform tail (4)
and the assembled four outputs. All indices are zero-based. Use the
unmodified worker outputs to update state. Call this function exactly
once per block, including the final zero hop. The Python reference is
`hop_remix_export.emit_inline(block, audio, after)`. It accepts a single
call and the returned states of the corresponding model.

At position zero, the current spectral synthesis window and the Drums
waveform synthesis window both vanish. The divisor is one. The filter
taper is zero there too. The next block's first Drums value is therefore
the sum of the two returned Drums tails at zero. Bass and Vocals equal
their respective tail values. Subtract these three from the first input
sample to recover Other. Keep positions 1 through 127 and append those
four stereo values. This preserves the entire aligned waveform. Changing
the windows, normalization or edge taper requires a new proof.

The reference graph has 128 samples of alignment. Inline playback has
**127 samples of alignment**. With 128 samples of acquisition this is
**255 samples (5.782 ms)**. Discard 127 leading samples once after reset,
flush with one zero hop and trim to the input length. A continually
running host must align the corresponding dry signal to the same 127
samples. Use the timeline appropriate to the saved state at seeks.
This path assumes no additional host queue or worker reserve.

At 44.1 kHz the processing deadline is **2.9025 ms per hop**. Waiting
for another block would violate the live contract.
Account separately for any host queues, plugin worker
reserve and device I/O. Each variant adds 11,280 parameters and 380,928
dense multiply-accumulates per hop. The count excludes the transforms,
feature arithmetic, constraints, memory movement and scheduling.

Check agreement with one-hop PyTorch including every state, seek, EOF
and saved-state restart. Time complete calls with one and two decks.
Report upper percentiles, missed deadlines and backlog. Measured
latency on the intended hardware and plugin configuration remains
necessary before deployment. These exports leave the release intact.

## Inline playback with finer bass bands

Use `stemgenrt.lowband_remix_export` for the FP32 graph. For three
workers supply `--native` to the same export command and load the
verified binary with `stemgenrt::lowband::Transfer::read` from
`stemgenrt/lowband_transfer.h`. Load it outside the audio callback.
The file includes the forward projection, block phases, inverse matrix
and all transfer weights for one arm. These constants have a separate
format from the short model.

Call `process` with the previous and current stereo inputs, the three
completed foreground outputs and their three new spectral tails. Use
the disjoint, channel-major output storage described in the live hop
guide. Finish the call with
`stemgenrt::lowband::Transfer::emit_inline`, supplying current input,
new spectral tails 3, 8 and 12, Drums waveform tail 4 and the output
buffer. The Python reference is `lowband_remix_export.emit_inline`.
Both use the new worker states. The first point still has unit divisor,
zero current synthesis weight and zero taper.

The full graph uses 128 samples of alignment. With the inline step,
discard 127 initial samples and flush the end with one zero hop. Match
the dry stream to 127 samples of alignment. Including acquisition this
is **255 samples or 5.782 ms** at 44.1 kHz. No file, prepared stem or
additional worker reserve enters this path. Host I/O and processing
deadlines need separate measurements.

Alongside the 13 original states, preserve two tensors per deck. The
first has 9,328 floats for two prior short estimates per channel and
fourteen summaries per channel. The second holds 6,912 floats for six
frames of 48 bands with 24 features. Restore and reset these together
with the three workers and the last input. Missing or old state at a
seek can change the opening even with the same model.

Each arm uses 11,280 parameters and at most 758,784 dense
multiply-accumulates per hop including the partial Fourier transforms.
The separate 512-point transforms, nonlinearities, reductions and
scheduling also cost time. Measure full 128-sample calls on one and two
decks, including final assembly. Report every missed 2.9025 ms deadline.
The released model and host compensation settings remain unchanged.

## Optional fixed-size transforms for independent workers

The released Drums and Vocals workers each perform a 1,024-point
analysis and synthesis per channel. Bass uses both plus a 4,096-point
analysis. Use the pinned independent FP32 export to create a separate
set of three graphs for a native experiment.

```sh
python -m stemgenrt.fixed_fourier --source models/independent.onnx \
  --destination /path/to/new-workers
```

Check the resulting `manifest.json` before loading. The exporter
rejects an unexpected parent checksum or an existing destination.
It records the input and output worker hashes, phase tables and native
header. Use ONNX Runtime 1.26.0 on the CPU. Generate the tables with
the same runtime build and platform as the intended workers. Always
keep the original exports available for comparison.

The native runner needs C++17, strict FP32 and disabled contraction
(`-ffp-contract=off` with GCC or Clang). Register the extra domain
before creating the worker sessions. The bank and environment must
outlive the sessions.

```cpp
#include "stemgenrt/fixed_fourier.h"

Ort::Env environment(ORT_LOGGING_LEVEL_ERROR, "workers");
stemgenrt::fourier::Bank bank;
Ort::SessionOptions settings;
settings.SetIntraOpNumThreads(1);
settings.SetInterOpNumThreads(1);
settings.Add(bank.domain);
Ort::Session bass(environment, ORT_TSTR("bass.onnx"), settings);
```

Keep an independent set of states and input and output storage for each
deck. These graphs still require five Drums states, four Bass states
and four Vocals states. Follow the same final assembly and inline
alignment as above. The transforms change no trained weights and add
no state or signal delay. Standard sessions without the custom domain
cannot load these graphs.

The forward and inverse transforms use separate tables obtained from
a unit impulse at position one. Both halves of each butterfly use
their measured phases. Rounding the second half by negating a result
from the first can change the worker trajectory. Check the complete
trajectory on the target machine, including signed zeros, simultaneous
decks and restarts. Compare every audio and state value with the original
workers. Measure scheduling delays and missed deadlines separately.
This experiment leaves installed plugins, default exports and release
selection unchanged.

## Live output with the alignment inside the graph

Use `stemgenrt.worker_remix_export` with the fitted worker plan. Its
default FP32 graph returns 128 stereo samples per stem, ready for the
host. With 128 samples of acquisition and **127 samples of alignment**,
signal delay is 255 samples, or **5.782 ms at 44.1 kHz**. This leaves no
room for an additional queue. A 128-sample block arrives every 2.9025 ms.

Read the architecture in the export receipt. Check
`embedded_inline_output`, a sample rate of 44100 and
`algorithmic_latency_samples` equal to 255. Supply one block per call
and feed back all 15 returned state tensors. Use the audio as returned.
Applying `emit_inline` again would shift it twice. Delay a parallel dry
path by 127 samples at this interface. For a finite stream, pad its final
block, flush once with a zero block, discard the first 127 samples and
keep exactly the input length.

The same output rule is available to fitted live hop, low-band and
worker models through this command.

```sh
python -m stemgenrt.inline_output --plan "$PLAN" --sha256 "$DIGEST" \
  --endpoint-sha256 "$ENDPOINT" --arm joint --destination "$NEW_GRAPH"
```

For PyTorch worker models use `process_inline` on one hop. The lower
level `forward` and the earlier families' original raw graphs retain
128 samples of alignment for reference tests. Their raw audio requires
the separate inline step before live use.

### Three independent workers

For the native path add `--native` to the worker export command, use a
new destination and verify the binary against its receipt. Load it
outside the callback with `stemgenrt::worker::Transfer::read` from
`stemgenrt/worker_transfer.h`. Use one transfer object per deck and the
matching original workers. Keep both worker state banks until assembly.

Call `process_inline` once with the previous stereo input, current
stereo input, three completed estimates, three current spectral
numerator tails, the current Drums waveform tail, previous and current
global summaries and disjoint output storage. Use the same channel-major
layout as the live hop transfer. The pointers in each triplet must
follow Drums, Bass, Vocals order. The tails occupy states 3, 8 and 12.
Drums waveform uses state 4. In states 2, 7 and 11 point to the last
192, 160 and 192 floats of each single-stream tensor respectively.
The transfer keeps 2,048 prior audio values and 4,608 prior features.
Reset it together with the workers and the previous input on a new deck.

The first sample at the next synthesis boundary is already determined.
The synthesis windows start at zero, normalization at one and the
transfer taper at zero. Both deployment paths use that same sample.
Verify all offsets, state restart and deadlines on the intended host.
Plugin buffering, device I/O and scheduling require separate checks.
This experiment leaves the release and its plugin behavior unchanged.

## Live joint waveform and spectral output

Use `stemgenrt.hybrid_remix_export` to export the selected CUDA
endpoint. The default ONNX graph shifts the output internally. Feed
a single stereo signal from the DJ mixer's main output. Send one
128-sample block per call and carry all 15 state tensors. Do not
apply a second shift. For the streaming PyTorch interface call
`process_inline`. The matching dry path at this interface has 127
samples of alignment. For a finite signal pad the last block, flush
once with zeros, discard the 127 leading samples and keep the original
length.

For native playback add `--native` to the same export command and
verify the resulting checksum before loading. Use
`stemgenrt::hybrid::Transfer::read` from
`stemgenrt/hybrid_transfer.h`. Keep the previous and current global
summaries, spectral numerator tails, Drums waveform tail and other
inputs in the same order as the worker transfer. Call `process_inline`
once per block. Use one transfer instance and one set of three workers
for the entire stereo mix. Keep their states continuous through cuts,
fader moves and crossfades. Reset all four components together when
the audio stream restarts. No queued output or additional audio call
is needed.

This path uses 255 samples including acquisition (5.782 ms at
44.1 kHz). The 128-sample callback deadline remains 2.9025 ms.
Measure the complete implementation on the intended live host.
The research export does not qualify a plugin or change the release.

### Earlier learned waveform filters

The same `stemgenrt.inline_output` command also accepts the learned
waveform model's training plan and final endpoint. The current
worker tails supply the first sample of the original estimates, but
the earlier filter changes this sample too. `stemgenrt.atom_inline`
recovers it with the filter coefficients in slot 14 and the original
sample history in slot 13. All state indices are zero-based. The
spectral difference channels and the new transform have zero weight
there. No input beyond this hop enters the calculation.

This ONNX export has the same 127-sample alignment and one-call
flush as the hybrid model. Use the returned audio directly. The
original waveform training and scoring code keeps its historical
alignment. Check numerical parity and block completion on the target
host before using either export live.

### Cross-stem attention with the existing workers

Use the left and right channels of the mixer output as the only audio
input. At 44.1 kHz every call takes 128 stereo samples. The returned
Drums, Bass, Vocals and Other have 127 samples of alignment. Including
input acquisition, the signal delay is **255 samples (5.782 ms)**.
The complete call must finish within 2.9025 ms. The research model
has no lookahead, extra output queue or additional synchronization
between workers.

Use `StreamingRemix.process_inline` or the graph from
`stemgenrt.stem_attention_remix_export` directly. The graph already
contains the endpoint calculation. Do not shift its output again.
The module also returns aligned samples on direct calls. Keep the
15 states in their exported order. The two refinement states contain
6,656 floats in total. Keep all state across changes in the mix and
reset only when the input stream restarts. A finite stream needs
one silent flush, removal of the initial 127 samples and trimming
to its original length.

For a native host, use the same plan and endpoint with `--native`
and a fresh destination. Verify the receipt and worker hashes.
Read the weights off the audio thread with
`stemgenrt::stem_attention::Transfer::read` in
`stemgenrt/stem_attention_transfer.h`. Keep both worker state banks
through `process_inline`. Supply the previous and current stereo
blocks, the three worker estimates and spectral numerator tails,
the Drums waveform tail and the two sets of global recurrent vectors.
Each triple is in Drums, Bass, Vocals order. Read the last layer of
states 2, 7 and 11 with widths 192, 160 and 192 respectively. All
indices are zero-based. Other uses the same input and estimates.

The reference synthesis function exists for waveform tests only.
Time the inline entry point on the intended host, including thread
scheduling and audio delivery. A correct signal delay alone cannot
establish plugin or device latency.

### Optional x86 worker weight storage

The same three worker graphs can use packed projection coefficients.
This is a deployment experiment. The adapter, state layout, FFT sizes,
128-sample call and inline endpoint stay unchanged. The activation and
accumulation precision remains FP32. Rounding the weights can change
the separated audio and recurrent trajectory.

Start with the original independent FP32 graph. The exporter verifies
its hash and exports the fixed transforms first. Choose new directories
for the packed graph and its reference.

```sh
python -m stemgenrt.stereo_dense --source models/independent.onnx \
    --destination workers-dense8 --profile Dense8
python -m stemgenrt.stereo_dense --source models/independent.onnx \
    --destination workers-expanded8 --profile Dense8 --expanded
```

`Global16` stores the 24 global matrices in binary16. `Dense16`,
`Dense12` and `Dense8` cover 88 matrices including the band and
waveform projections. The local recurrent matrices remain FP32.
Fixed-point storage uses one power-of-two unit per output column.
No calibration data or additional training is involved.

The packed CPU kernels in `stereo_dense.h` require AVX2, FMA and
F16C. Enable them only on CPUs with support for all three. Compile
the worker translation unit with C++17 and flags such as
`-mavx2 -mfma -mf16c -ffp-contract=off` on GCC or
`/arch:AVX2 /fp:precise` on MSVC. Use ONNX Runtime 1.26.0. Register
both custom domains before opening the three worker sessions and
keep the operator banks alive for their entire lifetime.

```cpp
#include "fixed_fourier.h"
#include "stereo_dense.h"

stemgenrt::fourier::Bank transforms;
stereo_dense::Bank projections;
Ort::SessionOptions options;
options.SetIntraOpNumThreads(1);
options.SetInterOpNumThreads(1);
options.Add(transforms.domain);
options.Add(projections.domain);
```

For the expanded reference, register just the fixed transform bank.
Verify the manifest, original graph, header hashes, worker order and
state shapes before playback. Compare every output and state against
the expanded reference on the intended hardware. Also compare the
rounded model with the original FP32 weights to quantify the audio
change. Check callback deadlines including all workers and final
assembly. The packed kernels do not support Apple silicon.

## Deployment after refreshing training excerpts

The shared inline exporter accepts both original and refreshed
cross-stem attention training plans. Use the plan and endpoint belonging
to the same run. The loader checks the training recipe and visit
schedule. Export uses the final moving average without running any
optimizer steps or reading source audio.

The program receives one stereo output from the DJ mixer.
All three workers share each block. The live graph still consumes
128 samples per channel, carries 15 states and emits 128 samples
per output channel. With 127 samples of alignment, signal delay
including acquisition is 255 samples at 44.1 kHz (5.782 ms).
Do not add a further queue or repeat the alignment. Measure the
2.9025 ms block deadline on the intended host, including all
worker coordination and final assembly.

### Local worker projections in the current call

Feed the stereo output of the mixer to `band_state_remix.StreamingRemix`
or use the default ONNX graph from `stemgenrt.band_state_remix_export`.
A call takes 128 samples per channel at 44.1 kHz. The graph already
applies 127 samples of alignment. Total signal delay including input
acquisition is **255 samples (5.782 ms)**. The call must complete every
2.9025 ms. Host buffering, scheduling and device I/O need separate
measurements. The reference graph uses training coordinates and is
only for numerical comparisons.

Keep the existing 15 state tensors in order. The final two tensors
still contain 6,656 floats. Carry them across transitions and clear
all states only when restarting the input stream. For a finite
recording, append one zero block, discard the initial 127 samples
and trim the output to the recording length.

For the native path, use the same export command with `--native`
and a fresh destination. Verify the endpoint, coefficient and worker
hashes. Load the coefficients off the audio thread using
`stemgenrt::band_state::Transfer::read` from
`stemgenrt/band_state_transfer.h`. Keep the previous and current
state banks through the call to `process_inline`. Supply the usual
previous and current stereo blocks, estimates, spectral numerator
tails, Drums waveform tail and previous and current global states.
The final triplet before the output pointer contains only the
**current** frequency-local states.

| Worker | Global state | Global width | Local state | Local shape |
| --- | ---: | ---: | ---: | ---: |
| Drums | 2 | 192 | 1 | 20 × 96 |
| Bass | 7 | 160 | 6 | 17 × 80 |
| Vocals | 11 | 192 | 10 | 20 × 96 |

Indices are zero-based. In each case pass the last layer, with the
local vectors in band-major order. The local data are already part of
the worker outputs. There is no extra state buffer, audio queue or
fourth worker for Other.

### Recurrent screen

Use `recurrent_screen_export` for the screen checkpoints. It loads both
the trained head and the recurrent weights for the joint arm, then
exports one complete FP32 graph. A transfer-only payload applied to
the original workers cannot reproduce a changed recurrent model. A
native host also needs the matching worker weights. The live graph
has 128 samples of input acquisition and 127 samples of alignment.
At 44.1 kHz the 255 samples give 5.782 ms of signal delay. Verify
the 2.9025 ms callback deadline separately on the intended hardware.

## Deploying a paired input-response candidate

Training uses controlled changes to the mix. Playback takes one stereo
signal. Neither reference signals nor fader settings are inputs to the
separator. Both training arms have the same streaming graph and state
layout as the aligned band model. Latency remains 128 input samples
plus 127 samples of alignment, or 5.782 ms at 44.1 kHz. The callback
period is 2.9025 ms. Host and device timing still need measurement.

Use `stemgenrt.stem_response_export` to recreate the chosen moving
average and write a self-contained FP32 graph. The graph includes the
new weights of every worker and the correction stage. For a native
worker split, assemble the three children of the fitted model as
`IndependentStems(**net.peers).eval()`. Export that object using
`independent_export.export_fp32`, partition its graph and build
the correction with `band_state_remix_export.export_native(net, path)`.
Check all three worker weight digests and the adapter digest together.
Substituting the earlier release workers changes the estimates. Keep the
inline sample assembly and check the complete stream against the fitted
reference before measuring delivery time.

## Sharing previous states between recurrent layers

The complete graph accepts a single block of 128 stereo samples and
the existing 15 states. It emits four aligned estimates and the next
15 states. Input acquisition and embedded alignment total 255 samples
at 44.1 kHz. There is no additional audio queue. Each callback still
has 2.9025 ms to finish. The exchange adds 218,384 dense multiplies
per hop to the complete graph. This count omits softmax, data movement
and scheduling. Measure the whole callback on the target device.

Use `stemgenrt.latent_exchange_export` with `--workers` and a new directory
to export the three branches and native output filter. Verify every
digest in the manifest as one set. The new worker graphs contain the
learned projections. To run a block, bind each branch's ordinary inputs
and two additional read-only state views in its manifest order.

| Receiver | Previous local state indices | Shapes of borrowed layer-zero views |
| --- | --- | --- |
| Drums | 6, 10 | (1, 17, 80) and (1, 20, 96) |
| Bass | 1, 10 | (1, 20, 96) and (1, 20, 96) |
| Vocals | 1, 6 | (1, 20, 96) and (1, 17, 80) |

Keep input and output state banks separate. Bind all three branches
to the same input bank before dispatch. Use the same mixer samples for
all three calls. After they finish, run the native band-state readout
with the previous and current states and assemble the inline boundary
sample once. Swap state banks only after all consumers finish. Reset
both banks, the prior audio block and the filter on a new stream.
Retain state during ordinary cuts and fades. The three graphs repeat
key and value projection work to avoid a mid-call dependency. Compare
the whole graph, all three branches together and the live reference
including every returned state before qualifying a host.

### Deploying a model trained with complementary blends

The training pair is absent from the live interface. Export either
`shared` or `separate` with `stemgenrt.stem_blends_export` using the
registered plan and endpoint hashes. Restore the model's own three
workers and its corresponding 35,736-parameter output stage together.
The ONNX graph uses one stereo block of 128 samples and carries 15
state tensors between calls. It emits four aligned stereo blocks,
including the last sample in the same call.

The 128 samples of acquisition and 127 samples of output alignment give
255 samples or 5.782 ms at 44.1 kHz. No extra prebuffer, future input,
level controls or track metadata are needed. Check all output samples
and carried states, then time the target host against the 2.9025 ms
callback interval before using a model live.

### Direct C++ inference with the trained workers

The assignment model uses the same independent branches and 35,736-parameter
correction as the separate-blend control. A new exporter writes one complete
native bundle. Install the training and ONNX extras for export. The C++20
inference path runs without a Python or ONNX Runtime dependency.

```bash
python -m stemgenrt.stem_assignment_export \
  --plan "$PLAN" --sha256 "$DIGEST" --endpoint-sha256 "$ENDPOINT" \
  --arm assignment --native --destination "$NEW_DIRECTORY"
```

Omit `--native` and supply a new file path to export the one-hop ONNX
graph. For an existing compatible band-state model, call
`stemgenrt.fused_specialists.export_bundle(model, directory)` with the
complete evaluation-mode model. The interlayer exchange uses different
worker dependencies and has its own export path.

Keep the printed `manifest_sha256` in the application’s trusted model
inventory. Before loading the files, verify this digest and the checksums
of both binaries on the control thread. Use a protected directory whose
contents cannot change between verification and initialization.

```python
from stemgenrt.fused_specialists import verify_bundle
manifest = verify_bundle(directory, trusted_manifest_sha256)
```

Use the headers under `stemgenrt`. Compile as C++20 with strict FP32 math
and contraction disabled. On GCC and Clang use `-O3 -ffp-contract=off
-fno-fast-math`. On compatible x86 processors the additional flags
`-mavx2 -mfma -mf16c` enable a tiled SIMD path. The optional
`STEMGENRT_GNU_MATH` mode requires the corresponding GNU vector math
symbols on glibc. Target these builds only to processors and runtimes that
provide those instructions and symbols. The default path works with full
precision and does not require x86 intrinsics.

```cpp
#include "fused_chain.h"
#include <fstream>

// Initialize outside the callback, after authenticating the files.
std::ifstream workers("network.dat", std::ios::binary);
std::ifstream head("head.dat", std::ios::binary);
stemgenrt::fused::Chain separator(workers, head, 32);

// On each call, input is float[256] and output is a distinct float[1024].
// Channels are planar. Output order is Drums, Bass, Vocals, Other.
separator.process(input, output);
```

The constructor loads both binaries and allocates state. The serial call
reads only its current stereo hop plus past state. A parallel host can
dispatch `branch(0, input)`, `branch(1, input)` and `branch(2, input)` to
persistent workers. Give all three the same immutable input. Wait for all
three to finish. Then call `join(input, output)` once before any branch
starts the next hop. Keep state through fades and cuts. Use `reset()` when
starting a new stream or after a seek. Reserve `snapshot()` for non-audio
threads while the separator is idle.

The optional 16 and 8 bit settings change in-memory storage of selected
matrices. Both preserve the local recurrent matrices, activations, state
and correction in FP32. They are lossy inference variants. The weights on
disk remain FP32. Verify accuracy and latency independently for each mode.

The host receives one block of 128 samples per channel at 44.1 kHz. A
127-sample alignment inside the block gives 255 samples of total signal
delay, or 5.782 ms. The separate service deadline is 2.9025 ms per call.
Measure complete callbacks including worker wake-up and synchronization
on the intended device before considering any build ready for performance.

### Packed inference on Windows

Use an x64 Native Tools command prompt for Visual Studio 2022. The portable
build uses FP32 coefficients. Build a second executable with `/arch:AVX2`
for 32, 16 or 8 bit matrix storage. This version also requires FMA, F16C
and operating system support for the YMM registers. Check these features
from a baseline process before running the optimized binary. The host
must dispatch to a compatible build before calling the separator.

```bat
cl /nologo /std:c++20 /EHsc /O2 /fp:precise /permissive- /utf-8 /MT /Istemgenrt tests\fused_chain_probe.cpp /Feportable.exe
portable.exe features
```

If the result is `packed`, the same command with `/arch:AVX2` and
`/Fevector.exe` builds the packed test program. Add
`/DSTEMGENRT_MSVC_MATH` to use the MSVC vector versions of exp, tanh
and log1p. The optional math library can change floating-point rounding.
Run the following in the repository to exercise all three builds on a compatible x64 machine.

```bat
python scripts\run_cpu_tests.py -q tests\test_fused_specialists.py
```

The probe reads and writes binary audio. It checks the serial and parallel
interfaces against each other, checks reset behavior, and returns all four
stems and the final states. It uses no audio device. A passing test does
not qualify the scheduling or deadline performance of a plug-in.
