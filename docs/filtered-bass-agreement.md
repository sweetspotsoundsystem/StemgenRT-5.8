# Training and exporting the bandwidth-limited Bass readout

The readout uses the Bass agreement weights fitted on ordinary, quiet-accompaniment, isolated and Bass-absent recordings. It interpolates consecutive gains with a raised cosine over each 128-sample hop. A causal 64-tap filter then limits the bandwidth of the additive correction before it is summed with the original Bass estimate. The filter is the normalized truncated impulse response of three identical poles at 1500 Hz. Other is recomputed from the physical mixture and the three emitted stems.

The combined graph carries two additional FP32 tensors within the Bass group. The previous gain has shape `[1, 1]`. The previous 63 correction samples per stereo channel have shape `[1, 2, 63]`. Together they use 508 bytes per stream. With the spectral Bass specialist the graph has 15 states. Its physical output corresponds to the preceding input hop, including at flush.

### Reproducing the trained readout

First collect artist statistics from the authenticated base specialists and the licensed audio identified in the calibration plan. Then recover the fitted coefficients from those statistics. The transfer comparison fixes those coefficients and the filter response before scoring.

    export CUBLAS_WORKSPACE_CONFIG=:4096:8
    python scripts/train_bass_agreement.py statistics --device cuda --plan "$CAL" --plan-sha256 "$CAL_SHA" --output "$FIT"
    python scripts/train_filtered_bass.py refit --calibration-plan "$CAL" --calibration-sha256 "$CAL_SHA" --study-plan "$STUDY" --study-sha256 "$STUDY_SHA" --fit-records "$FIT" --output "$OUT"
    python scripts/train_filtered_bass.py score --calibration-plan "$CAL" --calibration-sha256 "$CAL_SHA" --study-plan "$STUDY" --study-sha256 "$STUDY_SHA" --fit-records "$FIT" --output "$OUT" --device cpu
    python scripts/train_filtered_bass.py report --calibration-plan "$CAL" --calibration-sha256 "$CAL_SHA" --study-plan "$STUDY" --study-sha256 "$STUDY_SHA" --fit-records "$FIT" --output "$OUT" --device cpu

The scoring command also supports CUDA. Each completed artist has a checked record, so interrupted collection can resume. The comparison measures isolated Bass, ordinary Bass and physical Other, quiet accompaniment, target-absent output, hop boundaries, all adjacent samples, and error above 4 kHz. The release, four-parent model, abrupt gate, full-band crossfade and bandwidth-limited crossfade are scored on identical source coordinates.

### Streaming export

Use the regular independent exporter with the released Drums and Vocals checkpoints and all four Bass averaging parents. Select `--bass-agreement-gate /path/to/weights.json SHA256 filtered`. The exporter authenticates the learned coefficients against the underlying specialist weights and records the additional filter state in the graph interface. The combined C++ worker and the independent Bass partition support this state layout. Deployment timing and listening require separate measurements.
