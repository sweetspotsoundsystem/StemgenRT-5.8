# Four-phase offline separation target

This evaluation runs the frozen Drums, Bass and Vocals specialists on four different 128-sample hop boundaries. Offsets of 0, 32, 64 and 96 samples are fixed in advance. Each estimated waveform is brought back to the original sample coordinates, then the four estimates receive equal weight. Physical Other is reconstructed after averaging.

The comparisons keep the original grid, the single 64-sample shift, averaging only Bass, and averaging only Drums and Vocals. The registration identifies both artist panels, true reference files and the four Bass averaging checkpoints. Each saved artist record can be reused on the same device. The metrics include isolated Bass, Bass-absent output, quiet accompaniment, ordinary estimates of all four stems, hop-boundary error, and error above 4 kHz.

    export CUBLAS_WORKSPACE_CONFIG=:4096:8
    python scripts/evaluate_hop_phase_teacher.py score --plan "$PLAN" --sha256 "$SHA" --output "$OUT" --device cuda
    python scripts/evaluate_hop_phase_teacher.py report --plan "$PLAN" --sha256 "$SHA" --output "$OUT" --device cuda

The offline ensemble uses four separation passes and can require up to 96 extra input samples to assemble a complete original-grid output hop. A single-pass student needs its own training, export and quality measurements.
