# Hop-local mixture agreement for Bass

When isolated Bass audio already sounds close to the estimated Bass, a small residual error can dominate its separation score. This experimental readout learns when to add part of the difference between the physical mixture and estimated Bass back to Bass. It recomputes Other from the three emitted stems. Drums and Vocals keep their own estimates.

The readout measures the stereo mean-square difference and mixture power over the same emitted 128-sample hop. Four cumulative linear ramps turn their ratio in decibels into a correction fraction between zero and one half. The knots are 8, 20, 32, 44 and 56 dB. The model shares the fraction across both stereo channels. It reuses the Bass input history within the 13-state streaming interface and handles any whole number of hops in the native renderer.

Training uses ordinary mixes, mixes with accompaniment attenuated to one quarter amplitude, isolated Bass and Bass-absent mixes. A separate frozen Drums and Vocals estimate supports physical Other training on both ordinary and quiet-accompaniment mixes. The loss weights are 0.20 for ordinary Bass and Other each, 0.10 for each quiet-accompaniment stem, 0.30 for isolated Bass, and 0.10 for absent output. Fitting solves the bounded quadratic on per-artist error statistics with equal weight per corpus. A fitted constant fraction serves as the matched control. The small JSON training checkpoint records the fitting artists' observation digests, both solutions and the specialist weight identities. Interrupted data collection resumes by artist.

    export CUBLAS_WORKSPACE_CONFIG=:4096:8
    python scripts/train_bass_agreement.py statistics --device cuda --plan "$PLAN" --plan-sha256 "$SHA" --output "$OUT"
    python scripts/train_bass_agreement.py fit --device cpu --plan "$PLAN" --plan-sha256 "$SHA" --output "$OUT"
    python scripts/train_bass_agreement.py transfer --device cuda --plan "$PLAN" --plan-sha256 "$SHA" --output "$OUT"
    python scripts/train_bass_agreement.py report --device cpu --plan "$PLAN" --plan-sha256 "$SHA" --output "$OUT"

Use the independent model exporter with the same authenticated specialists and sampling-average parents. Add `--bass-agreement-gate /path/to/weights.json SHA256 conditional` to export the learned gate, or select `scalar` for its matched control. The combined FP32 graph and its separate Bass partition both emit the corrected estimate.

The [bandwidth-limited Bass readout](filtered-bass-agreement.md) uses the same supervised fit and carries the gain transition and filter history across hops.
