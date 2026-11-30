# Bass and residual Other coherence

This experimental postfilter receives the physical stereo mixture and the deployed Drums, Bass, and Vocals at the same sample coordinates. It estimates whether low-band Bass and residual Other move together. A bounded linear correction transfers energy between these two stems. Drums and Vocals pass through exactly, and the final Other waveform is reconstructed from the physical mixture.

Both training arms use two low-pass carriers, the same trailing eight hops of stereo moments and the same number of fitted coefficients. The magnitude control uses squared correlation as its fourth observable. The signed arm uses signed correlation there. Both also use the power overlap, power balance, and absolute correlation. A raised cosine interpolates successive features within each 128-sample hop.

## Fitting and scoring

Provide the frozen three specialist checkpoints, all four Bass averaging parents, the licensed training manifest, disjoint fitting and transfer artists, and the checksum of the plan that identifies them. Each completed artist record can be reused after interruption. The eight coefficients per arm are fitted with box-constrained ridge regression. The objective covers ordinary Bass and physical Other, quiet accompaniment, isolated Bass, and output on Bass-absent input. Fit records receive equal weight within each corpus and the corpora receive equal weight.

    export CUBLAS_WORKSPACE_CONFIG=:4096:8
    python scripts/train_bass_coherence.py statistics --plan "$PLAN" --sha256 "$SHA" --output "$OUT" --device cuda
    python scripts/train_bass_coherence.py fit --plan "$PLAN" --sha256 "$SHA" --output "$OUT"
    python scripts/train_bass_coherence.py transfer --plan "$PLAN" --sha256 "$SHA" --output "$OUT" --device cuda
    python scripts/train_bass_coherence.py report --plan "$PLAN" --sha256 "$SHA" --output "$OUT" --device cuda
    python scripts/train_bass_coherence.py export --plan "$PLAN" --sha256 "$SHA" --output "$OUT" --arm signed

The exported FP32 ONNX stage accepts one physical stereo hop, the corresponding three estimates, and its three previous states. Initialize the states to zero at stream start and carry every returned state. In a host that uses the independent 128-sample separator, supply the preceding input hop for the physical mixture, including at flush. The graph inventory records the expected shapes and fitted specialist identities. A score on training-corpus transfers measures generalization of the fitted readout to other artists within those corpora.
