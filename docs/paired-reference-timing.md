# Holding reference timing constant

A paired comparison can separate a correction to the training data from a change in artist coverage. The timing adjustment applies only to supervised reference stems. It leaves input samples, live state, model architecture and deployment delay unchanged.

## Evidence for a correction

Use this protocol only with a locally authenticated source and independent full-decode evidence. A length difference alone is insufficient. Compare the stereo mixture with the sum of the four references in disjoint temporal windows. Check whether they agree at zero lag before a timing change and at the recorded sample offset later in the song. Preserve the first and last uncertain positions. Reject any training window, including its warm-up, that overlaps the uncertainty interval.

For every retained offset, independently hash the original slice and the expected slice after correcting all four stems. Both hashes cover all five stereo streams in the native reader order. The mix keeps the original sample positions. Check nominal sample counts in all streams, the per-source digest and every range before loading the corrected excerpts. The training loader reads one slightly longer interval on the original grid, extracts the four reference streams at the verified positions and checks both original and corrected hashes.

Store all evidence, source metadata, names and offsets outside the public checkout. Exercise this path in tests with synthetic samples.

## Two matched conditions

Start with the same three studio checkpoints in both conditions. Build each schedule with `aligned_balance.table_from_reference` and `aligned_balance.corpus`. Supplying an empty additions list preserves the original 32-commercial-artist training schedule. Supplying all 96 additions uses the [wider catalogue](artist-breadth.md). Keep the exact same correction in both. The comparison with the shipped weights tests the effect of reference timing on the original schedule. The difference between the two corrected conditions measures the effect of the wider catalogue, including its changed vocal density.

Use `aligned_balance.config` to supply the stage configuration. Bind the original and preceding control plans, enrollment evidence and timing evidence under `references` and `input_bindings`. Bind `affected_id` to the single approved source. Include the same `repair` evidence for both stages of each trial. Compute `retained` with `retained_indices` on each page so a changed reference also invalidates any transition using it as a donor. The remaining unchanged examples must match the control's existing feature digests before an optimizer can consume the page.

Use the local two-stage procedure from the wider catalogue comparison with `stemgenrt.aligned_balance` for `check`, `fit` and `export`. Check the complete reference evidence during preparation. Training requires explicit authorization and the registered CUDA device. Export only the verified final joint moving average. Evaluate the frozen endpoints with the same disjoint audio, streaming protocol and fixed set of metrics.
