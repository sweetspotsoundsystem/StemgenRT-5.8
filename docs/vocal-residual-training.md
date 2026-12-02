# Training Vocals against residual Other

The two recipes train every parameter of the streaming vocal separator from the same midpoint of two independently trained 48,000-update vocal EMAs. Both use fresh Adam, the same 32,768 counter-addressed crops and augmentations, an EMA decay of 0.995 and 2,048 updates. The reference recipe gives ordinary Vocals an SDR coefficient of 0.4. The physical recipe splits it equally between Vocals and Other. It computes Other as the delayed mixture minus the sum of frozen Drums, frozen filtered Bass and the trainable Vocals. The warm-up and final flush align all three outputs with the recorded stem. A crop contributes to Other SDR when the reference has an active, complete stereo window. Both recipes use the same auxiliary supervision.

Supply the release vocal checkpoint, original and repeated 8,000-update continuation checkpoints, and hashes for each. The peer JSON contains the release checkpoint entries under `models`, four sampling checkpoints under `averaging_parents`, `initial_state_sha256`, `child_state_sha256`, and the fitted Bass gate path and digest under `filter`. The trainer verifies both resulting frozen inference states.

```sh
python train_streaming.py --config configs/vocals-residual-physical.json \
  --manifest "$TRAIN" --validation-manifest "$VALID" --output "$PHYSICAL" \
  --checkpoint "$VOCALS" --sha256 "$VOCALS_SHA" --role ema \
  --vocal-midpoint-start "$ORIGINAL" "$ORIGINAL_SHA" "$REPEAT" "$REPEAT_SHA" \
  --vocal-residual-peers "$PEERS"
```

For the matched reference, use `configs/vocals-residual-reference.json`, a separate output directory and omit the peer argument. Recovery uses `--resume CHECKPOINT --sha256 SHA256` in place of the fresh-start checkpoint and midpoint arguments. Keep the same manifests, config and physical peer input. The trainer writes the checkpoint digest and step to `latest-checkpoint.json` after each successful save. The checkpoint stores the full optimizer, EMA, RNG and next sample address. A journal ahead of its last complete checkpoint can be supplied with the standard replay and hash options.

The normal `scripts/export_independent_model.py` command accepts `--vocal-low-rate-repeat ORIGINAL SHA_A REPEAT SHA_B midpoint` and `--vocal-residual-endpoint CHECKPOINT SHA256 ARM` with the matching filtered Bass and released Drums. Choose `physical` or `reference`. The export has a single vocal separator, fifteen streaming states, and the usual delayed physical Other output.

Run `scripts/score_vocal_residual_training.py score` and `report` with `--plan`, `--sha256`, `--output` and `--device`. The study compares both full networks, their midpoint and the release on two artist panels. It reports ordinary Vocals and Other, isolated and quiet cases, absent-source leakage, and boundary and high-frequency errors. The paired objective comparison and the overall quality requirements are recorded separately.
