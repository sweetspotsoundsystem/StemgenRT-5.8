# Repeating low-rate vocal training

The default 8,000-update vocal continuation uses the released 40,000-update vocal EMA as its starting point. An independent repeat uses the same 3e-5 initial learning rate, 0.995 EMA decay, minibatch size of 16, objectives, augmentations and source sampling. The two runs address disjoint crop ranges. The original begins at 8,640,000. The new recipe begins at 9,000,000. Both start fresh Adam and EMA states.

Train the repeat with the standard `train_streaming.py` interface using `configs/vocals-low-rate-repeat.json`, the original training and validation manifests, and the released vocal EMA as the initial checkpoint. Regular and interrupted checkpoints include raw parameters, EMA, Adam, RNG, configuration and absolute sample address. Resume with the saved checksum and the same configuration. The final EMA at update 8,000 is the sole evaluation endpoint.

The scorer authenticates the completed vocal continuations, preserves the filtered Bass and released Drums, and reconstructs Other from the physical mixture. The replication panel keeps the earlier comparison coordinates. The primary panel uses new crops and different artists. Run `scripts/score_vocal_low_rate_repeat.py score` and `report` with the plan, its SHA-256 hash, the experiment output directory and the scoring device. The report can summarize existing CUDA measurements on a CPU machine.

The independent model exporter accepts `--vocal-low-rate-repeat ORIGINAL ORIGINAL_SHA256 REPEAT REPEAT_SHA256 ARM` with the starting vocal checkpoint. Select `original` or `repeat` after preparing the registered filtered Bass. Each deployed model runs one vocal specialist and the existing filtered Bass with its original sample alignment.
