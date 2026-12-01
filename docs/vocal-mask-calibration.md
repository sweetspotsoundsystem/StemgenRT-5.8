# Fitting the vocal masks against Vocals and residual Other

Start with the two complete 8,000-update low-rate vocal training endpoints. Train them with `configs/vocals-finetune.json` and `configs/vocals-low-rate-repeat.json` from the same released vocal EMA, as described in [the repeat experiment](vocal-low-rate-repeat.md). The training loader checks the recipe, parent, EMA, buffers and disjoint crop addresses. The new starting network averages the two final EMA parameter sets in FP64 and rounds once to FP32.

The fit learns a complex scale and an additive real mixture coefficient in each of eight frequency bands. For every calibration artist it renders ordinary, quiet-backing, vocal-only and vocal-absent stereo inputs with full history and flush. Each basis waveform is the change produced by one coefficient in the existing streaming vocal network. The training script saves the waveform cross-products and squared errors for each artist. It fits the coefficients with ridge regression, gives each corpus equal weight, and checks isolation and absence limits before sealing the weights. One arm trains against Vocals. In the other arm, half of the ordinary and quiet vocal loss weight goes to the true error in Other. Both use the same fixed Bass and Drums.

Run the following stages in sequence with the registered plan, its SHA-256 digest and a single output directory. The `statistics` stage resumes from completed artist records. The `fit` stage reproduces the coefficients from those records on CPU.

```bash
python scripts/train_vocal_mask_calibration.py statistics --plan "$PLAN" --sha256 "$PLAN_SHA" --output "$OUT" --device cuda
python scripts/train_vocal_mask_calibration.py fit --plan "$PLAN" --sha256 "$PLAN_SHA" --output "$OUT"
python scripts/train_vocal_mask_calibration.py score --plan "$PLAN" --sha256 "$PLAN_SHA" --output "$OUT" --device cuda
python scripts/train_vocal_mask_calibration.py report --plan "$PLAN" --sha256 "$PLAN_SHA" --output "$OUT" --device cuda
```

To export the midpoint, use the standard independent exporter with the filtered Bass peer and `--vocal-low-rate-repeat ORIGINAL SHA_A REPEAT SHA_B midpoint`. To export a fitted network, add `--vocal-mask-calibration WEIGHTS SHA256 joint_fit` or select `vocal_fit` for the matched control. The fit folds into the existing output weights and biases. The resulting graph runs one vocal specialist, uses the existing 15 combined streaming states and reconstructs Other from the delayed physical mixture.
