# Testing commercial artist coverage at fixed training cost

This comparison keeps the released Balanced architecture and the same specialist checkpoints. It tests whether a wider commercial training catalogue helps a streaming separator process one stereo signal from a DJ mixer.

## What changes

The commercial quota stays at 512 of the 1,120 training slots. The original 32 artists each retain four of their 16 slots. Another 96 artists each receive four slots. Each of the 128 commercial artists contributes one solo, one absence, one cut and one crossfade across the four shards. Every training pair and its transition donor must involve three different artists.

The 608 studio slots still use the same MUSDB18-HQ and MoisesDB waveforms at the same offsets. An unchanged anchor can have a different transition donor. We compare hashes of all 613 inputs for which the complete example stays fixed, once for attention and on each of the four joint training visits. Both schedules contain 4,480 visits, including 3,960 distinct passages.

The additional recordings have less frequent vocals than the original vocal-heavy group. The study tests a change in repertoire, vocal activity and repetition together. Teacher-separated references can share systematic errors. Preserve an independent check against original studio stems.

## Local inputs and verification

Keep recordings, identities, selection tables, reference hashes, caches, checkpoints and experiment plans private. The repository tests use synthetic examples.

1. Start with the existing private training inventory and its exclusion registry. Include all development and evaluation partitions. Supply the earlier training plan, the Balanced control plan and its feature receipts.
2. Use the original scan of vocal activity at −30 dB. Among technically eligible recordings outside the original shortlist, consider the range from 15% inclusive to 50% exclusive. Use `artist_catalogue.rank` for descending activity with deterministic ties. For each recording use `exclusion`, `verify_audio` and `reserve` in order. Register the file hash and mixture fingerprint after accepting each artist. Check aliases, title, ISRC, previous artist credits and previous audio. Stop at 96 eligible additions.
3. Require five stereo ALAC streams at 44.1 kHz with at least two minutes of audio. Use the original mixture at native level. Authenticate every selected cut against its full decode. Use `artist_schedule.table_from_reference` and `artist_balance.corpus` to build the two-stage schedule. Attach the local references and the selected cut hashes in `audio`. A disposable local `commercial-cuts` cache is optional. Its entries must reproduce all ten channels bit for bit.
4. Use `artist_balance.config` and the common fields in `studio_balance` to register each stage. Include the three parents, the studio manifest and all three private references in `input_bindings`. Register the CUDA runtime, source hashes, stop files, provenance, fixed evaluation protocol and retained feature digests. The second plan must bind the first plan, its endpoint and its recovery file. Only the joint stage contains `visits`. The optional cache directory and audio proofs must match across stages.

Use distinct `attention` and `balance` directories with a private `experiment-plan.json` and a real `records` subdirectory. Check each plan before requesting a fit.

```sh
python -m stemgenrt.artist_balance check --plan "$PLAN" --sha256 "$PLAN_SHA256"
```

After explicit training authorization, fit the current stage on its registered CUDA device. Preserve its recovery directory after an interruption. Use the original plan and digest for any authorized continuation.

```sh
python -m stemgenrt.artist_balance fit --plan "$PLAN" --sha256 "$PLAN_SHA256"
```

The first stage trains fresh attention heads for 2,240 updates in each of three arms. The joint stage starts from the new joint head and takes 2,240 updates to the specialists and final head. The seed, objective, batch order, optimizer, learning rates, replay checks and final moving average follow the studio comparison. Export the fixed final joint checkpoint.

```sh
python -m stemgenrt.artist_balance export --plan "$PLAN" --sha256 "$PLAN_SHA256" \
  --endpoint-sha256 "$ENDPOINT_SHA256" --output "$DESTINATION"
```

## Evaluate the final checkpoint

Compare the exported graph to the shipped Balanced graph. Use the same single stereo input with 128-sample hops and 127 samples of embedded alignment. The combined delay is 255 samples, or 5.782 ms at 44.1 kHz. Measure processing deadlines separately.

Keep state across changes on the registered 720-second development mix. Report four-stem pooled waveform error for all seconds and separately for ordinary music, the five crossfades, the six cuts and the recovery after each cut. Check agreement with the same reference and mix hashes. Report paired median museval SDR and whole-song waveform SDR over all 50 MUSDB18-HQ test songs, including the group without prior development excerpts. Exclude these measurements from checkpoint selection.
