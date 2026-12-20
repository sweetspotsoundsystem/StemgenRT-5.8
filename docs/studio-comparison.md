# Balanced with studio references only

This experiment measures how replacing a subset of the training recordings affects the released Balanced separator. The plug-in and the downloadable weights stay at 0.9.0. This is an experiment in training data, with the architecture, training steps and latency held fixed.

## What starts fresh

Both stages begin with the original frozen 40,000-step Drums, Bass and Vocals specialists. Their training records, including the two Drums resumptions, lead back to random initialization on the same MUSDB18-HQ and MoisesDB training manifest. The first stage creates three fresh attention heads and trains them for 2,240 batches each. The second stage uses only the final joint head's moving average and the original three specialists. It updates all four modules together for 2,240 batches using the existing gradient-balancing objective. Each stage has its own optimizer and recovery records.

The published Balanced graph serves only as a comparison at evaluation time. No earlier attention head, mixed-catalogue checkpoint, preview panel or separated commercial stem is used to train this version.

## Matched schedule

The local plan generator reads the earlier schedule metadata and strips excluded song identities with `studio_schedule.table_from_reference`. A sanitized template contains the studio songs, blocked intervals, batch order, intervention type, donor index and the four-visit repeat pattern. Excluded slots carry no identifiers or audio paths. `studio_balance.corpus` deterministically replaces those slots, balancing appearances and preventing shared artists within each pair and transition. It uses only the 143 eligible studio recordings and excludes previously reserved intervals.

- Of 1,120 slots, 608 retain their source and offset, and 512 receive new studio passages.
- 476 slots retain both their source and any donor. Cache hashes must match the corresponding earlier inputs on those slots, once for attention and four times for joint training.
- The schedule keeps the 4,480 visits, 3,960 distinct passages and original batch order. It changes the number of artists from 70 to 38 and changes how often particular songs appear.

The comparison estimates the effect of this data replacement as a whole. It cannot isolate the effect of imperfect reference stems from the effects of genre, artist diversity or exposure.

## Running with local data

Music, identifying schedules, local absolute paths and parent checkpoints are private inputs. The public tests use invented data. To build a local plan, combine `studio_balance.config(stage, material)` with the matching table keys in `studio_balance.TABLE_KEYS`, the sanitized template, approved manifest and frozen specialists, their hashes, the CUDA runtime, stop files and source inventory. Bind the expected clip hashes for each page under `retained`. The first stage uses a fixed four-shard cache. Only the second stage includes the sixteen visit pages and the newly completed attention seed, bound to its plan, final recovery file and endpoint. Use separate directories named `attention` and `balance`, each with `experiment-plan.json` and a real `records` directory.

```sh
python -m stemgenrt.studio_balance check --plan "$PLAN" --sha256 "$PLAN_SHA256"
python -m stemgenrt.studio_balance fit --plan "$PLAN" --sha256 "$PLAN_SHA256"
```

The fit requires the registered CUDA device and software environment. It keeps atomic checkpoints and verifies deterministic CUDA replays. Use the same plan and recovery directory for an authorized continuation. The final joint graph can be exported from its verified endpoint.

```sh
python -m stemgenrt.studio_balance export --plan "$PLAN" --sha256 "$PLAN_SHA256" \
  --endpoint-sha256 "$ENDPOINT_SHA256" --output "$DESTINATION"
```

## Evaluation

Evaluate the final moving average once against the released Balanced FP32 graph. Stream one stereo input with 128-sample hops at 44.1 kHz. The signal delay remains 128 samples of acquisition plus 127 samples of alignment, or 5.782 ms. Verify equal length, state continuity and flush behavior. Follow the full-song benchmark protocol for the 50 MUSDB18-HQ test songs, including the separate breakdown for tracks previously used in development excerpts. Report the paired change in median museval SDR, the per-stem results and the secondary whole-song waveform SDR. Keep the test results out of model selection.
