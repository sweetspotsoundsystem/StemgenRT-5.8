# StemgenRT-5.8

**Balanced is the default separator in 0.9.0.** It takes a single stereo feed
from a mixer and returns Drums, Bass, Vocals and Other. It does not require
individual decks, tempo, track IDs, or a second pass. The matching
[StemgenRT plug-in](https://github.com/sweetspotsoundsystem/stemgen-rt)
routes Other before Vocals and keeps Main as the full delayed input.

At 44.1 kHz one block is 128 samples. The model emits audio aligned 127
samples behind the block input. Together these account for **255 samples,
5.782 ms**. The live native host processes the current block synchronously
and reports 127 samples of plug-in delay compensation. Device and driver
latency are separate. Each live callback has 2.9025 ms to finish.

## Inference

Install with Python 3.12 or newer. The model files are separate from the
Python distributions. The downloader uses a versioned URL and checks the
exact file size and SHA-256. For a local build, place the verified
`balanced.onnx` in `models/` before running the commands.

```sh
python -m pip install -e '.[streaming]'
python scripts/download_streaming_model.py
python examples/separate_streaming.py input.wav output/
```

```python
import numpy as np
from stemgenrt import StreamingSeparator

separator = StreamingSeparator("models/balanced.onnx")
stereo = np.zeros((2, 44100), dtype=np.float32)
stems = separator.separate(stereo)  # [4, 2, 44100], input-aligned
```

For hop-by-hop output, call `process_inline` with stereo float32 blocks of
128 samples. Keep state across songs in a continuous set. See the
[streaming contract](models/README.md) for startup, partial files, reset
and the older aligned-block API. Python inference allocates memory. Use
the [native host](docs/balanced.md) for playback.

## Training, recovery and export

The [training guide](docs/training.md#balancing-music-and-physical-controls)
covers the fitted specialists, output correction, objective weights, data
selection, optimizer, EMA and restart checks. The [release guide](docs/balanced.md)
gives both export commands, verification steps and the publication identifiers.
Training requires an authorized CUDA run, its plan, the source checkpoints
and access to the specified recordings. Downloaded inference models omit
optimizer and recovery state.

## Results and compatibility

On 426 previously used development passages, pooled waveform SDR was
6.328 dB for Balanced and 5.027 dB for the v0.7 release. Some passages
and source controls regressed. See the [model card](MODEL_CARD.md) for
the exact comparison and its limitations. The previous v0.7.0 and local
v0.6.2 graph interfaces remain supported with their own checksums.

## Credits and terms

See the [weights notice](WEIGHTS-LICENSE.md), [benchmark tools](docs/benchmark.md)
and [software citation](CITATION.cff). The manuscript remains unpublished.
The MIT software license credits Phil Wang for the upstream HS-TasNet
implementation. Training data and model weights have separate terms.
