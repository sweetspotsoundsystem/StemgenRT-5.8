# StemgenRT Balanced

Balanced is the default model in version 0.9.0. It takes **one stereo mixer
feed** at 44.1 kHz and produces Drums, Bass, Vocals and Other. A DJ can
lower or mute individual instruments without access to the decks. Main
in the plug-in is the delayed full input. Other carries the residual, so
mistakes in the first three estimates can also be audible there.

The [Balanced weights](WEIGHTS-LICENSE.md) use **CC BY-NC-SA 4.0**.
The original software uses the MIT license.

## Signal timing

Each call receives 128 samples per channel. The deployed graph emits
estimates aligned 127 samples behind the input. Including acquisition
gives 255 samples or **5.782 ms**. A 128-sample callback has 2.9025 ms
to complete. Hardware I/O, the host's own buffering and other plug-ins
can add delay. Use the [interface guide](models/README.md) for the exact
state shapes, streaming lifecycle and earlier graph versions.

## Development results

The following scores pool squared energy across stereo channels, time and
all four reference stems before taking ten times the base-ten logarithm
of the ratio of signal energy to error energy. Larger values mean less
waveform error. These scores use the fitted FP32 models.

| Model | 426 passages | 230 with all four stems active | 12 continuous minutes |
| --- | ---: | ---: | ---: |
| Independent v0.7 | 5.027 dB | 5.285 dB | 5.059 dB |
| Starting attention model | 5.426 dB | 5.738 dB | 5.383 dB |
| Balanced | **6.328 dB** | **6.118 dB** | **6.375 dB** |

Compared with the starting attention model, 145 of 213 artists improved
on the short passages. The median change was +0.172 dB. All twelve
one-minute intervals improved on the continuous set. The pooled
improvement of +0.992 dB corresponds to 20.42% less squared error.
The twelve-minute per-stem gains were +0.952 dB for Drums, +0.630 dB
for Bass, +0.599 dB for Vocals and +1.623 dB for Other.

These are development comparisons on repeatedly evaluated material.
The 230 passages are a subset of the 426. The continuous set tests
state across transitions and reuses development material. These numbers
cannot be compared directly to the full-song museval scores in the
[previous model card](docs/independent-model-card.md). The candidate
missed some prespecified quality checks on busy passages, individual
sources and isolated controls. It can sound worse on specific cuts,
mutes or solos. An independent holdout and a new blind listening test
remain open.

## How it was trained

The model updates three specialist networks and a joint output correction.
The training objective balances gradients from ordinary music and
interventions such as muting or exposing individual sources. The final
stage used 2,240 GPU optimizer updates on 175 scheduled source recordings
from 70 artists. The source schedule included 108 MoisesDB examples,
35 MUSDB18-HQ examples and 32 commercial training recordings. These
counts describe the final schedule only. The parent specialists and
intermediate training stages used their own inventories.

See the [training and recovery guide](docs/training.md#balancing-music-and-physical-controls),
[export identities](docs/balanced.md) and [weights notice](WEIGHTS-LICENSE.md).
The original recordings, local plans, optimizer states and recovery
checkpoints are excluded from the source distributions.

Dataset credits include Z. Rafii et al., [MUSDB18-HQ](https://zenodo.org/records/3338373)
(2019) and I. Pereira, F. Araújo, F. Korzeniowski and R. Vogl,
[MoisesDB](https://arxiv.org/abs/2307.15913) (2023).

## Runtime limits

The single-file ONNX model uses FP32. The Windows native runtime packs
selected matrices to binary16 and keeps arithmetic and state in FP32.
The packed version changed pooled waveform SDR by −0.000067 dB compared
with the FP32 native reference on 52 transitions. The plug-in applies
a linked confidence envelope to the three retained stems and rebuilds
Other from Main. Timing is specific to a CPU, build, host and buffer
configuration. A standalone measurement cannot establish device or DAW
performance. Test on the intended hardware before a live set.
