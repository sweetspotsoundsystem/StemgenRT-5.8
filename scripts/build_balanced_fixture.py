"""Render the current model's independent PyTorch reference from its fitted EMA."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
import torch

from stemgenrt import stem_balance_export
from stemgenrt._export.helpers import model_state_sha256

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inputs():
    """Reuse only the synthetic inputs so both releases see the same signals."""
    old = ROOT / "tests/fixtures/independent-pytorch.bin"
    description = json.loads(old.with_suffix(".json").read_text())
    if digest(old) != description["fixture_sha256"]:
        raise ValueError("Reference inputs changed")
    with old.open("rb") as stream:
        if stream.read(8) != b"SGRTG001":
            raise ValueError("Unexpected waveform format")
        count, = struct.unpack("<I", stream.read(4))
        for _ in range(count):
            size, = struct.unpack("<I", stream.read(4))
            yield np.frombuffer(stream.read(size * 8), dtype="<f4").reshape(2, size).copy()
            stream.seek(size * 32, 1)  # skip all old estimates


@torch.inference_mode()
def render(model, audio):
    length = audio.shape[-1]
    padded = np.pad(audio, ((0, 0), (0, -length % 128 + 128)))
    state = model.initial_state(1)
    outputs = []
    for chunk in torch.from_numpy(padded).unsqueeze(0).split(128, dim=-1):
        wave, state = model.process_inline(chunk.contiguous(), *state)
        if not torch.isfinite(wave).all():
            raise ValueError("Non-finite reference waveform")
        outputs.append(wave[0])
    wave = torch.cat(outputs, dim=-1)[..., 127:127 + length]
    torch.testing.assert_close(wave.sum(0), torch.from_numpy(audio), rtol=0., atol=1e-6)
    return wave.numpy().astype("<f4", copy=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--endpoint-sha256", required=True)
    parser.add_argument("--destination", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    records = args.plan.resolve().parent / "records"
    if digest(args.plan) != args.sha256 or digest(records / "endpoint.json") != args.endpoint_sha256:
        raise ValueError("Unexpected training plan or checkpoint endpoint")
    model = stem_balance_export.load_fitted(json.loads(args.plan.read_bytes()), records, args.sha256, "balance")
    current = json.loads((ROOT / "stemgenrt/streaming_models.json").read_text())["current"]
    if (model.training or model.graph_alignment_samples != 127 or model.algorithmic_latency_samples != 255
            or model_state_sha256(model) != current["model_state_sha256"]):
        raise ValueError("Unexpected model state or geometry")
    cases = list(inputs())
    data = bytearray(b"SGRTG001" + struct.pack("<I", len(cases)))
    for x in cases:
        data.extend(struct.pack("<I", x.shape[-1]))
        data.extend(x.tobytes())
        data.extend(render(model, x).tobytes())
    meta = dict(format="SGRTG001", frames=[x.shape[-1] for x in cases],
                fixture_sha256=hashlib.sha256(data).hexdigest(), generator_sha256=digest(Path(__file__)),
                deployment_graph_sha256=current["sha256"], model_state_sha256=current["model_state_sha256"],
                alignment=127, sample_rate=44100, hop=128, sources=["drums", "bass", "vocals", "other"],
                plan_sha256=args.sha256, endpoint_sha256=args.endpoint_sha256, pytorch=str(torch.__version__))
    args.destination.mkdir(parents=True, exist_ok=True)
    target = args.destination / "balanced-pytorch.bin"
    with target.open("xb") as stream:
        stream.write(data)
    with target.with_suffix(".json").open("x") as stream:
        stream.write(json.dumps(meta, indent=2) + "\n")
    print(meta["fixture_sha256"], meta["frames"])


if __name__ == "__main__":
    main()
