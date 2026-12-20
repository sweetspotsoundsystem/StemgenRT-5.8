"""Compare the allocation-free file correction to PyTorch on synthetic blocks."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess

import numpy as np
import pytest
import torch

from stemgenrt import guarded_remix as model, prepared_transfer_export as export


def make_net(active=True):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(8741)
        net = model.GuardedRemix("joint").eval().requires_grad_(False)
        if active:
            net.layers[-1].weight.normal_(std=.055)
        return net


def test_native_layout_and_identity(tmp_path):
    net = make_net()
    data, info = export.export_bytes(net)
    assert len(data) == info["bytes"] == 89328
    assert data.startswith(b"SGRT-PROTECTED1\n")
    assert hashlib.sha256(data).hexdigest() == info["sha256"]
    assert info["file_only"] and not info["real_time_qualified"]
    assert info["input_samples"] == 3712 and info["delay"] == 3072
    assert info["sample_rate"] == 44100 and info["step"] == 512
    assert info["shapes"] == [list(t) for t in model.SHAPES]
    assert info["first_stage"] == export.saved.RELEASE and json.dumps(info)
    assert net.layers[0].weight[8, 3].item() == np.frombuffer(data, "<f4", offset=16)[3*32+8]
    destination = tmp_path/"outputs"/"protected.bin"
    assert export.export(net, destination) == info and destination.read_bytes() == data
    with pytest.raises(FileExistsError):
        export.export(net, destination)
    assert destination.read_bytes() == data


@pytest.mark.parametrize("arm", ["local", "solo"])
def test_reject_different_projections(arm):
    with pytest.raises(ValueError):
        export.export_bytes(model.GuardedRemix(arm))


@pytest.mark.parametrize("field", ["layer", "window", "taper", "coordinates", "type"])
def test_reject_corrupt_file_weights(field):
    net = make_net()
    if field == "type":
        net.double()
    elif field == "layer":
        net.layers[1].weight[0, 0] = float("nan")
    else:
        getattr(net, field).flatten()[1] += .5
    with pytest.raises(ValueError):
        export.export_bytes(net)


CPP = r"""
#include "prepared_transfer.h"
#include <fstream>
#include <memory>
using Deck = stemgenrt::prepared::Transfer;

int main(int argc, char** argv) {
  if (argc != 4) return 1;
  std::ifstream file(argv[1], std::ios::binary);
  std::ifstream cases(argv[2], std::ios::binary);
  std::ofstream report(argv[3], std::ios::binary);
  try {
    const auto values = Deck::read(file);
    auto deck = std::make_unique<Deck>(values);
    auto backup = std::make_unique<Deck::State>();
    auto after = std::make_unique<Deck::State>();
    std::array<float, Deck::inputs> dry;
    std::array<float, Deck::outputs> stems, out, check;
    for (int block = 0; block < 20; ++block) {
      if (!cases.read(reinterpret_cast<char*>(dry.data()), sizeof(dry))) return 2;
      if (!cases.read(reinterpret_cast<char*>(stems.data()), sizeof(stems))) return 3;
      *backup = deck->state();
      deck->process(dry.data(), stems.data(), out.data());
      *after = deck->state();
      deck->clear();
      if (!deck->restore(*backup)) return 4;
      deck->process(dry.data(), stems.data(), check.data());
      if (check != out || *after != deck->state()) return 5;
      (*backup)[510] = std::numeric_limits<float>::infinity();
      if (deck->restore(*backup) || *after != deck->state()) return 6;
      if (!report.write(reinterpret_cast<const char*>(out.data()), sizeof(out))) return 7;
      if (!report.write(reinterpret_cast<const char*>(after->data()), Deck::state_size * sizeof(float))) return 8;
    }
    return 0;
  } catch (const std::exception&) {
    return 9;
  }
}
"""


def test_native_cpp_restarts_and_state(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("Install a C++17 compiler for the native comparison")
    root = Path(export.__file__).resolve().parent
    source = tmp_path/"compare.cpp"
    source.write_text(CPP)
    exe = tmp_path/("check.exe" if os.name == "nt" else "check")
    subprocess.run([compiler, "-std=c++17", "-O3", "-ffp-contract=off", "-I", root, source, "-o", exe],
                   check=True, env=dict(os.environ, TMPDIR=str(tmp_path)))
    sequence, blob, output = (tmp_path/(name+".bin") for name in ("sequence", "model", "output"))
    command = [exe, blob, sequence, output]
    gen = torch.Generator().manual_seed(7400)
    streams = torch.randn(20, 4, 2, 512, generator=gen)*.05
    streams[3] = 0.
    streams[7, 1] = 0.
    streams[9, 1] = streams[9, 0]
    streams[9, 2:] = 0.
    streams[13, :, 1] = streams[13, :, 0]
    streams[15] *= 1.e-6
    x, d, b, v = streams.unbind(1)
    stems = torch.stack((d, b, v, x-((d+b)+v)), dim=1)
    with sequence.open("wb") as stream:
        for dry, original in zip(x, stems, strict=True):
            stream.write(dry.numpy().astype("<f4").tobytes())
            stream.write(original.numpy().astype("<f4").tobytes())
    for active in (False, True):
        net = make_net(active)
        data, _ = export.export_bytes(net)
        blob.write_bytes(data)
        subprocess.run(command, check=True)
        rows = np.fromfile(output, dtype="<f4").reshape(20, 4096+135177)
        state = net.initial(1)
        changed = False
        for i, row in enumerate(rows):
            prediction, state = net.render(x[i:i+1], stems[i:i+1], state)
            expected = torch.cat([v.flatten() for v in (prediction, *state)]).numpy()
            np.testing.assert_allclose(row, expected, rtol=2.e-4, atol=2.e-5)
            y = row[:4096].reshape(4, 2, 512)
            if i < 6:
                assert not np.any(y)
                continue
            dry = x[i-6].numpy()
            baseline = stems[i-6].numpy()
            np.testing.assert_array_equal(y[3], dry-((y[0]+y[1])+y[2]))
            for anchor in (0., dry.astype("d")):
                old = ((baseline[:3].astype("d")-anchor)**2).sum((1, 2))
                actual = ((y[:3].astype("d")-anchor)**2).sum((1, 2))
                assert np.all(actual <= old * 10.**(.0051/10.))
            changed |= not np.array_equal(y, baseline)
        assert changed == active
    for bad in (data[1:], data+b"0", b"?" + data[1:], data[:-4], data[:16]+np.float32(np.nan).tobytes()+data[20:]):
        blob.write_bytes(bad)
        assert subprocess.run(command, check=False).returncode == 9
