"""Exercise the C++ queue using synthetic stereo decks and scheduled data gaps."""
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest


SOURCE = r"""#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

#include "stemgenrt/prepared_mixer.h"

template <typename T>
void read_value(T& value) {
  if (std::fread(&value, sizeof(value), 1, stdin) != 1) std::abort();
}

template <typename T>
void write_value(const T& value) {
  if (std::fwrite(&value, sizeof(value), 1, stdout) != 1) std::abort();
}

template <int D>
void simulate(std::int32_t ticks) {
  using Mixer = stemgenrt::prepared::Mixer<D>;
  auto mixer = std::make_unique<Mixer>();
  typename Mixer::Block block{};
  typename Mixer::Stereo out{};
  typename Mixer::Rates rates{};
  typename Mixer::Gains gains{};
  static_assert(sizeof(int) == 4);
  assert(!mixer->publish(2, 0, block));
  assert(!mixer->publish(0, 1, block));
  block.fill(-8.0f);
  for (int k = 0; k < D; ++k) {
    assert(mixer->publish(0, k, block));
    assert(!mixer->publish(0, k, block));
  }
  assert(!mixer->publish(0, D, block));
  for (int invalid : {-1, 63, 193, 2000000000}) {
    out.fill(1.0f);
    assert(!mixer->mix({128, invalid}, gains, out).valid);
    for (float v : out) assert(v == 0.0f);
    assert(!mixer->accepts(0, D));
  }
  for (int n = 0; n < 8; ++n) {
    auto status = mixer->mix({128, 128}, gains, out);
    assert(status.valid && (status.missing & 2));
  }
  mixer->clear();
  assert(mixer->accepts(0, 0) && mixer->accepts(1, 0));
  std::array<std::uint64_t, 2> count{};
  for (int t = 0; t < ticks; ++t) {
    std::array<std::uint64_t, 2> ready{};
    read_value(ready);
    read_value(rates);
    read_value(gains);
    for (int d = 0; d < 2; ++d) {
      while (count[d] < ready[d]) {
        read_value(block);
        assert(mixer->accepts(d, count[d]));
        assert(mixer->publish(d, count[d], block));
        ++count[d];
      }
    }
    auto status = mixer->mix(rates, gains, out);
    assert(status.valid && status.published == ready);
    write_value(static_cast<std::uint32_t>(status.missing));
    write_value(out);
  }
}

int main() {
#ifdef _WIN32
  _setmode(_fileno(stdin), _O_BINARY);
  _setmode(_fileno(stdout), _O_BINARY);
#endif
  std::int32_t depth, ticks;
  read_value(depth);
  read_value(ticks);
  if (depth == 2) simulate<2>(ticks);
  else if (depth == 3) simulate<3>(ticks);
  else if (depth == 8) simulate<8>(ticks);
  else return 1;
  return std::fgetc(stdin) == EOF ? 0 : 2;
}
"""


def compile_mixer(directory):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("Install a C++17 compiler for the prepared mixer checks")
    root = Path(__file__).resolve().parents[1]
    source = directory/"simulate.cpp"
    source.write_text(SOURCE)
    exe = directory/("simulate.exe" if os.name == "nt" else "simulate")
    subprocess.run([compiler, "-std=c++17", "-O3", "-ffp-contract=off", "-Wall", "-Wextra",
                    "-I", root, source, "-o", exe], check=True, env=dict(os.environ, TMPDIR=str(directory)))
    return exe


def play_mixer(exe, depth, ready, speed, gain, tracks):
    ticks = len(ready)
    assert ready.shape == speed.shape == (ticks,2)
    assert gain.shape == (ticks,2,4,128)
    assert all(array.shape[1:] == (4,2,512) for array in tracks)
    data = bytearray(np.array([depth,ticks],dtype=np.int32).tobytes())
    previous = [0,0]
    for t in range(ticks):
        data.extend(ready[t].astype(np.uint64).tobytes())
        data.extend(speed[t].astype(np.int32).tobytes())
        data.extend(gain[t].astype(np.float32).tobytes())
        for d in range(2):
            assert previous[d] <= ready[t,d] <= len(tracks[d])
            data.extend(tracks[d][previous[d]:ready[t,d]].astype(np.float32).tobytes())
            previous[d] = int(ready[t,d])
    raw = subprocess.run([exe], input=data, stdout=subprocess.PIPE, timeout=30, check=True).stdout
    assert len(raw) == ticks*257*4
    rows = np.frombuffer(raw, dtype=np.uint32).reshape(ticks,257)
    return rows[:,0], rows[:,1:].view(np.float32).reshape(ticks,2,128)


@pytest.mark.parametrize("depth", [2,3,8])
def test_prepared_mixer_turnover_and_gaps(depth,tmp_path):
    exe = compile_mixer(tmp_path)
    rng = np.random.default_rng(1994+depth)
    n = 145
    speeds = rng.integers(64,193,(n,2),dtype=np.int32)
    speeds[:10] = [128,128]
    speeds[10:18] = [64,192]
    position = np.vstack([np.zeros(2,np.int64),speeds.cumsum(0)[:-1]])
    points = position[:,:,None]+speeds[:,:,None].astype(np.float64)*np.arange(128)/128.
    sample = points.astype(np.int64)
    fraction = (points-sample).astype(np.float32)
    available = position//512+depth
    feeds = available.copy()
    feeds[0] = 0
    feeds[26:64,0] = feeds[25,0]
    feeds[49:98,1] = feeds[48,1]
    feeds[84:113,0] = feeds[83,0]
    feeds[131:] = feeds[130]
    # Ensure integer reads with a missing adjacent guard sample also underrun.
    feeds[1:4] = 1
    assert (feeds[1:] >= feeds[:-1]).all()
    assert (feeds<=available).all()
    absent = sample[:,:,-1]+1>=feeds*512
    mask = absent[:,0]+2*absent[:,1]
    assert set(mask)=={0,1,2,3}
    assert mask[0]==mask[3]==3 and mask[1]==mask[2]==0 and mask[4]==0
    tracks = [rng.normal(size=(count,4,2,512)).astype("f") for count in available[-1]]
    gains = rng.random((n,2,4,128),dtype=np.float32)
    gates,actual = play_mixer(exe,depth,feeds,speeds,gains,tracks)
    np.testing.assert_array_equal(gates,mask)
    answer = np.zeros((n,2,128),np.float32)
    for d,track in enumerate(tracks):
        x = track.transpose(1,2,0,3).reshape(4,2,-1)
        valid = ~absent[:,d]
        for k in range(4):
            left = np.take(x[k],sample[valid,d],axis=1).transpose(1,0,2)
            right = np.take(x[k],sample[valid,d]+1,axis=1).transpose(1,0,2)
            y = left+(right-left)*fraction[valid,d,None]
            answer[valid] += y*gains[valid,d,k,None]
    np.testing.assert_array_equal(answer,actual)
