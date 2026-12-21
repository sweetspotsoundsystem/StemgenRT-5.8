"""Check the native live path against one-hop playback with the original workers."""
from pathlib import Path
import hashlib
import os
import shutil
import subprocess

import numpy as np
import pytest
import torch

from stemgenrt import band_state_remix as link, band_state_remix_export as export
from stemgenrt.specialist import SpecialistSeparator
from stemgenrt.banded import BandSeparator


CPP = r"""
#include "band_state_transfer.h"
#include <fstream>
#include <iostream>
#include <memory>

int main(int argc, char** argv) {
  using T = stemgenrt::band_state::Transfer;
  static_assert(T::state_size == 6656 && T::parameter_count == 35736);
  static_assert(T::step == 128 && T::added_delay == 0);
  static_assert(T::inline_alignment == 127 && T::inline_delay == 255);
  if (argc != 4) return 10;
  try {
    std::ifstream weights(argv[1], std::ios::binary), input(argv[2], std::ios::binary);
    auto net = std::make_unique<T>(T::read(weights));
    std::ofstream out(argv[3], std::ios::binary);
    constexpr int m = T::inputs;
    std::array<float,9*m+2*5744> in{};
    std::array<float,T::outputs> y{}, second{};
    T::State zero{};
    if (net->state() != zero) return 11;
    while (input.peek() != std::char_traits<char>::eof()) {
      if (!input.read(reinterpret_cast<char*>(in.data()),sizeof(in))) return 12;
      const float* v = in.data();
      const float* prev = v+9*m;
      const float* next = prev+5744;
      T::Triplet old_state{prev,prev+192,prev+352};
      T::Triplet new_state{next,next+192,next+352};
        T::Triplet local_state{next+544,next+2464,next+3824};
      auto call = [&](float* result) {
        net->process_reference(v, v+m, {v+2*m,v+3*m,v+4*m}, {v+5*m,v+6*m,v+7*m}, old_state, new_state, local_state, result);
      };
      const auto before = net->state();
      call(y.data());
      auto saved = net->state();
      out.write(reinterpret_cast<const char*>(y.data()),sizeof(y));
      out.write(reinterpret_cast<const char*>(saved.data()),sizeof(saved));
      net->clear();
      if (net->state() != zero || !net->restore(before)) return 13;
      call(second.data());
      if (net->state() != saved || y != second) return 14;
      T::emit_inline(v+m,{v+5*m,v+6*m,v+7*m},v+8*m,second.data());
      if (net->state() != saved || !net->restore(before)) return 17;
      net->process_inline(v, v+m, {v+2*m,v+3*m,v+4*m}, {v+5*m,v+6*m,v+7*m}, v+8*m,
                          old_state, new_state, local_state, y.data());
      if (net->state() != saved || y != second) return 18;
      out.write(reinterpret_cast<const char*>(second.data()),sizeof(second));
      saved[31] = std::numeric_limits<float>::infinity();
      if (net->restore(saved)) return 15;
    }
    return out.good() ? 0 : 16;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 9;
  }
}
"""


@pytest.fixture(scope="module")
def peers():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(9638)
        items = {k:SpecialistSeparator(source=k).eval() for k in ("drums","bass")}
        items["vocals"] = BandSeparator().eval()
        return {k:m.requires_grad_(False) for k,m in items.items()}


def make_model(peers,arm,neutral=False):
    with torch.random.fork_rng(devices=[]),torch.no_grad():
        torch.manual_seed(912)
        net = link.BandStateRemix(arm)
        if not neutral:
            net.layers[-1].weight.normal_(std=.08)
            net.projection[-1].weight.normal_(std=.035)
            for layer in net.local:
                layer.weight.normal_(std=.037)
        return link.StreamingRemix(peers,net)


@pytest.fixture(scope="module")
def compiled(tmp_path_factory):
    cxx = shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        pytest.skip("A C++17 compiler is needed for the native playback test")
    folder = tmp_path_factory.mktemp("live_native")
    src = folder/"live.cpp"
    src.write_text(CPP)
    exe = folder/("live.exe" if os.name=="nt" else "live")
    subprocess.run([cxx,"-std=c++17","-O3","-ffp-contract=off","-I",Path(export.__file__).parent,
                    src,"-o",exe],check=True,env=dict(os.environ,TMPDIR=str(folder)))
    return exe


@pytest.mark.parametrize("arm",link.ARMS)
@pytest.mark.parametrize("neutral",[False,True])
@torch.no_grad()
def test_cpp_from_existing_worker_states(arm,neutral,peers,tmp_path,compiled):
    model = make_model(peers,arm,neutral)
    path,audio,output = [tmp_path/f for f in ("live.bin","input.f32","out.f32")]
    meta = export.export_native(model,path)
    assert not meta["native_host_qualified"] and meta["architecture"]["added_buffer_samples"]==0
    assert meta["workers"].keys()==peers.keys()
    assert meta["last_local_indices"]==[1,6,10] and meta["local_layer"]==-1
    assert meta["local_bands"]==[20,17,20] and meta["local_widths"]==[96,80,96]
    assert meta["local_current_only"] and meta["previous_and_current"]
    assert meta["sha256"]==hashlib.sha256(path.read_bytes()).hexdigest()
    assert meta["bytes"]==len(export.TAG)+4*export.COUNT
    assert path.read_bytes()==export.native_bytes(model)[0]
    with pytest.raises(FileExistsError):
        export.export_native(model,path)
    inputs = torch.randn(43,1,2,128,generator=torch.Generator().manual_seed(680))*.04
    inputs[0].zero_()
    inputs[4:6].zero_()
    inputs[8,0,:,127] = .7
    inputs[11:22,0,1] = -inputs[11:22,0,0]
    inputs[25:40,0,1] = inputs[25:40,0,0]
    inputs[-1].zero_()
    state = model.initial_state(1)
    info = meta["inline"]
    assert info["state_indices"]==[3,4,8,12] and info["alignment_samples"]==127
    assert info["required_function"]=="process_inline" and meta["architecture"]["graph_alignment_samples"]==127
    assert info["signal_delay_samples"]==255 and info["signal_delay_samples"]*1000/info["sample_rate"]<5.8
    truth,history,early = [],[],[]
    with audio.open("xb") as f:
        for x in inputs:
            prior = link.last_layer(state)
            summaries,dry,base,nxt = link.original(peers,x,state)
            aligned,next_state = model(x,*state)
            y,state = link.render(peers,model.adapter,x,state)
            assert all(torch.equal(a,b)for a,b in zip(state,next_state,strict=True))
            assert all(torch.equal(a,b) for a,b in zip(nxt,state[:13],strict=True))
            assert torch.equal(summaries[:,0],prior)
            assert torch.equal(summaries[:,1],link.last_layer(nxt))
            if neutral:
                assert torch.equal(y,base[:,:4])
            for v in (dry,x,base[:,:3],*(nxt[i] for i in meta["numerator_tail_indices"]),nxt[4],summaries):
                f.write(v.numpy().tobytes(order="C"))
            inline = export.emit_inline(y,x,state)
            assert torch.equal(inline,aligned)
            assert torch.equal(export.emit_inline(y,x,state[:13]),inline)
            if early:
                assert torch.equal(early[-1][...,-1],y[...,0])
            assert torch.equal(inline[...,:-1],y[...,1:])
            early.append(inline)
            truth.append(y.reshape(-1))
            history.append(torch.cat([q.flatten() for q in state[13:]]))
    with pytest.raises(ValueError):
        export.emit_inline(y,inputs[0],state[:12])
    with pytest.raises(ValueError):
        export.emit_inline(y,inputs[0][...,:127],state)
    subprocess.run([compiled,path,audio,output],check=True)
    result = np.fromfile(output,dtype="<f4").reshape(len(inputs),1024+6656+1024)
    np.testing.assert_allclose(result[:,:1024],torch.stack(truth).numpy(),atol=2.e-5,rtol=2.e-4)
    np.testing.assert_allclose(result[:,1024:-1024],torch.stack(history).numpy(),atol=2.e-5,rtol=2.e-4)
    shifted = result[:,-1024:].reshape(-1,4,2,128)
    raw = result[:,:1024].reshape(-1,4,2,128)
    np.testing.assert_array_equal(shifted[:-1,...,-1],raw[1:,...,0])
    np.testing.assert_array_equal(shifted[...,:-1],raw[...,1:])
    np.testing.assert_allclose(shifted,torch.cat(early).numpy(),atol=2.e-5,rtol=2.e-4)
    aligned = shifted.transpose(1,2,0,3).reshape(4,2,-1)[:,:,127:-1]
    reference = raw.transpose(1,2,0,3).reshape(4,2,-1)[:,:,128:]
    np.testing.assert_array_equal(aligned,reference)
    if neutral:
        np.testing.assert_array_equal(result[:,:1024],torch.stack(truth).numpy())


@pytest.mark.parametrize("fault",["tag","extra","short","weight","spectral","mode","zero","denominator","taper"])
def test_refuse_bad_blob(fault,peers,compiled,tmp_path):
    file = tmp_path/"net"
    data,_ = export.native_bytes(make_model(peers,"joint"))
    blank = tmp_path/"empty"
    blank.touch()
    file.write_bytes(data)
    subprocess.run([compiled,file,blank,tmp_path/"control"],check=True)
    if fault=="tag":
        data = b"!"+data[1:]
    elif fault=="extra":
        data += b"."
    elif fault=="short":
        data = data[:-1]
    else:
        raw = np.frombuffer(data[len(export.TAG):],dtype="<f4").copy()
        offset = {"weight":319,"spectral":34472,"denominator":-129,"taper":-257,"mode":-1,"zero":-5}
        value = {"weight":float("nan"),"spectral":float("inf"),"denominator":.36,"taper":.1,"mode":.5,"zero":0.}
        raw[offset[fault]] = value[fault]
        data = export.TAG+raw.tobytes()
    file.write_bytes(data)
    assert subprocess.run([compiled,file,blank,tmp_path/"unused"]).returncode==9


def test_refuse_nonstreaming_or_changed_parameters(peers):
    with pytest.raises(ValueError):
        export.native_bytes(link.BandStateRemix("joint"))
    model = make_model(peers,"strict")
    model.adapter.edges[0] = 1.
    with pytest.raises(ValueError):
        export.check_inline(model)
    model.adapter.edges[0] = 0.
    model.adapter.layers[0].weight[0,0] = float("inf")
    with pytest.raises(ValueError):
        export.native_bytes(model)
