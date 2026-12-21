from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest
import torch

from stemgenrt import bounded_residual_vocals as bounds, conditioned_callback_evaluation as callback
from stemgenrt import native_vocal_workers as host, parallel_residual_vocals as model, vocal_correction_shrinkage as shrink


def test_native_projection_matches_float32_bounds_and_post_gain(tmp_path):
    compiler=shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler required for the native projection fixture")
    header=Path(__file__).resolve().parents[1]/"examples/native_independent"
    source=tmp_path/"compare.cpp"
    source.write_text("""
#include "vocal_projection.h"
#include <fstream>
int main(int argc,char** argv) {
  std::ifstream in(argv[1],std::ios::binary);
  std::ofstream out(argv[2],std::ios::binary);
  residual_vocal::StereoHop m{},v{},d{};
  int valid=0;
  while(in.read(reinterpret_cast<char*>(&valid),sizeof(valid))) {
    for(auto* wave:{&m,&v,&d}) if(!in.read(reinterpret_cast<char*>(wave->data()),sizeof(m))) return 2;
    auto y=residual_vocal::corrected(m,v,d.data(),valid);
    out.write(reinterpret_cast<char*>(y.data()),sizeof(y));
  }
  return out.good()?0:3;
}
""")
    binary=tmp_path/"compare"
    subprocess.run([compiler,"-O2","-std=c++17","-ffp-contract=off","-I"+str(header),str(source),"-o",str(binary)],check=True)
    g=torch.Generator().manual_seed(222)
    cases=[]
    for n in (1,19,127,128):
        base=torch.randn(1,2,128,generator=g)*.2
        other=torch.randn(1,2,128,generator=g)*.13
        shift=torch.randn(1,2,128,generator=g)*.3
        for mix,voice,delta in ((base,other,shift),(base,base,shift),(base,base*0,shift),(base,base*.4,base*3),
                                (base*0,other,shift),(base,other,shift*0),(base,base+1e-7*other,shift)):
            cases.append((n,mix,voice,delta))
    inputs=tmp_path/"in.bin";outputs=tmp_path/"out.bin"
    with inputs.open("wb") as f:
        for n,*waves in cases:
            np.asarray(n,dtype=np.int32).tofile(f)
            for x in waves:x.numpy().tofile(f)
    subprocess.run([str(binary),str(inputs),str(outputs)],check=True)
    actual=torch.from_numpy(np.fromfile(outputs,dtype=np.float32).reshape(len(cases),1,2,128))
    k=torch.full((3,),.75,dtype=torch.float64)
    for i,(n,m,v,delta) in enumerate(cases):
        m,v,delta=(x[...,:n] for x in (m,v,delta))
        frac,_=shrink.activity(m,v,torch.zeros((1,2,15),dtype=torch.float64))
        expected=model.correction(m,v,delta,frac,k)
        torch.testing.assert_close(actual[i,...,:n],expected,rtol=2e-5,atol=2e-6)
        bounds.bound_ratios(m,v,actual[i,...,:n])
        assert not torch.count_nonzero(actual[i,...,n:])


def test_native_vocal_timing_covers_every_registered_callback_width():
    expected={(mode,width) for mode in host.MODES for width in callback.WIDTHS}
    assert all(set(callback.order(i,host.MODES))==expected for i in range(callback.ROUNDS))
    assert host.DELAYS=={"vocal_serial":3,"vocal_parallel":2,"vocal_pipeline":3}
