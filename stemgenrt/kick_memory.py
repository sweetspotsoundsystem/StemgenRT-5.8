"""Fixed, causal Bass/Drums postprocessing for 44.1 kHz, 128-sample streaming estimates."""
import ctypes
from pathlib import Path
import os
import subprocess
import sys

import numpy as np

HOP = 128
WIDTH = 1 + 24 * 5
CATALOGUE = 32
FLOATS = ctypes.POINTER(ctypes.c_float)
BYTES = ctypes.POINTER(ctypes.c_uint8)


def build_library(output, compiler=None):
    """Compile the standalone C++17 processor into a study or application-owned directory."""
    source = Path(__file__).with_suffix(".cpp")
    output = Path(output).resolve()
    if os.name == "nt":
        command = [compiler or "cl", "/nologo", "/std:c++17", "/O2", "/fp:precise", "/LD", str(source), "/link", "/OUT:"+str(output)]
    else:
        mode = "-dynamiclib" if sys.platform == "darwin" else "-shared"
        command = [compiler or os.environ.get("CXX","c++"), "-std=c++17", "-O3", "-ffp-contract=off", "-fPIC", mode, str(source), "-o", str(output)]
    subprocess.run(command, cwd=output.parent, check=True)
    return output


def library(path):
    lib = ctypes.CDLL(str(Path(path).resolve()))
    for name, result, args in (
        ("km_new",ctypes.c_void_p,[FLOATS,ctypes.c_int]),
        ("km_free",None,[ctypes.c_void_p]),
        ("km_banks_only",ctypes.c_void_p,[ctypes.c_void_p]),
        ("km_run",None,[ctypes.c_void_p,FLOATS,FLOATS,ctypes.c_int,FLOATS,BYTES]),
        ("km_examples",ctypes.c_int,[ctypes.c_void_p,FLOATS]),
        ("km_level_gap",ctypes.c_double,[ctypes.c_void_p])):
        fn=getattr(lib,name);fn.restype=result;fn.argtypes=args
    return lib


class KickMemory:
    """One song's causal session. Each output is added to Drums and subtracted from Bass."""
    def __init__(self, lib, donor=None):
        self.lib=lib
        samples=np.empty((0,WIDTH),np.float32) if donor is None else np.ascontiguousarray(donor,dtype=np.float32)
        if (samples.ndim!=2 or samples.shape[1]!=WIDTH or len(samples)>CATALOGUE or
                not np.isfinite(samples).all() or (samples<0).any() or (samples[:,0]<=0).any()):
            raise ValueError("Invalid external kick profiles")
        self.handle=lib.km_new(samples.ctypes.data_as(FLOATS),len(samples))
        if not self.handle:raise MemoryError("Could not allocate kick memory")

    def close(self):
        if getattr(self,"handle",None):
            self.lib.km_free(self.handle);self.handle=None

    def __del__(self):
        self.close()

    def banks_only(self):
        if not self.handle:raise ValueError("Closed kick memory")
        result=object.__new__(KickMemory);result.lib=self.lib;result.handle=self.lib.km_banks_only(self.handle)
        if not result.handle:raise MemoryError("Could not copy the earlier templates")
        return result

    def process(self, drums, bass):
        d,b=(np.ascontiguousarray(v,dtype=np.float32) for v in (drums,bass))
        if not self.handle or d.ndim!=2 or d.shape[0]!=2 or d.shape!=b.shape or d.shape[1]%HOP or not 0<d.shape[1]<=2**28:
            raise ValueError("An open session and two equal, whole-hop stereo estimates are required")
        if not np.isfinite(d).all() or not np.isfinite(b).all():raise ValueError("Nonfinite specialist waveform")
        n=d.shape[1];out=np.empty((2,2,n),np.float32);trace=np.empty(n//HOP,np.uint8)
        self.lib.km_run(self.handle,d.ctypes.data_as(FLOATS),b.ctypes.data_as(FLOATS),n,out.ctypes.data_as(FLOATS),trace.ctypes.data_as(BYTES))
        return out,trace

    def examples(self):
        if not self.handle:raise ValueError("Closed kick memory")
        store=np.empty((CATALOGUE,WIDTH),np.float32)
        return store[:self.lib.km_examples(self.handle,store.ctypes.data_as(FLOATS))].copy()

    @property
    def level_gap_db(self):
        if not self.handle:raise ValueError("Closed kick memory")
        return self.lib.km_level_gap(self.handle)
