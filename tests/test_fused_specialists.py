"""Verify the full C++ separator, including the spectral and waveform overlap."""
from pathlib import Path
import os
import platform
import shutil
import struct
import subprocess

import numpy as np
import pytest
import torch

from stemgenrt import band_state_remix as band, fused_specialists as native
from stemgenrt.banded import BandSeparator
from stemgenrt.specialist import SpecialistSeparator

HERE = Path(__file__).resolve().parent


def vector_host(portable):
    if os.name == "nt":
        if platform.machine().lower() not in {"amd64", "x86_64"} or not shutil.which("cl"):
            return False
        result = subprocess.check_output([portable, "features"], timeout=15)
        assert result in (b"packed", b"portable")
        return result == b"packed"
    cpu = Path("/proc/cpuinfo")
    if platform.machine().lower() not in {"amd64", "x86_64"} or not cpu.is_file():
        return False
    flags = [set(row.split()) for row in cpu.read_text().splitlines() if row.startswith("flags")]
    return bool(flags) and all({"avx2","f16c","fma"} <= line for line in flags)


def build(tmp, vector, math_library=False):
    if os.name == "nt" and shutil.which("cl"):
        name = "math.exe" if math_library else ("vector.exe" if vector else "portable.exe")
        binary = tmp/name
        flags = ["/nologo", "/std:c++20", "/EHsc", "/O2", "/fp:precise",
                 "/permissive-", "/utf-8", "/MT"]
        if vector:
            flags.append("/arch:AVX2")
        if math_library:
            flags.append("/DSTEMGENRT_MSVC_MATH")
        subprocess.run(["cl", *flags, "/I"+str(Path(native.__file__).parent),
                        str(HERE/"fused_chain_probe.cpp"), "/Fe"+str(binary)],
                       check=True, cwd=tmp,
                       env={**os.environ, "TMP":str(tmp), "TEMP":str(tmp),
                            "CL":"", "_CL_":"", "LINK":"", "_LINK_":""})
        return binary
    compiler = shutil.which("c++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("A C++20 compiler is needed for the native worker tests")
    suffix = ".exe" if os.name == "nt" else ""
    binary = tmp/(("vector" if vector else "portable")+suffix)
    flags = ["-std=c++20","-pthread","-O3","-Wall","-Wextra","-Werror",
             "-fno-fast-math","-ffp-contract=off"]
    if vector:
        flags += ["-mavx2","-mf16c","-mfma"]
    subprocess.run([compiler, *flags, "-I", str(Path(native.__file__).parent),
                    HERE/"fused_chain_probe.cpp", "-o", binary],
                   env={**os.environ, "TMPDIR":str(tmp)}, check=True)
    return binary


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    root = tmp_path_factory.mktemp("fused")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(94012)
        workers = {name:SpecialistSeparator(source=name) for name in ("drums","bass")}
        workers["vocals"] = BandSeparator()
        for net in workers.values():
            net.eval().requires_grad_(False)
        correction = band.BandStateRemix("joint")
        model = band.StreamingRemix(workers, correction).eval().requires_grad_(False)
    folder = root/"model"
    receipt = native.export_bundle(model,folder)
    assert receipt["files"]["network.dat"]["bytes"] == 31560112
    assert receipt["files"]["network.dat"]["weights"] == 7821376
    assert receipt["files"]["network.dat"]["matrix_count"] == 227
    assert not receipt["contract"]["host_qualified"]
    assert receipt["contract"]["delay"] == 255
    yield root,folder,receipt,model
    native.verify_bundle(folder,receipt["manifest_sha256"])


@pytest.fixture(scope="module")
def binaries(bundle):
    root = bundle[0]
    result = {False:build(root,False)}
    if vector_host(result[False]):
        result[True] = build(root,True)
        if os.name == "nt" and shutil.which("cl"):
            result["vector_math"] = build(root,True,math_library=True)
    return result


def launch(exe, folder, signal, bits):
    return subprocess.run([exe, folder/"network.dat", folder/"head.dat", str(bits), str(len(signal))],
                          capture_output=True, input=signal.tobytes(), timeout=120)


@pytest.fixture(scope="module")
def recording(bundle):
    model = bundle[3]
    x = np.random.default_rng(44058).standard_normal((48,2,128),dtype=np.float32)*.06
    x[:4] = 0.
    x[0,0,0] = .25
    x[1,1,-1] = -.5
    x[19:23,1] = -x[19:23,0]
    x[27:30] = 0.
    y = []
    with torch.no_grad():
        state = model.initial_state(1)
        for block in x:
            sample,state = model.process_inline(torch.from_numpy(block[None]),*state)
            y.append(sample[0].numpy().copy())
    return x,np.stack(y),np.concatenate([s.numpy().ravel() for s in state])


def render(exe,folder,signal,bits):
    r = launch(exe,folder,signal,bits)
    assert r.returncode == 0, r.stderr.decode()
    count = len(signal)*1024
    data = np.frombuffer(r.stdout,dtype=np.float32)
    assert data.size == count+30688 and np.isfinite(data).all()
    y = data[:count].reshape(-1,4,2,128)
    dry = np.zeros_like(signal)
    dry[1:,:,:-1] = signal[:-1,:,1:]
    dry[:,:,-1] = signal[:,:,0]
    np.testing.assert_array_equal(y[:,3],dry-((y[:,0]+y[:,1])+y[:,2]))
    return y,data[count:],int(r.stderr)


def test_completed_implementations(binaries,bundle,recording):
    x,wave,state = recording
    for vector,exe in binaries.items():
        previous = None
        for bits in ((32,16,8) if vector else (32,)):
            y,h,size = render(exe,bundle[1],x,bits)
            if bits == 32:
                np.testing.assert_allclose(y,wave,atol=2.e-5,rtol=2.e-4)
                np.testing.assert_allclose(h,state,atol=2.e-5,rtol=2.e-4)
                assert size > 31000000
            else:
                assert not np.array_equal(y,wave) and not np.array_equal(h,state)
                assert size < previous
            previous = size
            changed = x.copy()
            changed[26:] *= -1.
            other,_,_ = render(exe,bundle[1],changed,bits)
            np.testing.assert_array_equal(other[:26],y[:26])
            assert not np.array_equal(other[26:],y[26:])


def test_manifest_is_bound(bundle):
    _,folder,info,model = bundle
    pin = info["manifest_sha256"]
    with pytest.raises(ValueError,match="checksum"):
        native.verify_bundle(folder,"0"*64)
    with pytest.raises(FileExistsError):
        native.export_bundle(model,folder)
    data = native.verify_bundle(folder,pin)
    assert data == {k:v for k,v in info.items() if k != "manifest_sha256"}


@pytest.mark.parametrize("bits", [0,-1,4,8,16,24,64])
def test_portable_reader_only_accepts_full_precision(binaries,bundle,recording,bits):
    r = launch(binaries[False],bundle[1],recording[0],bits)
    assert r.returncode == 2 and b"Packed mode requires" in r.stderr


@pytest.mark.parametrize("name,index,change", [
    ("network.dat",0,b"x"),("network.dat",8,struct.pack("<I",2)),
    ("network.dat",12,struct.pack("<f",float("inf"))),
    ("network.dat",16,struct.pack("<f",float("nan"))),
    ("network.dat",12,struct.pack("<f",.25)),
    ("network.dat",49164,struct.pack("<I",2)),
    ("network.dat",49168+4*1024,struct.pack("<f",1.)),
    ("network.dat",49168+4*1280,struct.pack("<f",0.)),
    ("network.dat",49168+4*(1024+256+128+20*96+96),struct.pack("<I",2**31)),
    ("network.dat",-4,b"abcd"),("network.dat",-1,None),("network.dat",None,b"extra"),
    ("head.dat",0,b"X"),("head.dat",-7,None),("head.dat",None,b"more")])
def test_malformed_weights(binaries,bundle,recording,name,index,change):
    _,folder,info,_ = bundle
    file = folder/name
    size = file.stat().st_size
    at = size if index is None else index%size
    with file.open("r+b") as f:
        f.seek(at)
        before = f.read(len(change) if change is not None else size-at)
        try:
            f.seek(at)
            if change is None:
                f.truncate()
            else:
                f.write(change)
            f.flush()
            with pytest.raises(ValueError,match="parameters"):
                native.verify_bundle(folder,info["manifest_sha256"])
            r = launch(binaries[False],folder,recording[0],32)
            assert r.returncode == 2 and not r.stdout
        finally:
            f.seek(at)
            f.write(before)
            f.truncate(size)
    assert native.fingerprint(file) == info["files"][name]["sha256"]


@pytest.mark.parametrize("mode", ["nan","shape","float64","offset","missing","role","training"])
def test_bad_worker_or_transform(tmp_path,bundle,mode):
    _,_,_,net = bundle
    def phases(n,inverse):
        t = native.phases(n,inverse)
        if mode == "nan":t[0,0] = np.nan
        if mode == "shape":return t.T
        if mode == "float64":return t.astype("d")
        if mode == "offset":t[1,1] += 1.e-5
        return t
    peers = dict(net.peers.items())
    if mode == "missing":del peers["vocals"]
    if mode == "role":peers["drums"] = peers["bass"]
    if mode == "training":peers["bass"].train()
    try:
        with pytest.raises(ValueError):
            native.export(peers,tmp_path/"bad.bin",roots=phases)
        assert not (tmp_path/"bad.bin").exists()
    finally:
        net.eval()
