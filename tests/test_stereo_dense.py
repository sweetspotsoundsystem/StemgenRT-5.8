"""CPU-only numerical comparisons of deterministic coefficient formats."""
import ctypes as ct
import platform
import shutil
from pathlib import Path
import subprocess
import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
from stemgenrt import stereo_dense as dense

HERE=Path(dense.__file__).resolve().parent
BITS=(8,12,16)
CASES=((6,24,96),(2,288,96),(3,192,96),(1,582,96),(1,96,388),(1,80,516),
       (4,80,4),(2,80,8),(2,48,80),(2,128,80),(1,1026,80),(1,96,16),(1,1,1),
       (1,384,80),(1,512,80),(1,768,80),(1,1024,80),(1,384,96),
       (1,512,256),(1,192,256),(1,256,512),(1,1920,192),(1,160,1360),
       (1,255,257),(1,256,64),(2,257,64),(20,96,96))

CXX=r"""
#define STEREO_DENSE_NO_ORT
#include "stereo_dense.h"
#include <cmath>
using namespace stereo_dense;
extern "C" void call(const float* x,const Byte* w,const float* s,const float* b,float* y,
                     int g,int k,int n,int bits,int band){
  (bits==16?multiply<16>:bits==12?multiply<12>:multiply<8>)(x,w,s,b,y,g,k,n,bool(band));
}
extern "C" void gold(const float* x,const float* w,const float* b,float* out,
                     int count,int k,int n){
    const int stride=(n+15)&~15;
    for(int g=0;g<count;++g){
        for(int c=0;c<n;++c){
            float v=b[g*stride+c];
            for(int start=0;start<k;start+=256){
                float a=x[g*k+start]*w[(g*k+start)*n+c];
                for(int i=start+1;i<std::min(start+256,k);++i){
                    a=std::fma(x[g*k+i],w[(g*k+i)*n+c],a);
                }
                v+=a;
            }
            out[g*n+c]=v;
        }
    }
}
extern "C" void symbols(const Byte* data,float* target,int bits,int count){
    for(int j=0;j<count;++j){
        __m256 a,b;
        (bits==16?expand16<16>:bits==12?expand16<12>:expand16<8>)(data+2*bits*j,a,b);
        _mm256_storeu_ps(target+j*16,a);
        _mm256_storeu_ps(target+j*16+8,b);
    }
}
"""


@pytest.fixture(scope="session")
def lib(tmp_path_factory):
    if platform.system()!="Linux" or platform.machine() not in ("x86_64","amd64") or not shutil.which("g++"):
        pytest.skip("Native projection checks need x86-64 Linux and a C++17 compiler")
    flags = [set(s.split()) for s in Path("/proc/cpuinfo").read_text().splitlines() if s.startswith("flags")]
    if not flags or not all({"avx2","f16c","fma"}<=s for s in flags):
        pytest.skip("The packed projections require AVX2, FMA and F16C")
    base=tmp_path_factory.mktemp("packed")
    cpp=base/"reference.cpp"
    so=base/"reference.so"
    cpp.write_text(CXX)
    subprocess.run(["g++","-std=c++17","-fPIC","-shared","-Wall","-Werror","-O3",
                    "-ffp-contract=off","-mavx2","-mf16c","-mfma",f"-I{HERE}",cpp,"-o",so],check=True)
    q=ct.CDLL(str(so))
    for fn,a,b in [(q.call,5,5),(q.gold,4,3),(q.symbols,2,2)]:
        fn.argtypes=[ct.c_void_p]*a+[ct.c_int]*b
        fn.restype=None
    return q


def ptr(t):
    assert t.flags.c_contiguous
    return t.ctypes.data


def data(dims,seed):
    rng=np.random.default_rng(seed)
    g,k,n=dims
    v=rng.standard_normal(dims,dtype=np.float32)/np.sqrt(np.float32(k))
    x=rng.standard_normal((g,k),dtype=np.float32)
    return v,x


@pytest.mark.parametrize("width",BITS)
@pytest.mark.parametrize("dims",CASES)
def test_roundtrip(lib,dims,width):
    g,k,n=dims
    weights,x=data(dims,1907+g*k*n)
    a,s,w=dense.pack_matrix(weights,width)
    assert np.array_equal(dense.decode(a,s,k,n,width).view("u4"),w.view("u4"))
    assert a.size==s.size*k*width//8
    if width==16:
        assert np.array_equal(w.view("u4"),weights.astype("f2").astype("f4").view("u4"))
    else:
        assert ((abs(weights-w)<=s[:,:n][:,None,:]*.5)).all()
    bias=np.random.default_rng(1029).random(s.shape,dtype="f4")
    ref=np.empty((g,n),np.float32)
    lib.gold(ptr(x),ptr(w),ptr(bias),ptr(ref),g,k,n)
    out=np.full(64+g*n+64,-113.,np.float32)
    lib.call(ptr(x),ptr(a),ptr(s),ptr(bias),ptr(out[64:-64]),g,k,n,width,0)
    assert (out[:64]==-113).all() and (out[-64:]==-113).all()
    assert np.array_equal(ref.view("u4").ravel(),out[64:-64].view("u4"))


@pytest.mark.parametrize("width",BITS)
@pytest.mark.parametrize("dims",CASES)
def test_expanded_ort(lib,dims,width):
    g,k,n=dims
    weights,x=data(dims,463+k+n)
    a,s,w=dense.pack_matrix(weights,width)
    h=onnx.helper
    f=onnx.TensorProto.FLOAT
    u=h.make_tensor_value_info("x",f,[1,1,g,1,k])
    v=h.make_tensor_value_info("y",f,[1,1,g,1,n])
    op=h.make_node("MatMul",["x","w"],["y"])
    graph=h.make_graph([op],"band",[u],[v],[onnx.numpy_helper.from_array(w,name="w")])
    blob=h.make_model(graph,ir_version=8,opset_imports=[h.make_opsetid("",17)]).SerializeToString()
    settings=ort.SessionOptions()
    settings.intra_op_num_threads=settings.inter_op_num_threads=1
    q=ort.InferenceSession(blob,sess_options=settings,providers=["CPUExecutionProvider"])
    y=q.run(None,{"x":x.reshape(1,1,g,1,k)})[0]
    ref=np.empty((g,n),np.float32)
    b=np.zeros_like(s)
    lib.call(ptr(x),ptr(a),ptr(s),ptr(b),ptr(ref),g,k,n,width,1)
    assert y.shape==(1,1,g,1,n)
    diff=np.count_nonzero(y.view("u4").ravel()!=ref.view("u4").ravel())
    assert diff==0,(diff,float(abs(y.ravel()-ref.ravel()).max()))


@pytest.mark.parametrize("width",BITS)
def test_all_signed_codes(lib,width):
    if width==16:
        values=np.arange(65536,dtype="u2")
        symbols=values.view("f2")
        symbols=symbols[np.isfinite(symbols)]
        packed=symbols.view('u1')
        ref=symbols.astype("f4")
    elif width==12:
        v=np.arange(-2048,2048,dtype="i2")
        # Place every possible code in every lane in both halves.
        first=np.stack([np.roll(v,j*43)for j in range(8)],1)
        second=np.stack([np.roll(v[::-1],j*171)for j in range(8)],1)
        pairs=(first.astype('u2')%4096)+((second.astype('u2')%16)<<12)
        tail=(second>>4).astype("i1")
        packed=np.hstack([pairs.view("u1"),tail.view("u1")]).ravel()
        ref=np.hstack([first,second]).astype("f4").ravel()
    else:
        v=np.arange(-128,128,dtype="i1")
        signed=np.stack([np.roll(v,j*11) for j in range(16)],1)
        packed=signed.view("u1").ravel()
        ref=signed.astype('f4').ravel()
    assert ref.size%16==0 and packed.size==ref.size*width//8
    out=np.full_like(ref,np.nan)
    lib.symbols(ptr(packed),ptr(out),width,ref.size//16)
    assert np.array_equal(ref.view("u4"),out.view("u4"))


@pytest.mark.parametrize("width",BITS)
def test_zero_columns_and_padding(width):
    a=np.zeros((3,12,73),np.float32)
    p,u,ref=dense.pack_matrix(a,width)
    assert not p.any() and not ref.any() and (u==1.).all()
    assert not dense.decode(p,u,12,73,width).any()
    for cut in [1,12,75]:
        with pytest.raises(ValueError):
            dense.decode(p[:-cut],u,12,73,width)
    p[-1]=1
    with pytest.raises(ValueError):
        dense.decode(p,u,12,73,width)


@pytest.mark.parametrize("width",[4,0,-12,7,13,32,16.,True])
def test_invalid_format(width):
    with pytest.raises(ValueError):dense.pack_matrix(np.zeros((1,1,16),"f4"),width)


@pytest.mark.parametrize("width",BITS)
@pytest.mark.parametrize("bad",[np.inf,np.nan,-np.inf])
def test_invalid_number(bad,width):
    with pytest.raises(ValueError):dense.pack_matrix(np.full((2,8,96),bad,dtype="f4"),width)


@pytest.mark.parametrize("dims",[(1,1),(0,5,8),(1,0,4),(24,80,1),(20,96,1921),(2,2048,96)])
def test_invalid_shape(dims):
    with pytest.raises(ValueError):dense.pack_matrix(np.ones(dims,np.float32),12)


def test_extremes():
    for width in BITS:
        with pytest.raises(ValueError):dense.pack_matrix(np.full((2,8,4),1.e38,np.float32),width)


@pytest.mark.parametrize("bad",["profile","expanded","destination","parent","dangling"])
def test_require_correct_parent_and_fresh_destination(bad,tmp_path):
    path = tmp_path/"original.onnx"
    path.write_bytes(b"unexpected")
    out = tmp_path/"converted"
    if bad=="destination":
        out.mkdir()
    if bad=="dangling":
        path = tmp_path/"absent.onnx"
    with pytest.raises(FileNotFoundError if bad=="dangling" else ValueError):
        dense.export_workers(path,out,"dense" if bad=="profile" else "Dense8",
                             expanded=1 if bad=="expanded" else False)
    assert not list(out.iterdir()) if out.exists() else not out.is_symlink()
    assert (tmp_path/"original.onnx").read_bytes()==b"unexpected"


@pytest.mark.parametrize("width",BITS)
@pytest.mark.parametrize("fault",["shape","padding","unit","nonfinite","truncated","code"])
def test_reject_malformed_packed_constants(width,fault):
    p,s,_ = dense.pack_matrix(np.zeros((1,7,31),"f4"),width)
    if fault=="shape":s = s[:,:-1]
    if fault=="padding":p[-1] = 1
    if fault=="unit":s[0,0] = 0.
    if fault=="nonfinite":s[0,0] = np.nan
    if fault=="truncated":p = p[:-1]
    if fault=="code":width = 7
    with pytest.raises(ValueError):
        dense.decode(p,s,7,31,width)


@pytest.mark.parametrize("stem",dense.GEOMETRY)
@pytest.mark.parametrize("profile",dense.PROFILES)
def test_reject_incomplete_worker(stem,profile):
    h = onnx.helper
    graph = h.make_graph([],"partial",[],[])
    model = h.make_model(graph,ir_version=8,opset_imports=[h.make_opsetid("",17)])
    with pytest.raises(ValueError,match="Incomplete"):
        dense.convert(model,stem,profile,False)
    model.opset_import.append(h.make_opsetid(dense.DOMAIN,1))
    with pytest.raises(ValueError,match="Already"):
        dense.convert(model,stem,profile,False)


@pytest.mark.parametrize("width",BITS)
def test_expanded_weight_identity_and_fp32_roundoff(width):
    rng = np.random.default_rng(311)
    matrix = rng.standard_normal((2,65,129),dtype=np.float32)
    before = matrix.copy()
    p,s,a = dense.pack_matrix(matrix,width)
    b = dense.decode(p,s,65,129,width)
    np.testing.assert_array_equal(a.view("u4"),b.view("u4"))
    assert np.array_equal(matrix,before) and not np.array_equal(matrix,a)
    q,t,c = dense.pack_matrix(matrix,width)
    assert dense.fingerprint(q)==dense.fingerprint(p)
    assert np.array_equal(t,s) and np.array_equal(a,c)
    if width!=16:
        assert np.all(np.frexp(s)[0]==.5)


@pytest.mark.parametrize("width",BITS)
@pytest.mark.parametrize("bad",[1.5,2.**-111,2.**111])
def test_reject_noncanonical_scales(width,bad):
    packed,unit,_=dense.pack_matrix(np.zeros((1,7,31),"f4"),width)
    unit[0,0]=bad
    with pytest.raises(ValueError):
        dense.decode(packed,unit,7,31,width)


@pytest.mark.parametrize("width",BITS)
def test_padding_requires_identity_scale(width):
    packed,unit,_=dense.pack_matrix(np.zeros((1,7,31),"f4"),width)
    unit[0,-1]=2.
    with pytest.raises(ValueError):
        dense.decode(packed,unit,7,31,width)


@pytest.mark.parametrize("width",BITS)
@pytest.mark.parametrize("scale",[2.**-110,2.,2.**110])
def test_binary16_does_not_apply_a_scale(width,scale):
    packed,unit,_=dense.pack_matrix(np.zeros((1,7,31),"f4"),width)
    unit[0,0]=scale
    if width==16:
        with pytest.raises(ValueError):
            dense.decode(packed,unit,7,31,width)
    else:
        assert not dense.decode(packed,unit,7,31,width).any()
