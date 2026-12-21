// Read-only, per-hop projections for a single stereo feed. AVX2, FMA and F16C.
// Scale is always a power of two for fixed-point data. Accumulate in float.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <stdexcept>

namespace stereo_dense {
using Byte = uint8_t;
template<int Bits>
static inline void expand16(const Byte* data, __m256& lo, __m256& hi) noexcept {
    static_assert(Bits==8 || Bits==12 || Bits==16);
    if constexpr(Bits==16){
        lo=_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(data)));
        hi=_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(data+16)));
    }else if constexpr(Bits==8){
        lo=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(data))));
        hi=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(data+8))));
    }else{
        // For each lane, the first two bytes hold the first signed 12-bit
        // number and the low nibble of the second. The third byte is signed.
        const auto pair=_mm_loadu_si128(reinterpret_cast<const __m128i*>(data));
        const auto tail=_mm_loadl_epi64(reinterpret_cast<const __m128i*>(data+16));
        const auto a=_mm_srai_epi16(_mm_slli_epi16(pair,4),4);
        const auto b=_mm_or_si128(_mm_slli_epi16(_mm_cvtepi8_epi16(tail),4),_mm_srli_epi16(pair,12));
        lo=_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(a));
        hi=_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(b));
    }
}

template<int Bits,int Tiles>
static inline void panel(const float* x,const Byte* w,const float* scale,const float* bias,float* y,int k) {
    static_assert(Tiles>=1 && Tiles<=4);
    __m256 result[2*Tiles];
    for(int i=0;i<2*Tiles;++i)result[i]=_mm256_loadu_ps(bias+8*i);
    for(int start=0;start<k;start+=256){
        const auto stop=std::min(k,start+256);
        __m256 sums[2*Tiles];
        auto first=_mm256_broadcast_ss(x+start);
        for(int j=0;j<Tiles;++j){
            __m256 a,b;
            expand16<Bits>(w,a,b);
            w+=2*Bits;
            sums[2*j]=_mm256_mul_ps(a,first);
            sums[2*j+1]=_mm256_mul_ps(b,first);
        }
        for(int row=start+1;row<stop;++row){
            const auto v=_mm256_broadcast_ss(x+row);
            for(int j=0;j<Tiles;++j){
                __m256 a,b;
                expand16<Bits>(w,a,b);
                w+=2*Bits;
                sums[2*j]=_mm256_fmadd_ps(v,a,sums[2*j]);
                sums[2*j+1]=_mm256_fmadd_ps(v,b,sums[2*j+1]);
            }
        }
        for(int i=0;i<2*Tiles;++i){
            if constexpr(Bits!=16)sums[i]=_mm256_mul_ps(sums[i],_mm256_loadu_ps(scale+8*i));
            result[i]=_mm256_add_ps(result[i],sums[i]);
        }
    }
    for(int i=0;i<2*Tiles;++i)_mm256_storeu_ps(y+8*i,result[i]);
}

// The batched band products use separate multiplications and sums of four.
// The final two rows form a pair before any trailing single row. Compile
// with -ffp-contract=off so this path matches the CPU provider.
template<int Bits,int Tiles>
static inline void band(const float* x,const Byte* w,const float* scale,float* y,int k) noexcept {
    __m256 result[2*Tiles];
    for(auto& v:result)v=_mm256_setzero_ps();
    for(int start=0;start<k;){
        const int length=k-start>=4?4:k-start>=2?2:1;
        __m256 sums[2*Tiles];
        const auto first=_mm256_broadcast_ss(x+start);
        for(int j=0;j<Tiles;++j){
            __m256 a,b;
            expand16<Bits>(w,a,b);
            w+=2*Bits;
            sums[2*j]=_mm256_mul_ps(a,first);
            sums[2*j+1]=_mm256_mul_ps(b,first);
        }
        for(int r=1;r<length;++r){
            const auto v=_mm256_broadcast_ss(x+start+r);
            for(int j=0;j<Tiles;++j){
                __m256 a,b;
                expand16<Bits>(w,a,b);
                w+=2*Bits;
                sums[2*j]=_mm256_add_ps(sums[2*j],_mm256_mul_ps(v,a));
                sums[2*j+1]=_mm256_add_ps(sums[2*j+1],_mm256_mul_ps(v,b));
            }
        }
        for(int i=0;i<2*Tiles;++i)result[i]=_mm256_add_ps(result[i],sums[i]);
        start+=length;
    }
    for(int i=0;i<2*Tiles;++i){
        if constexpr(Bits!=16)result[i]=_mm256_mul_ps(result[i],_mm256_loadu_ps(scale+8*i));
        _mm256_storeu_ps(y+8*i,result[i]);
    }
}

template<int Bits>
inline void multiply(const float* x,const Byte* bytes,const float* scale,const float* bias,float* target,
                     int groups,int k,int n,bool isBand) {
    const int padded=(n+15)&~15;
    alignas(32) float tail[64];
    for(int group=0;group<groups;++group){
        for(int first=0;first<n;first+=64){
            const int width=std::min(64,padded-first);
            const int count=std::min(64,n-first);
            float* result=count==width?target+first:tail;
            const Byte* panelBytes=bytes+static_cast<size_t>(first)*k*Bits/8;
            switch(width){
#define RUN_WIDTH(X) case X: \
    if(isBand)band<Bits,X/16>(x,panelBytes,scale+first,result,k); \
    else panel<Bits,X/16>(x,panelBytes,scale+first,bias+first,result,k); \
    break;
                RUN_WIDTH(16)
                RUN_WIDTH(32)
                RUN_WIDTH(48)
                RUN_WIDTH(64)
#undef RUN_WIDTH
                default: throw std::invalid_argument("Unexpected panel width");
            }
            if(count!=width)std::copy_n(result,count,target+first);
        }
        x+=k;
        target+=n;
        bytes+=static_cast<size_t>(padded)*k*Bits/8;
        bias+=padded;
        scale+=padded;
    }
}
} // namespace stereo_dense

#ifndef STEREO_DENSE_NO_ORT
#include <onnxruntime_cxx_api.h>
namespace stereo_dense {
struct Kernel {
    int groups,k,n,rank,bits;
    explicit Kernel(const OrtKernelInfo* raw) {
        const auto dims=Ort::ConstKernelInfo{raw}.GetAttributes<int64_t>("geometry");
        if(dims.size()!=5 || dims[0]<1 || dims[0]>20 || dims[1]<1 || dims[1]>1920 ||
           dims[2]<1 || dims[2]>1920 || (dims[3]!=5 && (dims[0]!=1 || (dims[3]!=2 && dims[3]!=3))) ||
           (dims[4]!=8 && dims[4]!=12 && dims[4]!=16))
            throw std::invalid_argument("Unexpected stereo matrix geometry");
        groups=int(dims[0]);k=int(dims[1]);n=int(dims[2]);rank=int(dims[3]);bits=int(dims[4]);
    }
    void Compute(OrtKernelContext* raw) const {
        Ort::KernelContext ctx(raw);
        const auto x=ctx.GetInput(0),w=ctx.GetInput(1),s=ctx.GetInput(2),b=ctx.GetInput(3);
        const size_t channels=static_cast<size_t>(groups)*((n+15)&~15);
        if(x.GetTensorSizeInBytes()!=size_t(groups*k)*sizeof(float) ||
           w.GetTensorSizeInBytes()!=channels*k*bits/8 ||
           s.GetTensorSizeInBytes()!=channels*sizeof(float) || b.GetTensorSizeInBytes()!=channels*sizeof(float))
            throw std::invalid_argument("Wrong stereo input or constants size");
        const int64_t dims[]={1,1,groups,1,n};
        auto y=ctx.GetOutput(0,dims+5-rank,rank);
        // For rank 3, groups==1. The suffix has shape [1,1,n].
        const auto run=bits==16?multiply<16>:bits==12?multiply<12>:multiply<8>;
        run(x.GetTensorData<float>(),w.GetTensorData<Byte>(),s.GetTensorData<float>(),b.GetTensorData<float>(),
            y.GetTensorMutableData<float>(),groups,k,n,rank==5);
    }
};

struct Projection final: Ort::CustomOpBase<Projection,Kernel> {
    const char* GetName() const noexcept{return "BandProjection";}
    size_t GetInputTypeCount() const noexcept{return 4;}
    size_t GetOutputTypeCount() const noexcept{return 1;}
    ONNXTensorElementDataType GetInputType(size_t i) const noexcept{
        return i==1?ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    }
    ONNXTensorElementDataType GetOutputType(size_t) const noexcept{return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;}
    void* CreateKernel(const OrtApi&,const OrtKernelInfo* info) const{return new Kernel(info);}
};

struct Bank{
    Projection op;
    Ort::CustomOpDomain domain{"local.stemgenrt.stereo_dense"};
    Bank(){domain.Add(&op);}
    Bank(const Bank&)=delete;
    Bank& operator=(const Bank&)=delete;
};
inline Ort::CustomOpDomain& domain(){
    static Bank bank;
    return bank.domain;
}
} // namespace stereo_dense
#endif
