// Causal kick-template research postprocessor. All inputs are unmodified specialist estimates.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>
#ifdef _WIN32
#define KM extern "C" __declspec(dllexport)
#else
#define KM extern "C"
#endif

namespace {
constexpr int hop = 128, span = 24, prefix = 4, bands = 5, slots = 8, catalogue = 32;
using Frame = std::array<float, bands>;
struct Profile {
    float anchor{};
    std::array<Frame, span> frames{};
};
static_assert(sizeof(Profile) == (1 + span * bands) * sizeof(float));
constexpr float pi = 3.14159265358979323846f;
const std::array<float, 4> alpha = [] {
    std::array<float,4> a{};
    constexpr int frequencies[] = {75,175,550,2500};
    for (int k=0;k<4;++k) a[k]=1.f-std::exp(-2*pi*frequencies[k]/44100.f);
    return a;
}();
struct Filter {
    float first{}, second{};
    float sample(float x, float a) {
        first += a*(x-first); second += a*(first-second);
        // Prevent denormal slowdowns on silence.
        if (std::abs(first)<1e-18f) first=0;
        if (std::abs(second)<1e-18f) second=0;
        return second;
    }
};

struct Memory {
    Profile donors[catalogue]{}, examples[catalogue]{}, bank[2][slots]{}, hit{};
    int donor_count{}, stored{}, count{}, slot{}, age=-1, cooldown{};
    int choice[2]{-1,-1};
    float similarity[2]{}, previous_gain[2]{}, slow{}, previous_low{};
    double drum_energy{}, bass_energy{}, level_gap{};
    std::uint64_t accepted{}, substitutions{};
    Filter drum_filters[2][4]{}, bass_filters[2]{};

    void remember() {
        if (hit.anchor<.0015f || drum_energy/span<.006*.006 || bass_energy>.0225*drum_energy) return;
        for (auto &frame : hit.frames) for (float &v : frame) v/=hit.anchor;
        bank[0][slot]=hit;
        if (donor_count) {
            int best=0;float gap=1e30f;
            for (int j=0;j<donor_count;++j) {
                float diff=std::abs(std::log(donors[j].anchor/hit.anchor));
                if (diff<gap) {best=j; gap=diff;}
            }
            bank[1][slot]=donors[best]; level_gap+=gap; ++substitutions;
        }
        examples[accepted%catalogue]=hit;
        ++accepted; stored=std::min(catalogue,stored+1);
        slot=(slot+1)%slots; count=std::min(slots,count+1);
    }

    void match() {
        double high=0, norm=0;
        for (int t=0;t<prefix;++t) for (int k=0;k<4;++k) {
            double x=hit.frames[t][k]; norm+=x*x;
            if (k>=2) high+=x*x;
        }
        hit.anchor=static_cast<float>(std::sqrt(high/prefix));
        if (hit.anchor<.0015f || norm<1e-12) return;
        for (int role=0;role<2;++role) {
            if (role==1 && !donor_count) continue;
            for (int j=0;j<count;++j) {
                double dot=0,power=0;
                for (int t=0;t<prefix;++t) for (int k=0;k<4;++k) {
                    double exemplar=bank[role][j].frames[t][k];
                    dot+=exemplar*hit.frames[t][k]; power+=exemplar*exemplar;
                }
                const float cosine=static_cast<float>(dot/std::sqrt(std::max(1e-20,norm*power)));
                if (cosine>=.90f && cosine>similarity[role]) {
                    similarity[role]=cosine; choice[role]=j;
                }
            }
        }
    }

    unsigned process(const float *drums,const float *bass,int stride,int at,float *out) {
        double band_power[bands]{}, bp=0;
        float low_d[2][hop],low_b[2][hop];
        for (int c=0;c<2;++c) for (int i=0;i<hop;++i) {
            const float d=drums[c*stride+at+i], b=bass[c*stride+at+i];
            float previous=0;
            for (int k=0;k<4;++k) {
                const float value=drum_filters[c][k].sample(d,alpha[k]);
                const double band=value-previous;
                band_power[k]+=band*band;previous=value;
                if (k==1) {low_d[c][i]=value;band_power[4]+=static_cast<double>(value)*value;}
            }
            low_b[c][i]=bass_filters[c].sample(b,alpha[1]);
            bp+=static_cast<double>(low_b[c][i])*low_b[c][i];
        }
        Frame frame{};
        for (int k=0;k<bands;++k) frame[k]=static_cast<float>(std::sqrt(band_power[k]/(2*hop)));
        const float d=frame[4], b=static_cast<float>(std::sqrt(bp/(2*hop)));
        unsigned flags=count ? 128u : 0u;
        if (cooldown>0) --cooldown;
        if (age<0 && !cooldown && d>.004f && d>1.45f*slow+.0015f && d>1.08f*previous_low && d>.14f*frame[3]) {
            age=0;cooldown=31;hit=Profile{};drum_energy=0;bass_energy=0;
            choice[0]=choice[1]=-1;similarity[0]=similarity[1]=0;flags|=1u;
        }
        slow+=.055f*(d-slow);previous_low=d;
        float target[2]{};
        if (age>=0) {
            hit.frames[age]=frame;drum_energy+=d*d;bass_energy+=b*b;
            if (age==prefix-1) match();
            const float share=std::min(d,b)/(d+b+1e-8f);
            const float ambiguity=std::clamp((share-.07f)/.12f,0.f,1.f);
            if (age>=prefix-1 && ambiguity>0 && std::min(d,b)>.002f) {
                flags|=2;
                for (int role=0;role<2;++role) if (choice[role]>=0) {
                    flags|=(4u<<role);
                    const float expected=hit.anchor*bank[role][choice[role]].frames[age][4];
                    const float difference=expected-d;
                    const float donor=difference>=0?b:d;
                    const float confidence=std::clamp((similarity[role]-.88f)/.10f,0.f,1.f);
                    target[role]=std::clamp(.5f*difference/(donor+1e-5f),-.20f,.20f)*ambiguity*confidence;
                }
            }
        }
        for (int role=0;role<2;++role) {
            bool wet=previous_gain[role]!=0 || target[role]!=0;
            if (wet) flags|=(16u<<role);
            for (int c=0;c<2;++c) {
                float *dest=out+(2*role+c)*stride+at;
                if (!wet) {std::fill_n(dest,hop,0.f);continue;}
                for (int i=0;i<hop;++i) {
                    const float g=previous_gain[role]+(target[role]-previous_gain[role])*((i+1.f)/hop);
                    dest[i]=g*(g>=0?low_b[c][i]:low_d[c][i]);
                }
            }
            previous_gain[role]=target[role];
        }
        if (age>=0 && ++age==span) {
            const auto before=accepted;remember();age=-1;
            if (accepted>before) flags|=64;
        }
        return flags;
    }
};
}

KM void *km_new(const float *external,int size) {
    if (size<0 || size>catalogue || (size && !external)) return nullptr;
    auto *s=new(std::nothrow) Memory();
    if (s && size) {std::memcpy(s->donors,external,size*sizeof(Profile));s->donor_count=size;}
    return s;
}
KM void km_free(void *s) {delete static_cast<Memory*>(s);}
KM void *km_banks_only(void *opaque) {
    auto &s=*static_cast<Memory*>(opaque);auto *v=new(std::nothrow) Memory();
    if (!v) return nullptr;
    std::memcpy(v->donors,s.donors,sizeof(s.donors));v->donor_count=s.donor_count;
    std::memcpy(v->bank,s.bank,sizeof(s.bank));v->count=s.count;v->slot=s.slot;
    return v;
}
KM void km_run(void *opaque,const float *d,const float *b,int frames,float *correction,std::uint8_t *trace) {
    auto &s=*static_cast<Memory*>(opaque);
    for (int at=0;at<frames;at+=hop) trace[at/hop]=static_cast<std::uint8_t>(s.process(d,b,frames,at,correction));
}
KM int km_examples(void *opaque,float *dest) {
    auto &s=*static_cast<Memory*>(opaque);
    std::memcpy(dest,s.examples,s.stored*sizeof(Profile));return s.stored;
}
KM double km_level_gap(void *opaque) {
    auto &s=*static_cast<Memory*>(opaque);return s.substitutions?8.685889638*s.level_gap/s.substitutions:0.;
}
