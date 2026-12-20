// Test process only. Execute the single-thread API and then the three-branch
// interface in the same instance. The host provides the synchronization.
#include "fused_chain.h"
#include <barrier>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>

#if defined(_WIN32)
#include <cstdio>
#include <fcntl.h>
#include <io.h>
#endif
#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>

// Only the baseline build may query the CPU before using the SIMD build.
static bool packed_capable() {
    int regs[4]{};
    __cpuidex(regs,0,0);
    if(regs[0]<7)return false;
    __cpuidex(regs,1,0);
    constexpr int need=(1<<12)|(1<<27)|(1<<28)|(1<<29); // FMA, OSXSAVE, AVX, F16C
    if((regs[2]&need)!=need || (_xgetbv(0)&6)!=6)return false;
    __cpuidex(regs,7,0);
    return (regs[1]&(1<<5))!=0; // AVX2
}
#endif

using namespace stemgenrt::fused;

int main(int argc,char** argv) {
    try {
#if defined(_MSC_VER) && defined(_M_X64)
        if(argc==2 && std::string_view(argv[1])=="features"){
            std::cout<<(packed_capable()?"packed":"portable");
            return 0;
        }
#endif
#if defined(_WIN32)
        check(_setmode(_fileno(stdin),_O_BINARY)!=-1 &&
              _setmode(_fileno(stdout),_O_BINARY)!=-1,"Binary pipes required");
#endif
        check(argc==5,"Expected workers, correction, precision and block count");
        std::ifstream weights(argv[1],std::ios::binary), transfer(argv[2],std::ios::binary);
        const int n=std::stoi(argv[4]);
        check(n>=1 && n<=4096,"Unexpected block count");
        Chain model(weights,transfer,std::stoi(argv[3]));
        Vec signal(Chain::input_values*n), first(Chain::output_values*n), second(first.size());
        std::cin.read(reinterpret_cast<char*>(signal.data()),signal.size()*sizeof(float));
        check(std::cin.good() && std::cin.peek()==std::char_traits<char>::eof(),"Incorrect input shape");
        for (float v:signal) check(std::isfinite(v),"Invalid input");
        static_assert(Chain::delay==255 && Chain::sample_rate==44100 && Chain::frames==128);
        auto blank=model.snapshot();
        for (float v:blank) check(v==0.f,"Nonzero initial state");
        bool rejected=false;
        try { model.process(first.data()+7, first.data()); }
        catch (const std::runtime_error&) { rejected=true; }
        check(rejected && blank==model.snapshot(),"Aliased audio was accepted");
        for(int i=0;i<n;++i)
            model.process(signal.data()+256*i,first.data()+1024*i);
        const auto done=model.snapshot();
        model.reset();
        check(blank==model.snapshot(),"Different state after reset");

        std::barrier start(4), finish(4);
        auto worker=[&](int id){
            for(int i=0;i<n;++i){
                start.arrive_and_wait();
                model.branch(id,signal.data()+256*i);
                finish.arrive_and_wait();
            }
        };
        std::thread drums(worker,0),bass(worker,1),vocals(worker,2);
        for(int i=0;i<n;++i){
            start.arrive_and_wait();
            finish.arrive_and_wait();
            model.join(signal.data()+256*i,second.data()+1024*i);
        }
        drums.join();
        bass.join();
        vocals.join();
        auto again=model.snapshot();
        check(done.size()==30688 && again.size()==done.size(),"Incorrect recurrent state");
        check(!std::memcmp(first.data(),second.data(),first.size()*sizeof(float)) &&
              !std::memcmp(done.data(),again.data(),done.size()*sizeof(float)),
              "The parallel interface did not reproduce the single-thread result");
        model.reset();
        Chain::Job bass_job(model,1),vocal_job(model,2);
        model.stage(bass_job,signal.data());
        model.reset();
        bass_job.compute();
        check(!model.accept(bass_job,signal.data()),"Accepted a stale result after reset");
        for(int i=0;i<n;++i){
            const auto* x=signal.data()+256*i;
            model.stage(bass_job,x);
            model.stage(vocal_job,x);
            check(!model.accept(vocal_job,x),"Accepted an unfinished result");
            model.branch(0,x);
            bass_job.compute();
            auto other=std::array<float,256>{};
            std::copy_n(x,256,other.data());
            other[0]=x[0]==1.f?0.f:1.f;
            check(!model.accept(bass_job,other.data()),"Accepted different input");
            check(model.accept(bass_job,x) && !model.accept(bass_job,x),"Incorrect ownership");
            // Force ownership changes at each possible point in the
            // redundant local branch, including after it has completed.
            const int take=i%12;
            int polls=0;
            if(take!=11)vocal_job.compute();
            model.resolve(vocal_job,x,[&]() noexcept {return polls++==take;});
            check(polls==std::min(take+1,10),"Unbounded or missed hand-off");
            model.join(x,second.data()+1024*i);
            if(take==11)vocal_job.compute();
            check(!model.accept(vocal_job,x),"Late result entered a later hop");
        }
        const auto assisted=model.snapshot();
        check(!std::memcmp(first.data(),second.data(),first.size()*sizeof(float)) &&
              !std::memcmp(done.data(),assisted.data(),done.size()*sizeof(float)),
              "The helper interface changed audio or recurrent state");
        for (const Vec* v:std::array<const Vec*,2>{&first,&done}) {
            for(float sample:*v) check(std::isfinite(sample),"Nonfinite result");
            std::cout.write(reinterpret_cast<const char*>(v->data()),v->size()*sizeof(float));
        }
        std::cout.flush();
        check(std::cout.good(),"Failed to return measurements");
        std::cerr << model.matrix_bytes() << "\n";
        return 0;
    } catch(const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 2;
    }
}
