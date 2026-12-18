// Test process only. Execute the single-thread API and then the three-branch
// interface in the same instance. The host provides the synchronization.
#include "fused_chain.h"
#include <barrier>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>

using namespace stemgenrt::fused;

int main(int argc,char** argv) {
    try {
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
