// Compare exact causal schedules using the trained independent ONNX partitions.
#include "graph.h"
#include "vocal_projection.h"
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>
#if defined(__linux__)
#include <sched.h>
#endif

namespace {
using native_graph::Graph;
using native_graph::require;
using Wave = std::array<float, 256>;
using Stems = std::array<Wave, 4>;
using Time = std::chrono::steady_clock;
constexpr int hop = 128;

void pin(int cpu) {
#if defined(__linux__)
  require(cpu >= 0 && cpu < CPU_SETSIZE, "Invalid CPU");
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  require(sched_setaffinity(0, sizeof(set), &set) == 0 && sched_getcpu() == cpu, "CPU affinity failed");
#else
  require(cpu < 0, "CPU pinning in this benchmark requires Linux");
#endif
}

class Worker {
 public:
  Worker(Graph& graph, int cpu) : graph_(graph), thread_([this, cpu] { work(cpu); }) {
    std::unique_lock lock(mutex_);
    event_.wait(lock, [this] { return ready_; });
    if (failure_) {
      lock.unlock();
      thread_.join();
      std::rethrow_exception(failure_);
    }
  }
  Worker(const Worker&) = delete;
  Worker& operator=(const Worker&) = delete;
  ~Worker() {
    { std::lock_guard lock(mutex_); stop_ = true; }
    event_.notify_all();
    if (thread_.joinable()) thread_.join();
  }
  void submit(const Wave& audio) {
    { std::lock_guard lock(mutex_);
      if (failure_) std::rethrow_exception(failure_);
      require(!pending_, "A prior hop is still in use");
      audio_ = audio; pending_ = true;
    }
    event_.notify_all();
  }
  void wait() {
    std::unique_lock lock(mutex_);
    event_.wait(lock, [this] { return !pending_ || failure_; });
    if (failure_) std::rethrow_exception(failure_);
  }
 private:
  Graph& graph_;
  Wave audio_{};
  Ort::RunOptions run_;
  std::mutex mutex_;
  std::condition_variable event_;
  bool ready_ = false, pending_ = false, stop_ = false;
  std::exception_ptr failure_;
  std::thread thread_;
  void work(int cpu) {
    try {
      pin(cpu);
      std::unique_lock lock(mutex_);
      ready_ = true; event_.notify_all();
      while (true) {
        event_.wait(lock, [this] { return pending_ || stop_; });
        if (stop_) return;
        lock.unlock();
        graph_.run(audio_.data(), run_);
        lock.lock(); pending_ = false; event_.notify_all();
      }
    } catch (...) {
      std::lock_guard lock(mutex_);
      failure_ = std::current_exception(); pending_ = false; ready_ = true; event_.notify_all();
    }
  }
};

struct Physical {
  Wave mixture{}, drums{}, bass{}, vocals{};
  std::array<float, hop> gate{};
  int valid = 0;
};

class Engine {
 public:
  Engine(Ort::Env& env, const Ort::SessionOptions& options, const std::filesystem::path& folder,
         std::string mode, float gain, const std::vector<int>& cores, const char* vocalPath=nullptr) : mode_(std::move(mode)), gain_(gain) {
    require(vocalMode() || mode_ == "parent" || mode_ == "serial" || mode_ == "dependency" || mode_ == "pipeline", "Unknown schedule");
    require(gain_ >= 0 && gain_ <= 1 && cores.size() == (vocalMode() ? 6U : 5U), "Invalid native schedule configuration");
    require(vocalMode() == bool(vocalPath), "A vocal schedule requires its trained donor graph");
    const std::array<std::string,5> names{"drums", "bass", "vocals", "bass", "vocals"};
    for (int i=0; i<networkCount(); ++i) {
      const auto path = i == 4 ? std::filesystem::path(vocalPath) : folder/(names[i]+".onnx");
      graphs_[i]=std::make_unique<Graph>(env,path.c_str(),options);
      require(graphs_[i]->kind == names[i], "Wrong trained graph for native worker");
      if (mode_ != "serial") workers_[i]=std::make_unique<Worker>(*graphs_[i],cores[i+1]);
    }
    for (int i=0; i<hop; ++i) fade_[i]=float(.5-.5*std::cos(double(i)*std::acos(-1.)/(hop-1)));
  }
  bool vocalMode() const {
    return mode_=="vocal_parallel" || mode_=="vocal_serial" || mode_=="vocal_pipeline";
  }
  int delay() const {
    if (mode_=="parent") return 1;
    if (mode_=="pipeline" || mode_=="vocal_serial" || mode_=="vocal_pipeline") return 3;
    return 2;
  }
  int networkCount() const { return vocalMode() ? 5 : mode_=="parent" ? 3 : 4; }
  void reset() {
    for (int i=0; i<networkCount(); ++i) {
      for (auto* buffers : {&graphs_[i]->in,&graphs_[i]->out})
        for (auto& buffer : *buffers) std::fill(buffer.begin(),buffer.end(),0.f);
      std::fill(graphs_[i]->delivered.begin(),graphs_[i]->delivered.end(),0.f);
    }
    ticks_=0; previous_=Wave{}; previousValid_=0; pending_={}; older_={}; subtracted_={};
    powers_={}; position_=0; previousGate_=0.f; early_={}; serialPending_={};
  }
  void tick(const Wave& audio, int valid, Stems& out) {
    require(valid>=0 && valid<=hop,"Invalid final sample count");
    if (vocalMode()) { tickVocal(audio,valid,out); return; }
    const bool pipeline=mode_=="pipeline", parallel=mode_!="serial", conditioned=mode_!="parent";
    if (parallel) {
      for (int i=0; i<3; ++i) workers_[i]->submit(audio);
      if (pipeline && ticks_>=2) workers_[3]->submit(subtracted_);
      workers_[0]->wait();
    } else {
      for (int i=0; i<3; ++i) graphs_[i]->run(audio.data(),run_);
    }
    Physical fresh;
    fresh.valid=previousValid_;
    Wave reduced{};
    for (int c=0; c<2; ++c) for (int k=0; k<fresh.valid; ++k) {
      const int i=c*hop+k;
      fresh.mixture[i]=previous_[i]; fresh.drums[i]=graphs_[0]->delivered[i];
      reduced[i]=fresh.mixture[i]-fresh.drums[i];
    }
    if (!pipeline && conditioned && ticks_>=1) {
      if (parallel) workers_[3]->submit(reduced);
      else graphs_[3]->run(reduced.data(),run_);
    }
    if (parallel) { workers_[1]->wait(); workers_[2]->wait(); }
    for (int c=0; c<2; ++c) for (int k=0; k<fresh.valid; ++k) {
      const int i=c*hop+k;
      fresh.bass[i]=graphs_[1]->delivered[i]; fresh.vocals[i]=graphs_[2]->delivered[i];
    }
    if (conditioned) {
      updateGate(fresh);
      if (parallel && ticks_>=(pipeline ? 2 : 1)) workers_[3]->wait();
    }
    const Physical& emit=!conditioned ? fresh : pipeline ? older_ : pending_;
    for (int c=0; c<2; ++c) for (int k=0; k<hop; ++k) {
      const int i=c*hop+k;
      float bass=emit.bass[i];
      if (conditioned && k<emit.valid)
        bass+=gain_*emit.gate[k]*(graphs_[3]->delivered[i]-bass);
      out[0][i]=emit.drums[i]; out[1][i]=bass; out[2][i]=emit.vocals[i];
      out[3][i]=emit.mixture[i]-((out[0][i]+bass)+out[2][i]);
    }
    older_=pending_; pending_=fresh; previous_=audio; previousValid_=valid; subtracted_=reduced; ++ticks_;
  }
 private:
  std::string mode_; float gain_; int ticks_=0, previousValid_=0, position_=0;
  float previousGate_=0.f;
  std::array<std::array<double,3>,16> powers_{};
  std::array<float,hop> fade_{};
  Wave previous_{},subtracted_{},early_{};
  Physical pending_{},older_{},serialPending_{};
  std::array<std::unique_ptr<Graph>,5> graphs_;
  std::array<std::unique_ptr<Worker>,5> workers_;
  Ort::RunOptions run_;
  static Wave other(const Physical& p) {
    Wave residual{};
    for (size_t i=0; i<residual.size(); ++i) residual[i]=p.mixture[i]-((p.drums[i]+p.bass[i])+p.vocals[i]);
    return residual;
  }
  void tickVocal(const Wave& audio, int valid, Stems& out) {
    const bool pipeline=mode_=="vocal_pipeline", serial=mode_=="vocal_serial";
    Wave raw=audio;
    for (int c=0; c<2; ++c) std::fill(raw.begin()+c*hop+valid,raw.begin()+(c+1)*hop,0.f);
    for (int i=0; i<3; ++i) workers_[i]->submit(raw);
    if (pipeline && ticks_>=2) {
      workers_[3]->submit(subtracted_);
      workers_[4]->submit(early_);
    }
    workers_[0]->wait();
    Physical fresh;
    Wave reduced{};
    fresh.valid=previousValid_; fresh.mixture=previous_;
    for (int c=0; c<2; ++c) for (int k=0; k<fresh.valid; ++k) {
      const int i=c*hop+k;
      fresh.drums[i]=graphs_[0]->delivered[i];
      reduced[i]=fresh.mixture[i]-fresh.drums[i];
    }
    if (!pipeline && ticks_>=1) workers_[3]->submit(reduced);
    workers_[1]->wait(); workers_[2]->wait();
    for (int c=0; c<2; ++c) for (int k=0; k<fresh.valid; ++k) {
      const int i=c*hop+k;
      fresh.bass[i]=graphs_[1]->delivered[i];
      fresh.vocals[i]=graphs_[2]->delivered[i];
    }
    const Wave early=other(fresh);
    if (!pipeline && !serial && ticks_>=1) workers_[4]->submit(early);
    updateGate(fresh);
    if (ticks_>=(pipeline ? 2 : 1)) workers_[3]->wait();
    Physical refined=pipeline ? older_ : pending_;
    for (int c=0; c<2; ++c) for (int k=0; k<refined.valid; ++k) {
      const int i=c*hop+k;
      refined.bass[i]+=gain_*(refined.gate[k]*(graphs_[3]->delivered[i]-refined.bass[i]));
    }
    if (serial && ticks_>=2) workers_[4]->submit(other(refined));
    if (ticks_>=(serial || pipeline ? 2 : 1)) workers_[4]->wait();
    Physical emit=serial ? serialPending_ : refined;
    if (emit.valid)
      emit.vocals=residual_vocal::corrected(emit.mixture,emit.vocals,graphs_[4]->delivered.data(),emit.valid);
    out={emit.drums,emit.bass,emit.vocals,other(emit)};
    serialPending_=refined; older_=pending_; pending_=fresh;
    previous_=raw; previousValid_=valid; subtracted_=reduced; early_=early; ++ticks_;
  }
  void updateGate(Physical& value) {
    std::array<double,3> total{},current{};
    for (const auto& row:powers_) for (int j=0; j<3; ++j) total[j]+=row[j];
    for (int i=0; i<256; ++i) {
      const double m=value.mixture[i],b=value.bass[i],remaining=float(value.mixture[i]-value.bass[i]);
      current[0]+=m*m; current[1]+=b*b; current[2]+=remaining*remaining;
    }
    const auto clamp=[](double x) { return std::clamp(x,0.,1.); };
    const double m=std::sqrt(total[0]/(16*256)), b=std::sqrt(total[1]/(16*256)), r=std::sqrt(total[2]/(16*256));
    const double denom=std::max(m,1e-8);
    const float gate=float(clamp((b/denom-.02)/.08)*clamp((r/denom-.02)/.08)*clamp((m-.002)/.008));
    for (int k=0;k<hop;++k) value.gate[k]=previousGate_+(gate-previousGate_)*fade_[k];
    previousGate_=gate; powers_[position_]=current; position_=(position_+1)%16;
  }
};

std::vector<int> cores(const std::string& s) {
  std::istringstream in(s); std::vector<int> result; std::string token;
  while (std::getline(in,token,',')) result.push_back(std::stoi(token));
  require(result.size()==5 || result.size()==6,"Supply CPU IDs for the coordinator and its workers");return result;
}

std::vector<Wave> readWave(const char* path,size_t frames) {
  require(frames>0 && frames<44100*60,"Probe recording must be shorter than one minute");
  std::ifstream in(path,std::ios::binary|std::ios::ate);
  require(in.good() && size_t(in.tellg())==2*frames*sizeof(float),"Incorrect stereo probe file size");
  in.seekg(0);std::vector<float> planar(frames*2);
  in.read(reinterpret_cast<char*>(planar.data()),std::streamsize(planar.size()*sizeof(float)));
  require(in.good(),"Cannot read the stereo recording");
  std::vector<Wave> chunks((frames+127)/128);
  for (size_t i=0;i<frames;++i) for (int c=0;c<2;++c) {
    const float x=planar[c*frames+i];require(std::isfinite(x),"Nonfinite recording");
    chunks[i/128][c*128+i%128]=x;
  }
  return chunks;
}

void parity(Engine& engine, const std::vector<Wave>& chunks, int frames, const char* path, int blockHops=1) {
  require(blockHops>0 && blockHops<=4, "Unsupported callback width");
  std::vector<Stems> baseline;
  Wave silence{};
  Stems row{};
  const int ticks=int(chunks.size())+engine.delay();
  for (int attempt=0; attempt<2; ++attempt) {
    engine.reset();
    for (int block=0; block<ticks; block+=blockHops) {
      for (int k=0; k<blockHops; ++k) {
        const int j=block+k;
        engine.tick(j<int(chunks.size()) ? chunks[j] : silence,std::clamp(frames-j*hop,0,hop),row);
        const int physical=j-engine.delay();
        const bool valid=physical>=0 && physical<int(chunks.size());
        for (int i=0; i<256; ++i) {
          const float target=valid ? chunks[physical][i] : 0.f;
          require(row[3][i]==target-((row[0][i]+row[1][i])+row[2][i]),"Incorrect physical mixture residual");
          if (physical<0) for (const auto& stem:row) require(stem[i]==0.f,"Invalid pre-roll");
        }
        if (valid) {
          if (!attempt) baseline.push_back(row);
          else require(row==baseline[physical],"Transport reset changed output");
        }
      }
    }
  }
  require(baseline.size()==chunks.size(),"Missing physical output hop");
  std::ofstream out(path,std::ios::binary|std::ios::trunc);
  for (const auto& block:baseline) out.write(reinterpret_cast<const char*>(block.data()),sizeof(block));
  require(out.good(),"Cannot save parity output");
}

void benchmark(Engine& engine,const std::vector<Wave>& waves,int warm,int length,const char* file,int blockHops=1) {
  require(blockHops>0 && blockHops<=4 && warm>0 && length>0 && warm%blockHops==0 && length%blockHops==0,"Invalid callback geometry");
  require(size_t(warm+length)<=waves.size(),"Insufficient timing audio");
  Stems output{};engine.reset();
  for (int i=0;i<warm;++i) engine.tick(waves[i],hop,output);
  std::vector<std::array<int64_t,3>> rows(length/blockHops);
  const auto origin=Time::now()+std::chrono::milliseconds(3);
  for (int i=0;i<length;i+=blockHops) {
    const auto arrival=origin+std::chrono::nanoseconds(int64_t(i)*128000000000LL/44100);
    std::this_thread::sleep_until(arrival);
    const auto start=Time::now();
    for (int j=0;j<blockHops;++j) engine.tick(waves[warm+i+j],hop,output);
    const auto finish=Time::now();
    auto ns=[](auto duration) { return std::chrono::duration_cast<std::chrono::nanoseconds>(duration).count(); };
    rows[i/blockHops]={ns(start-arrival),ns(finish-start),ns(finish-arrival)};
  }
  std::ofstream out(file);
  out<<"start_late_ns,work_ns,completion_ns\n";
  for (const auto& row:rows) out<<row[0]<<','<<row[1]<<','<<row[2]<<'\n';
  require(out.good(),"Cannot save timing trace");
}
} // namespace

int main(int argc,char** argv) {
  try {
    const char* donor=nullptr;
    if (argc>=3 && std::string(argv[2]).rfind("vocal_",0)==0) {
      require(argc>=11,"Provide the trained vocal donor after all callback arguments");
      donor=argv[--argc];
    }
    require(argc>=10 && argc<=13,"Use parity|timing schedule partitions audio.bin frames gain cpu_ids output expected_ort [warm measured] [hops_per_callback] [vocal_graph]");
    const auto pinned=cores(argv[7]);pin(pinned[0]);
    require(std::string(OrtGetApiBase()->GetVersionString())==argv[9],"Unexpected ONNX Runtime");
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING,"conditioned-worker-benchmark");Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1);options.SetInterOpNumThreads(1);options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    options.AddConfigEntry("session.intra_op.allow_spinning","0");options.AddConfigEntry("session.inter_op.allow_spinning","0");
    options.AddConfigEntry("mlas.disable_kleidiai","1");
    const int frames=std::stoi(argv[5]);auto waves=readWave(argv[4],frames);
    Engine model(env,options,argv[3],argv[2],std::stof(argv[6]),pinned,donor);
    if (std::string(argv[1])=="parity" && (argc==10 || argc==11)) parity(model,waves,frames,argv[8],argc==11 ? std::stoi(argv[10]) : 1);
    else if (std::string(argv[1])=="timing" && (argc==12 || argc==13)) benchmark(model,waves,std::stoi(argv[10]),std::stoi(argv[11]),argv[8],argc==13 ? std::stoi(argv[12]) : 1);
    else throw std::runtime_error("Invalid benchmark stage");
    return 0;
  } catch (const std::exception& error) { std::cerr<<error.what()<<'\n';return 1; }
}
