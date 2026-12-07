// Native worker probe for independent DBV and physical residual Other. Not a DAW test.
#include <onnxruntime_cxx_api.h>
#include "scheduling.h"
#include "graph.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <dlfcn.h>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(__SSE2__)
#include <xmmintrin.h>
#endif

namespace {
using Clock = scheduling::Clock;
#if defined(__APPLE__)
constexpr const char* kPlatform = "macos";
#else
constexpr const char* kPlatform = "portable";
#endif
using native_graph::Graph;
void require(bool condition, const char* why) { if (!condition) throw std::runtime_error(why); }
double ms(Clock::duration value) { return std::chrono::duration<double, std::milli>(value).count(); }
double threadSeconds() {
  timespec ts{};
  require(clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) == 0, "Thread clock failed");
  return double(ts.tv_sec) + double(ts.tv_nsec) * 1e-9;
}
void disableDenormals() {
#if defined(__aarch64__)
  uint64_t fpcr = 0;
  asm volatile("mrs %0, fpcr" : "=r"(fpcr));
  fpcr |= uint64_t{1} << 24;
  asm volatile("msr fpcr, %0" : : "r"(fpcr));
#elif defined(__SSE2__)
  _mm_setcsr(_mm_getcsr() | 0x8040U);
#else
  throw std::runtime_error("Unsupported denormal-control architecture");
#endif
}
void stats(std::vector<double> values) {
  const double mean = std::accumulate(values.begin(), values.end(), 0.) / double(values.size());
  std::sort(values.begin(), values.end());
  auto percentile = [&](double fraction) {
    const double index = fraction * double(values.size() - 1);
    const auto a = static_cast<size_t>(index), b = std::min(a + 1, values.size() - 1);
    return values[a] + (index - double(a)) * (values[b] - values[a]);
  };
  std::cout << "{\"mean_ms\":" << mean << ",\"p50_ms\":" << percentile(.5)
    << ",\"p95_ms\":" << percentile(.95) << ",\"p99_ms\":" << percentile(.99)
    << ",\"p999_ms\":" << percentile(.999) << ",\"maximum_ms\":" << values.back()
    << ",\"mean_fraction_of_hop\":" << mean / (128000. / 44100.) << '}';
}
void writeFloats(const std::string& path, const std::vector<float>& values) {
  std::ofstream stream(path, std::ios::binary);
  require(bool(stream), "Cannot create output trace");
  stream.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size() * 4));
  stream.close();
  require(bool(stream), "Trace write failed");
}



} // namespace

int main(int argc, char** argv) {
  try {
    std::string mode = "qos", profilePrefix;
    uint64_t computationNs = 2000000;
    bool modeSet = false, budgetSet = false, profileSet = false;
    std::vector<const char*> arguments{argv[0]};
    for (int index = 1; index < argc; ++index) {
      const std::string argument = argv[index];
      if (!argument.starts_with("--")) {
        arguments.push_back(argv[index]);
        continue;
      }
      require(arguments.size() == 1, "Options must precede input paths");
      if (argument.starts_with("--scheduler=")) {
        require(!modeSet, "Repeated scheduler option");
        mode = argument.substr(12); modeSet = true;
      } else if (argument.starts_with("--cpu-budget-us=")) {
        require(!budgetSet, "Repeated CPU-budget option");
        const auto value = argument.substr(16);
        require(!value.empty() && std::all_of(value.begin(), value.end(),
                [](char c) { return c >= '0' && c <= '9'; }), "Invalid CPU budget");
        const auto microseconds = std::stoull(value);
        require(microseconds > 0 && microseconds < 2903, "CPU budget exceeds one hop");
        computationNs = microseconds * 1000; budgetSet = true;
      } else if (argument.starts_with("--profile=")) {
        require(!profileSet, "Repeated profile option");
        profilePrefix = argument.substr(10);
        require(!profilePrefix.empty(), "Empty profile destination");
        profileSet = true;
      } else {
        throw std::runtime_error("Unknown probe option");
      }
    }
    require(arguments.size() >= 8 && arguments.size() <= 10,
      "Usage: benchmark [--scheduler=qos|realtime|workgroup] [--cpu-budget-us=N] [--profile=PREFIX] INPUT.f32 WARMUP MEASURED check|measure|measure_repeat|check_combined|measure_combined samples.csv final.bin MODEL [MODEL MODEL]");
    require(!profileSet || arguments.size() == 8, "Profile one graph per diagnostic session");
    require(std::endian::native == std::endian::little && sizeof(float) == 4, "Require little-endian FP32");
    const int warmup = std::stoi(arguments[2]), measured = std::stoi(arguments[3]);
    const std::string action = arguments[4];
    const bool combined = action == "check_combined" || action == "measure_combined" || action == "measure_repeat_combined";
    const bool check = action == "check" || action == "check_combined";
    const bool repeatInput = action == "measure_repeat" || action == "measure_repeat_combined";
    require(check || action == "measure" || action == "measure_combined" || repeatInput, "Unknown action");
    require(warmup >= 16 && warmup <= 4096 && measured >= 64 && measured <= 200000, "Invalid bounded hop counts");
    require(!check || warmup + measured <= 4096, "Parity trace too large");
    require(std::string(OrtGetApiBase()->GetVersionString()) == "1.26.0", "Require pinned ORT 1.26.0");
    disableDenormals(); Clock::initialize(); scheduling::Scheduler::configureQos();
    Dl_info runtime{};
    require(dladdr(dlsym(RTLD_DEFAULT, "OrtGetApiBase"), &runtime) != 0 && runtime.dli_fname, "Cannot identify loaded runtime");
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "independent-stem-architecture-probe");
    Ort::SessionOptions options;
    options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    options.SetIntraOpNumThreads(1); options.SetInterOpNumThreads(1);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    options.AddConfigEntry("session.intra_op.allow_spinning", "0");
    options.AddConfigEntry("session.inter_op.allow_spinning", "0");
    options.AddConfigEntry("mlas.disable_kleidiai", "1");
    if (profileSet) options.EnableProfiling(profilePrefix.c_str());
    std::vector<std::unique_ptr<Graph>> graphs;
    for (size_t i = 7; i < arguments.size(); ++i)
      graphs.push_back(std::make_unique<Graph>(env, arguments[i], options));
    require(combined ? graphs.size() == 3 : graphs.size() == 1, "Declare one graph or the DBV assembly explicitly");
    if (combined) require(graphs[0]->kind == "drums" && graphs[1]->kind == "bass" && graphs[2]->kind == "vocals",
                          "Combined order must be the selected drums, bass, vocal architectures");
    std::array<float, 256> physicalHistory{}, other{};
    const size_t hops = static_cast<size_t>(warmup + measured);
    std::vector<float> audio(hops * 256);
    std::ifstream input(arguments[1], std::ios::binary);
    require(bool(input), "Cannot open synthetic input");
    size_t inputPeriodHops = 0;
    if (repeatInput) {
      input.seekg(0, std::ios::end);
      const auto bytes = input.tellg();
      require(bytes > 0 && bytes % 1024 == 0 && bytes <= 1024LL * 1024 * 512,
              "Repeated synthetic input must contain whole stereo hops and be at most 512 MiB");
      input.seekg(0, std::ios::beg);
      std::vector<float> period(static_cast<size_t>(bytes) / sizeof(float));
      input.read(reinterpret_cast<char*>(period.data()), bytes);
      require(bool(input) && std::all_of(period.begin(), period.end(), [](float x) { return std::isfinite(x); }),
              "Invalid repeated synthetic input");
      inputPeriodHops = period.size() / 256;
      for (size_t offset = 0; offset < audio.size(); offset += period.size())
        std::copy_n(period.data(), std::min(period.size(), audio.size() - offset), audio.data() + offset);
    } else {
      input.read(reinterpret_cast<char*>(audio.data()), static_cast<std::streamsize>(audio.size() * 4));
      require(bool(input), "Synthetic input is too short");
    }
    size_t snapshotSize = combined ? 512 : 0;
    for (const auto& graph : graphs) snapshotSize += graph->snapshotSize();
    std::vector<float> snapshot(snapshotSize), trace(check ? hops * snapshotSize : 0);
    std::vector<double> runTimes(measured), loopTimes(measured), cpuTimes(measured), lateness(measured), completion(measured), budgets(measured);
    uint64_t misses = 0, overBudget = 0;
    Ort::RunOptions runOptions;
    scheduling::Scheduler scheduler(mode, computationNs);
    scheduler.start();
    const auto epoch = Clock::now() + std::chrono::milliseconds(10);
    for (size_t hop = 0; hop < hops; ++hop) {
      const auto due = scheduling::arrival(epoch, hop), deadline = scheduling::arrival(epoch, hop + 1);
      scheduling::waitUntil(due);
      const double cpuBegan = threadSeconds();
      const auto began = Clock::now();
      scheduler.begin(due, deadline);
      double runMs = 0;
      for (auto& graph : graphs) runMs += graph->run(audio.data() + hop * 256, runOptions);
      if (combined) {
        for (size_t i = 0; i < 256; ++i)
          other[i] = physicalHistory[i] - ((graphs[0]->delivered[i] + graphs[1]->delivered[i]) + graphs[2]->delivered[i]);
        std::copy_n(audio.data() + hop * 256, 256, physicalHistory.data());
      }
      scheduler.finish();
      const auto ended = Clock::now();
      const double cpuEnded = threadSeconds();
      if (check || hop < static_cast<size_t>(warmup) || hop == hops - 1)
        for (auto& graph : graphs) graph->check();
      if (check) {
        float* next = trace.data() + hop * snapshotSize;
        for (const auto& graph : graphs) next = graph->snapshot(next);
        if (combined) {
          next = std::copy(other.begin(), other.end(), next);
          std::copy(physicalHistory.begin(), physicalHistory.end(), next);
        }
      }
      if (hop >= static_cast<size_t>(warmup)) {
        const auto i = hop - static_cast<size_t>(warmup);
        runTimes[i] = runMs; loopTimes[i] = ms(ended - began); cpuTimes[i] = 1000 * (cpuEnded - cpuBegan);
        lateness[i] = ms(began - due); completion[i] = ms(ended - due); budgets[i] = ms(deadline - due);
        misses += ended > deadline; overBudget += ended - began > deadline - due;
      }
    }
    scheduler.stop();
    float* next = snapshot.data();
    for (const auto& graph : graphs) next = graph->snapshot(next);
    if (combined) {
      for (float value : other) require(std::isfinite(value), "Nonfinite residual Other");
      next = std::copy(other.begin(), other.end(), next);
      std::copy(physicalHistory.begin(), physicalHistory.end(), next);
    }
    writeFloats(arguments[6], snapshot);
    if (check) writeFloats(std::string(arguments[6]) + ".trace", trace);
    std::ofstream samples(arguments[5]);
    samples.precision(12);
    samples << "hop,run_wall_ms,loop_wall_ms,thread_cpu_ms,start_lateness_ms,completion_from_arrival_ms,hop_budget_ms\n";
    for (int i = 0; i < measured; ++i)
      samples << i << ',' << runTimes[i] << ',' << loopTimes[i] << ',' << cpuTimes[i] << ',' << lateness[i] << ',' << completion[i] << ',' << budgets[i] << '\n';
    samples.close(); require(bool(samples), "Cannot write samples");
    std::cout.precision(12);
    std::cout << "{\"status\":\"completed\",\"paced\":true,\"condition\":" << std::quoted(mode)
      << ",\"graphs\":" << graphs.size()
      << ",\"profiled\":" << (profileSet ? "true" : "false")
      << ",\"requested_computation_ns\":" << computationNs
      << ",\"warmup_hops\":" << warmup << ",\"measured_hops\":" << measured << ",\"parity_trace\":" << (check ? "true" : "false")
      << ",\"physical_residual_other\":" << (combined ? "true" : "false")
      << ",\"input_repeated\":" << (repeatInput ? "true" : "false") << ",\"input_period_hops\":" << inputPeriodHops
      << ",\"graph_embedded_residual_other\":" << (graphs.size() == 1 && graphs[0]->kind == "independent" ? "true" : "false")
      << ",\"graph_alignment_samples\":128,\"host_queue_measured\":false"
      << ",\"runtime_platform\":" << std::quoted(kPlatform)
      << ",\"onnxruntime_version\":\"1.26.0\",\"loaded_runtime\":" << std::quoted(runtime.dli_fname)
      << ",\"intra_op_threads\":1,\"inter_op_threads\":1,\"spinning\":false,\"kleidiai\":false"
      << ",\"execution\":\"sequential\",\"provider\":\"CPU\",\"preallocated_tensors\":true"
      << ",\"initial_default_policy\":" << (scheduler.initial.isDefault ? "true" : "false")
      << ",\"final_default_policy\":" << (scheduler.final.isDefault ? "true" : "false")
      << ",\"workgroup_interval_starts\":" << scheduler.intervalStarts
      << ",\"workgroup_interval_finishes\":" << scheduler.intervalFinishes
      << ",\"initial_policy\":{\"period_ticks\":" << scheduler.initial.period
      << ",\"computation_ticks\":" << scheduler.initial.computation
      << ",\"constraint_ticks\":" << scheduler.initial.constraint
      << ",\"preemptible\":" << (scheduler.initial.preemptible ? "true" : "false") << '}'
      << ",\"final_policy\":{\"period_ticks\":" << scheduler.final.period
      << ",\"computation_ticks\":" << scheduler.final.computation
      << ",\"constraint_ticks\":" << scheduler.final.constraint
      << ",\"preemptible\":" << (scheduler.final.preemptible ? "true" : "false") << '}'
      << ",\"mach_timebase_numer\":" << Clock::numer << ",\"mach_timebase_denom\":" << Clock::denom
      << ",\"deadline_misses\":" << misses << ",\"compute_over_budget\":" << overBudget << ",\"run\":";
    stats(runTimes); std::cout << ",\"loop\":"; stats(loopTimes); std::cout << ",\"thread_cpu\":"; stats(cpuTimes);
    std::cout << ",\"start_lateness\":"; stats(lateness); std::cout << ",\"completion\":"; stats(completion);
    std::cout << ",\"quality_measured\":false,\"plugin_deadlines_qualified\":false,\"operator_profiles\":[";
    if (profileSet) {
      Ort::AllocatorWithDefaultOptions allocator;
      for (size_t i = 0; i < graphs.size(); ++i) {
        const auto path = graphs[i]->session.EndProfilingAllocated(allocator);
        if (i) std::cout << ',';
        std::cout << std::quoted(path.get());
      }
    }
    std::cout << "]}\n";
    return 0;
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
