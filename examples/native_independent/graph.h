#pragma once

#include <onnxruntime_cxx_api.h>
#include "scheduling.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace native_graph {
using Clock = scheduling::Clock;
constexpr size_t kMaxCount = 6;
constexpr std::array<const char*, kMaxCount> inputs{
  "audio_chunk", "audio_history", "local_hidden", "global_hidden", "spectral_numerator_tail", "waveform_numerator_tail"};
constexpr std::array<const char*, kMaxCount> outputs{
  "separated_chunk", "next_audio_history", "next_local_hidden", "next_global_hidden", "next_spectral_numerator_tail", "next_waveform_numerator_tail"};
constexpr std::array<const char*, 14> combinedInputs{
  "audio_chunk", "drums_audio_history", "drums_local_hidden", "drums_global_hidden",
  "drums_spectral_numerator_tail", "drums_waveform_numerator_tail", "bass_audio_history",
  "bass_local_hidden", "bass_global_hidden", "bass_spectral_numerator_tail", "vocals_audio_history",
  "vocals_local_hidden", "vocals_global_hidden", "vocals_spectral_numerator_tail"};
constexpr std::array<const char*, 14> combinedOutputs{
  "separated_chunk", "next_drums_audio_history", "next_drums_local_hidden", "next_drums_global_hidden",
  "next_drums_spectral_numerator_tail", "next_drums_waveform_numerator_tail", "next_bass_audio_history",
  "next_bass_local_hidden", "next_bass_global_hidden", "next_bass_spectral_numerator_tail", "next_vocals_audio_history",
  "next_vocals_local_hidden", "next_vocals_global_hidden", "next_vocals_spectral_numerator_tail"};
inline void require(bool condition, const char* message) { if (!condition) throw std::runtime_error(message); }
inline size_t elements(const std::vector<int64_t>& shape) {
  return std::accumulate(shape.begin(), shape.end(), size_t{1}, std::multiplies<size_t>{});
}
inline double ms(Clock::duration elapsed) { return std::chrono::duration<double, std::milli>(elapsed).count(); }

struct Graph {
  Ort::Session session;
  size_t count = 0;
  std::string kind;
  std::vector<std::vector<float>> in, out;
  std::vector<Ort::Value> iv, ov;
  std::vector<float> delivered;
  std::vector<const char*> inputNames, outputNames;
  std::vector<std::string> partitionInputs, partitionOutputs;
  explicit Graph(Ort::Env& env, const char* path, const Ort::SessionOptions& options) : session(env, path, options) {
    count = session.GetInputCount();
    const bool combined = count >= 14 && count <= 17;
    const bool filtered = combined ? count >= 16 : count == 7 || count == 8;
    const size_t coreCount = count - (filtered ? 2 : 0);
    require((coreCount == 5 || coreCount == 6 || coreCount == 14 || coreCount == 15)
            && session.GetOutputCount() == count, "Expected a selected child or combined separation graph");
    Ort::AllocatorWithDefaultOptions allocator;
    const auto type = session.GetOutputTypeInfo(0);
    const auto audio = type.GetTensorTypeAndShapeInfo().GetShape();
    require(audio.size() == 4 && audio[0] == 1 && (audio[1] == 1 || audio[1] == 4)
            && audio[2] == 2 && audio[3] == 128, "Wrong source/audio geometry");
    const auto historyType = session.GetInputTypeInfo(1);
    const auto history = historyType.GetTensorTypeAndShapeInfo().GetShape();
    std::vector<int64_t> expectedHistory, expectedLocal, expectedGlobal;
    if (combined) {
      require(audio[1] == 4, "The combined graph must emit four stems");
      kind = "independent";
    } else if (coreCount == 6) {
      require(audio[1] == 1, "The waveform specialist has one output");
      const auto localType = session.GetInputTypeInfo(2);
      const auto local = localType.GetTensorTypeAndShapeInfo().GetShape();
      if (local == std::vector<int64_t>{2, 17, 80}) {
        kind = "bass";
        expectedHistory = {1, 2, 3968}; expectedLocal = {2, 17, 80}; expectedGlobal = {2, 1, 160};
      } else {
        require(history == std::vector<int64_t>{1, 2, 896}
                || history == std::vector<int64_t>{1, 2, 3968}, "Unsupported drums history geometry");
        kind = "drums";
        expectedHistory = history; expectedLocal = {2, 20, 96}; expectedGlobal = {2, 1, 192};
      }
    } else if (history == std::vector<int64_t>{1, 2, 3968}) {
      require(audio[1] == 1, "Long-analysis models must have one output");
      const auto localType = session.GetInputTypeInfo(2);
      const auto local = localType.GetTensorTypeAndShapeInfo().GetShape();
      expectedHistory = {1, 2, 3968};
      if (local == std::vector<int64_t>{2, 20, 96}) {
        kind = "vocals";
        expectedLocal = {2, 20, 96}; expectedGlobal = {2, 1, 192};
      } else {
        kind = "bass";
        expectedLocal = {2, 17, 80}; expectedGlobal = {2, 1, 160};
      }
    } else {
      kind = audio[1] == 1 ? "vocals" : "joint";
      expectedHistory = {1, 2, 896}; expectedLocal = {2, 20, 96}; expectedGlobal = {2, 1, 192};
    }
    std::vector<std::vector<int64_t>> inputShapes{
      {1, 2, 128}, expectedHistory, expectedLocal, expectedGlobal, {1, audio[1], 2, 128}};
    if (coreCount == 6) inputShapes.push_back({1, 1, 2, 128});
    if (combined) {
      require(history == std::vector<int64_t>{1, 2, 896}
              || history == std::vector<int64_t>{1, 2, 3968}, "Unsupported combined drums history geometry");
      const size_t bassEnd = coreCount == 15 ? 11 : 10;
      const auto vocalHistoryType = session.GetInputTypeInfo(bassEnd + (filtered ? 2 : 0));
      const auto vocalHistory = vocalHistoryType.GetTensorTypeAndShapeInfo().GetShape();
      require(vocalHistory == std::vector<int64_t>{1, 2, 896}
              || vocalHistory == std::vector<int64_t>{1, 2, 3968}, "Unsupported vocal history geometry");
      inputShapes = {{1, 2, 128}, history, {2, 20, 96}, {2, 1, 192},
        {1, 1, 2, 128}, {1, 1, 2, 128}, {1, 2, 3968}, {2, 17, 80}, {2, 1, 160},
        {1, 1, 2, 128}, vocalHistory, {2, 20, 96}, {2, 1, 192}, {1, 1, 2, 128}};
      inputNames.assign(combinedInputs.begin(), combinedInputs.end());
      outputNames.assign(combinedOutputs.begin(), combinedOutputs.end());
      if (coreCount == 15) {
        inputShapes.insert(inputShapes.begin() + 10, std::vector<int64_t>{1, 1, 2, 128});
        inputNames.insert(inputNames.begin() + 10, "bass_waveform_numerator_tail");
        outputNames.insert(outputNames.begin() + 10, "next_bass_waveform_numerator_tail");
      }
      if (filtered) {
        inputShapes.insert(inputShapes.begin() + bassEnd, {{1, 1}, {1, 2, 63}});
        inputNames.insert(inputNames.begin() + bassEnd, {"bass_readout_gain", "bass_readout_fir_history"});
        outputNames.insert(outputNames.begin() + bassEnd, {"next_bass_readout_gain", "next_bass_readout_fir_history"});
      }
    } else {
      inputNames.assign(inputs.begin(), inputs.begin() + coreCount);
      outputNames.assign(outputs.begin(), outputs.begin() + coreCount);
      if (filtered) {
        require(kind == "bass", "Only a Bass child can carry the correction history");
        inputShapes.insert(inputShapes.end(), {{1, 1}, {1, 2, 63}});
        inputNames.insert(inputNames.end(), {"readout_gain", "readout_fir_history"});
        outputNames.insert(outputNames.end(), {"next_readout_gain", "next_readout_fir_history"});
      }
      const auto firstState = session.GetInputNameAllocated(1, allocator);
      if (std::string(firstState.get()) == kind + "_audio_history") {
        partitionInputs.reserve(count - 1);
        partitionOutputs.reserve(count - 1);
        for (size_t i = 1; i < count; ++i) {
          partitionInputs.push_back(kind + "_" + inputNames[i]);
          partitionOutputs.push_back("next_" + partitionInputs.back());
          inputNames[i] = partitionInputs.back().c_str();
          outputNames[i] = partitionOutputs.back().c_str();
        }
      }
    }
    auto outputShapes = inputShapes;
    outputShapes[0] = audio;
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    in.resize(count); out.resize(count); iv.reserve(count); ov.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      auto inputName = session.GetInputNameAllocated(i, allocator);
      auto outputName = session.GetOutputNameAllocated(i, allocator);
      auto it = session.GetInputTypeInfo(i), ot = session.GetOutputTypeInfo(i);
      auto ii = it.GetTensorTypeAndShapeInfo(), oi = ot.GetTensorTypeAndShapeInfo();
      require(std::string(inputName.get()) == inputNames[i] && std::string(outputName.get()) == outputNames[i]
          && ii.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
          && oi.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
          && ii.GetShape() == inputShapes[i] && oi.GetShape() == outputShapes[i], "Selected architecture ABI differs");
      in[i].resize(elements(inputShapes[i])); out[i].resize(elements(outputShapes[i]));
      iv.push_back(Ort::Value::CreateTensor<float>(memory, in[i].data(), in[i].size(), inputShapes[i].data(), inputShapes[i].size()));
      ov.push_back(Ort::Value::CreateTensor<float>(memory, out[i].data(), out[i].size(), outputShapes[i].data(), outputShapes[i].size()));
    }
    delivered.resize(out[0].size());
  }
  double run(const float* audio, const Ort::RunOptions& options) {
    std::copy_n(audio, 256, in[0].data());
    const auto began = Clock::now();
    session.Run(options, inputNames.data(), iv.data(), count, outputNames.data(), ov.data(), count);
    const auto ended = Clock::now();
    for (size_t i = 1; i < count; ++i) std::copy(out[i].begin(), out[i].end(), in[i].begin());
    std::copy(out[0].begin(), out[0].end(), delivered.begin());
    return ms(ended - began);
  }
  void check() {
    for (size_t i = 0; i < count; ++i) {
      require(ov[i].GetTensorMutableData<float>() == out[i].data(), "ORT replaced an output buffer");
      for (float v : out[i]) require(std::isfinite(v), "Nonfinite output/state");
    }
  }
  size_t snapshotSize() const {
    size_t n = 0; for (const auto& tensor : out) n += tensor.size(); return n;
  }
  float* snapshot(float* destination) const {
    for (const auto& tensor : out) destination = std::copy(tensor.begin(), tensor.end(), destination);
    return destination;
  }
};
} // namespace native_graph
