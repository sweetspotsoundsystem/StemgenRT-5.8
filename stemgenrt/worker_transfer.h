// Live redistribution conditioned on the three workers' existing GRU states.
// Keep both state banks available until the current output has been emitted.
#pragma once

#include "hop_transfer.h"

namespace stemgenrt {
namespace worker {

class Transfer : private live::Transfer {
  using Core = live::Transfer;
  static constexpr int values = 192+160+192, hidden = 32, modulation = 4*24;
  static constexpr int extra = (2*values+1)*hidden + (hidden+1)*modulation;
  std::array<float,extra> weights_;
  bool blind_;

 public:
  using Core::step;
  using Core::added_delay;
  using Core::inputs;
  using Core::outputs;
  using Core::state_size;
  using Core::State;
  using Core::state;
  using Core::restore;
  using Core::clear;
  using Core::inline_alignment;
  using Core::inline_delay;
  using Core::emit_inline;
  static constexpr int parameter_count = Core::parameter_count + extra;
  static constexpr int blob_size = Core::blob_size + extra;
  using Blob = std::array<float,blob_size>;
  using Triplet = std::array<const float*,3>;

  // Load off the audio thread and check the export receipt separately.
  static Blob read(std::istream& source) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    constexpr char tag[] = "SGRT-WORKER-1\n";
    const std::uint16_t one = 1;
    if (*reinterpret_cast<const unsigned char*>(&one) != 1)
      throw std::runtime_error("A little-endian host is required");
    char header[sizeof(tag)-1];
    Blob data;
    if (!source.read(header, sizeof(header)) || std::memcmp(header, tag, sizeof(header)) ||
        !source.read(reinterpret_cast<char*>(data.data()), blob_size * sizeof(float)) ||
        source.peek() != std::char_traits<char>::eof() || source.bad())
      throw std::runtime_error("Invalid worker transfer file");
    return data;
  }

 private:
  static Core::Blob core(const Blob& data) {
    Core::Blob base;
    std::copy_n(data.data()+extra, Core::blob_size, base.begin());
    // The blind arm still sees the pending tails. Use the joint power rule.
    if (base.back() == 2.f) base.back() = 1.f;
    return base;
  }

  void condition(const Triplet& previous, const Triplet& current, float* mod) const noexcept {
    constexpr int widths[] = {192,160,192};
    const float* row = weights_.data();
    alignas(64) float h[hidden];
    std::copy_n(row+2*values*hidden, hidden, h);
    for (int delta = 0; delta < 2; ++delta)
      for (int k = 0; k < 3; ++k)
        for (int i = 0; i < widths[k]; ++i, row += hidden) {
          const float v = delta ? current[k][i]-previous[k][i] : current[k][i];
          for (int j = 0; j < hidden; ++j) h[j] += v * row[j];
        }
    row += hidden;
    std::copy_n(row+hidden*modulation, modulation, mod);
    for (int i = 0; i < hidden; ++i, row += modulation) {
      const float v = h[i] / (1.f + std::exp(-h[i]));
      for (int j = 0; j < modulation; ++j) mod[j] += v * row[j];
    }
    for (int j = 0; j < modulation; ++j) {
      const float v = std::tanh(mod[j]);
      mod[j] = ((j/24) & 1) ? .5f*v : 1.f+v;
    }
  }

 public:
  explicit Transfer(const Blob& data) : Core(core(data)), blind_(data.back()==2.f) {
    std::copy_n(data.begin(), extra, weights_.begin());
    for (float v : weights_)
      if (!std::isfinite(v)) throw std::invalid_argument("Invalid worker projection");
  }

  // Each triplet follows Drums, Bass, Vocals order. For both previous
  // and current, point to just the final global layer (192,160,192 floats)
  // in states 2,7,11. Consume the raw block with emit_inline exactly once.
  void process(const float* dry, const float* audio, const Triplet& stems, const Triplet& tails,
               const Triplet& previous, const Triplet& current, float* output) noexcept {
    alignas(64) float mod[modulation];
    if (!blind_) condition(previous,current,mod);
    apply(dry,audio,stems,tails,output,blind_ ? nullptr : mod);
  }

  // Live entry point. Output already uses 127 samples of alignment.
  void process_inline(const float* dry, const float* audio, const Triplet& stems, const Triplet& tails,
                      const float* drum_wave, const Triplet& previous, const Triplet& current,
                      float* output) noexcept {
    process(dry,audio,stems,tails,previous,current,output);
    emit_inline(audio,tails,drum_wave,output);
  }
};

}  // namespace worker
}  // namespace stemgenrt
