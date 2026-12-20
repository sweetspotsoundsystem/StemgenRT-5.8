// Combine spectral transfer and interpolated mid-side filters before projection.
// Keep both state banks available until the current output has been emitted.
#pragma once

#include "hop_transfer.h"

namespace stemgenrt {
namespace hybrid {

class Transfer : private live::Transfer {
  using Core = live::Transfer;
  static constexpr int values = 192+160+192, hidden = 96, taps = 17;
  static constexpr int columns = 4*taps, filters = 2*3*columns;
  static constexpr int parameters = (values+1)*hidden + (hidden+1)*filters;
  static constexpr int extra = parameters + columns + Core::step;
  std::array<float,extra> weights_;
  bool spectral_;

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
  static constexpr int parameter_count = Core::parameter_count + parameters;
  static constexpr int blob_size = Core::blob_size + extra;
  using Blob = std::array<float,blob_size>;
  using Triplet = std::array<const float*,3>;

  // Load off the audio thread and check the export receipt separately.
  static Blob read(std::istream& source) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    constexpr char tag[] = "SGRT-HYBRID-1\n";
    const std::uint16_t one = 1;
    if (*reinterpret_cast<const unsigned char*>(&one) != 1)
      throw std::runtime_error("A little-endian host is required");
    char header[sizeof(tag)-1];
    Blob data;
    if (!source.read(header, sizeof(header)) || std::memcmp(header, tag, sizeof(header)) ||
        !source.read(reinterpret_cast<char*>(data.data()), blob_size * sizeof(float)) ||
        source.peek() != std::char_traits<char>::eof() || source.bad())
      throw std::runtime_error("Invalid hybrid transfer file");
    return data;
  }

 private:
  static Core::Blob core(const Blob& data) {
    Core::Blob base;
    std::copy_n(data.data()+extra, Core::blob_size, base.begin());
    // The spectral arm still sees the pending tails. Use the joint power rule.
    if (base.back() == 2.f) base.back() = 1.f;
    return base;
  }

  void coefficients(const Triplet& summaries, float* out) const noexcept {
    constexpr int widths[] = {192,160,192};
    const float* row = weights_.data();
    alignas(64) float h[hidden];
    std::copy_n(row+values*hidden, hidden, h);
    for (int k = 0; k < 3; ++k)
      for (int i = 0; i < widths[k]; ++i, row += hidden) {
        const float v = summaries[k][i];
        for (int j = 0; j < hidden; ++j) h[j] += v * row[j];
      }
    row += hidden;
    std::copy_n(row+hidden*filters, filters, out);
    for (int i = 0; i < hidden; ++i, row += filters) {
      const float v = h[i] / (1.f + std::exp(-h[i]));
      for (int j = 0; j < filters; ++j) out[j] += v * row[j];
    }
    const float* scale = weights_.data()+parameters;
    for (int j = 0; j < filters; ++j) out[j] = std::tanh(out[j]) * scale[j%columns];
  }

  using Audio = std::array<float,outputs>;
  void motion(const State& prior, const Audio& current, const Audio& pending, float gain,
              const std::array<float,3>& gate, const Triplet& previous,
              const Triplet& next, float* out) const noexcept {
    constexpr int offsets[] = {-128,-64,-32,-16,-8,-4,-2,-1,0,1,2,4,8,16,32,64,128};
    const float* fade = weights_.data()+parameters+columns;
    alignas(64) float modes[2][4][3*step];
    // prior starts with [4,2,256]. Only its most recent 128 samples enter these taps.
    for (int k = 0; k < 4; ++k) {
      const float* p = prior.data()+k*2*inputs+step;
      const float* x = current.data()+k*inputs;
      const float* z = pending.data()+k*inputs;
      for (int i = 0; i < step; ++i) {
        modes[0][k][i] = .5f*(p[i]+p[inputs+i]);
        modes[1][k][i] = .5f*(p[i]-p[inputs+i]);
        modes[0][k][i+step] = .5f*(x[i]+x[step+i]);
        modes[1][k][i+step] = .5f*(x[i]-x[step+i]);
        const float a = z[i]*gain, b = z[step+i]*gain;
        modes[0][k][i+2*step] = .5f*(a+b);
        modes[1][k][i+2*step] = .5f*(a-b);
      }
    }
    alignas(64) float start[filters], end[filters];
    coefficients(previous,start);
    coefficients(next,end);
    for (int k = 0; k < 3; ++k) {
      alignas(64) float change[2][step];
      for (int side = 0; side < 2; ++side) {
        alignas(64) float first[step]{}, last[step]{};
        for (int src = 0; src < 4; ++src)
          for (int j = 0; j < taps; ++j) {
            const float* signal = modes[side][src]+step+offsets[j];
            const int index = (3*side+k)*columns+src*taps+j;
            const float a = start[index], b = end[index];
            for (int i = 0; i < step; ++i) {
              first[i] += signal[i]*a;
              last[i] += signal[i]*b;
            }
          }
        for (int i = 0; i < step; ++i)
          change[side][i] = (1.f-fade[i])*first[i]+fade[i]*last[i];
      }
      for (int i = 0; i < step; ++i) {
        out[i] = (change[0][i]+change[1][i])*gate[k];
        out[step+i] = (change[0][i]-change[1][i])*gate[k];
      }
      out += inputs;
    }
  }

 public:
  explicit Transfer(const Blob& data) : Core(core(data)), spectral_(data.back()==2.f) {
    std::copy_n(data.begin(), extra, weights_.begin());
    for (float v : weights_)
      if (!std::isfinite(v)) throw std::invalid_argument("Invalid hybrid filter bank");
    const float* fade = weights_.data()+parameters+columns;
    if (fade[0] != 0.f || fade[step-1] != 1.f || !std::is_sorted(fade,fade+step))
      throw std::invalid_argument("Invalid filter crossfade");
    for (int i = 0; i < columns; ++i) {
      const float v = weights_[parameters+i];
      if (v < 0.f || v > .35f) throw std::invalid_argument("Invalid coefficient limit");
    }
  }

  // Each triplet follows Drums, Bass, Vocals order. For both previous
  // and current, point to just the final global layer (192,160,192 floats)
  // in states 2,7,11. Consume raw output with emit_inline exactly once.
  void process(const float* dry, const float* audio, const Triplet& stems, const Triplet& tails,
               const Triplet& previous, const Triplet& current, float* output) noexcept {
    if (spectral_) {
      apply(dry,audio,stems,tails,output,nullptr);
      return;
    }
    alignas(64) float delta[3*inputs];
    with_waveform(dry,audio,stems,tails,output,nullptr,
      [&](const State& state, const Audio& x, const Audio& z, float gain,
          const std::array<float,3>& gate) noexcept -> const float* {
        motion(state,x,z,gain,gate,previous,current,delta);
        return delta;
      });
  }

  // Live entry point. Output already uses 127 samples of alignment.
  void process_inline(const float* dry, const float* audio, const Triplet& stems, const Triplet& tails,
                      const float* drum_wave, const Triplet& previous, const Triplet& current,
                      float* output) noexcept {
    process(dry,audio,stems,tails,previous,current,output);
    emit_inline(audio,tails,drum_wave,output);
  }
};

}  // namespace hybrid
}  // namespace stemgenrt
