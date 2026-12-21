// Keep the 512 spectrum and add 32 finer low-frequency coefficients from past calls.
// The state stores past data only. No queue, extra hop or second pass.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <cstdint>
#include <istream>
#include <limits>
#include <stdexcept>

namespace stemgenrt {
namespace lowband {

class Transfer {
 public:
  static constexpr int step = 128;
  static constexpr int added_delay = 0;
  static constexpr int inputs = 2 * step;
  static constexpr int outputs = 4 * inputs;
  static constexpr int state_size = 16240;
  static constexpr int parameter_count = 11280;
  static constexpr int blob_size = parameter_count + 512 + 48 * 3 + 272 * 64 + 2 * step + 1;

  // The last two state tensors of the single-hop ONNX graph, flattened in order.
  using State = std::array<float, state_size>;
  using Blob = std::array<float, blob_size>;

  // Load the exact file written by lowband_remix_export.py off the audio
  // thread. Verify the file's SHA-256 against the export receipt separately.
  static Blob read(std::istream& source) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    constexpr char tag[] = "SGRT-LOWBAND-1\n";
    const std::uint16_t one = 1;
    if (*reinterpret_cast<const unsigned char*>(&one) != 1)
      throw std::runtime_error("A little-endian host is required");
    char header[sizeof(tag) - 1];
    Blob data;
    if (!source.read(header, sizeof(header)) || std::memcmp(header, tag, sizeof(header)) ||
        !source.read(reinterpret_cast<char*>(data.data()), blob_size * sizeof(float)) ||
        source.peek() != std::char_traits<char>::eof() || source.bad())
      throw std::runtime_error("Invalid live transfer file");
    return data;
  }

 private:
  static constexpr int n = 512, bins = n / 2, bands = 48, channels = 24, spectrum_bins = bins + 32;
  static constexpr int prior_samples = 2 * step;
  static constexpr int summary_size = 65;
  static constexpr int channel_history = prior_samples + 14 * summary_size;
  static constexpr int history = 8 * channel_history;
  static_assert(history + 6 * bands * channels == state_size);
  static_assert((33+73+169+49+121+25)*channels == parameter_count);

  // Store the matrices input-major so each input scales a consecutive row.
  Blob blob_;
  State state_{};
  struct Pair {
    double re, im;
  };
  std::array<int, n> reverse_{};
  std::array<Pair, bins> roots_{};
  std::array<Pair, n> work_{};
  std::array<float, spectrum_bins * 16> spectrum_{};
  std::array<float, spectrum_bins * 12> change_{};
  std::array<float, bands * 32> features_{};
  std::array<float, bands * channels> first_{}, current_{}, merged_{};
  std::array<float, bands * 24> filter_{};
  std::array<float, inputs> original_{}, proposal_{}, protected_{};
  std::array<float, 3> gate_{}, confidence_{};
  std::array<float, outputs> emitted_{}, pending_{};

  const float* window() const noexcept { return blob_.data() + parameter_count; }
  const float* positions() const noexcept { return window() + n; }
  static constexpr int slot(int g) noexcept {
    // Stable sorting by physical center, with the short band first on a tie.
    constexpr int indices[bands] = {
      0, 5, 10, 12, 15, 17, 19, 22, 24, 25, 26, 27, 28, 29, 30, 31,
      32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
      1, 2, 3, 4, 6, 7, 8, 9, 11, 13, 14, 16, 18, 20, 21, 23
    };
    return indices[g];
  }

  const float* project_matrix() const noexcept { return positions()+bands*3; }
  const float* phase_matrix() const noexcept { return project_matrix()+step*64; }
  const float* back_matrix() const noexcept { return phase_matrix()+16*64; }
  const float* taper() const noexcept { return back_matrix()+64*step; }

  void narrow(int source, float gain) noexcept {
    float old_power = 0.f, power = 0.f;
    for (int ch = 0; ch < 2; ++ch) {
      const int channel = source*2+ch;
      float* memory = state_.data()+channel*channel_history+prior_samples;
      const float* now = emitted_.data()+channel*step;
      const float* incoming = pending_.data()+channel*step;
      alignas(64) float present[summary_size]{}, tail[64]{};
      for (int i = 0; i < step; ++i) {
        const float a = now[i], b = (incoming[i]*gain)*window()[3*step+i];
        const float* basis = project_matrix()+i*64;
        for (int k = 0; k < 64; ++k) {
          present[k] += basis[k]*a;
          tail[k] += basis[k]*b;
        }
        present[64] += a*a;
      }
      alignas(64) float rotated[64]{};
      float prev = 0.f;
      for (int j = 0; j < 16; ++j) {
        const float* v = j < 14 ? memory+j*summary_size : j == 14 ? present : tail;
        const float* phase = phase_matrix()+j*64;
        if (j < 14 && (mode() != 2 || j >= 12)) prev += v[64];
        for (int k = 0; k < 64; k += 2) {
          rotated[k] += v[k]*phase[k]-v[k+1]*phase[k+1];
          rotated[k+1] += v[k+1]*phase[k]+v[k]*phase[k+1];
        }
      }
      power += present[64];
      old_power += prev;
      for (int k = 0; k < 32; ++k) {
        float* low = spectrum_.data()+(bins+k)*16+channel*2;
        low[0] = .25f*rotated[2*k];
        low[1] = .25f*rotated[2*k+1];
      }
      slide(memory,14*summary_size,present,summary_size);
    }
    if (source < 3) {
      const float average = old_power/(mode() == 2 ? 2.f : 14.f);
      confidence_[source] = std::min(1.f, 4.f*power/(average+1.e-10f));
    }
  }

  void reconstruct(const float* low, int ch, float* contribution) const noexcept {
    std::fill_n(contribution, step, 0.f);
    for (int j = 0; j < 64; ++j) {
      const float point = low[4*(j/2)+ch*2+j%2];
      const float* row = back_matrix()+j*step;
      for (int i = 0; i < step; ++i) contribution[i] += point*row[i];
    }
  }

  static int width(int band) noexcept {
    constexpr int widths[] = {1, 3, 8, 20, 1, 3};
    return widths[band / 8];
  }

  static void slide(float* ptr, int length, const float* newest, int hop) noexcept {
    std::memmove(ptr, ptr + hop, sizeof(float) * (length - hop));
    std::copy_n(newest, hop, ptr + length - hop);
  }

  // Inputs go directly into bit-reversed slots. Pack left and right into the
  // real and imaginary parts so one complex transform covers a stereo pair.
  void transform(bool inverse) noexcept {
    for (int span = 2; span <= n; span *= 2) {
      const int half = span / 2;
      for (int block = 0; block < n; block += span) {
        for (int j = 0; j < half; ++j) {
          const auto w = roots_[j * (n / span)];
          const double s = inverse ? -w.im : w.im;
          const auto x = work_[block + j];
          const auto y = work_[block + j + half];
          const double a = w.re * y.re - s * y.im;
          const double b = w.re * y.im + s * y.re;
          work_[block + j] = {x.re + a, x.im + b};
          work_[block + j + half] = {x.re - a, x.im - b};
        }
      }
    }
  }

  int mode() const noexcept { return static_cast<int>(blob_.back()); }
  const float* divisor() const noexcept { return taper() + step; }

  void spectra() noexcept {
    double p = 0, q = 0;
    for (int i = 0; i < outputs; ++i) {
      p += static_cast<double>(emitted_[i]) * emitted_[i];
      q += static_cast<double>(pending_[i]) * pending_[i];
    }
    const float gain = static_cast<float>(std::min(1., std::sqrt(p / std::max(q, 1.e-12))));
    for (int source = 0; source < 4; ++source) {
      const float* previous = state_.data() + source * 2 * channel_history;
      const float* now = emitted_.data() + source * inputs;
      const float* rest = pending_.data() + source * inputs;
      for (int i = 0; i < prior_samples; ++i) {
        const float w = window()[i];
        work_[reverse_[i]] = {previous[i] * w, previous[i + channel_history] * w};
      }
      for (int i = 0; i < step; ++i) {
        work_[reverse_[2 * step + i]] = {now[i], now[i + step]};
        const float w = window()[3 * step + i];
        work_[reverse_[3 * step + i]] = {(rest[i] * gain) * w, (rest[i + step] * gain) * w};
      }
      transform(false);
      for (int k = 0; k < bins; ++k) {
        const auto x = work_[k], y = work_[(n - k) % n];
        float* p = spectrum_.data() + 16 * k + source * 4;
        p[0] = static_cast<float>(.5 * (x.re + y.re));
        p[1] = static_cast<float>(.5 * (x.im - y.im));
        p[2] = static_cast<float>(.5 * (x.im + y.im));
        p[3] = static_cast<float>(.5 * (y.re - x.re));
      }
      narrow(source, gain);
    }
  }

  void analyze() noexcept {
    constexpr float eps = 1.e-7f;
    std::array<double, 4> sums{};
    // Each bin contributes four powers, four side powers and six complex
    // pair products. Preserve the channel order of the reference filter.
    int bin = 0;
    for (int g = 0; g < bands; ++g) {
      float* u = features_.data() + 32 * slot(g);
      std::fill_n(u, 20, 0.f);
      const int count = width(g);
      for (int t = 0; t < count; ++t, ++bin) {
        const float* s = spectrum_.data() + 16 * bin;
        int pair = 0;
        for (int i = 0; i < 4; ++i) {
          const float* p = s + 4 * i;
          const float power = p[0]*p[0] + p[1]*p[1] + p[2]*p[2] + p[3]*p[3];
          u[i] += power;
          if (bin < bins) sums[i] += power;
          const float l = p[0]-p[2], r = p[1]-p[3];
          u[4+i] += .5f * (l*l + r*r);
          for (int j = i+1; j < 4; ++j, ++pair) {
            const float* q = s + 4 * j;
            u[8+pair] += p[0]*q[0] + p[1]*q[1] + p[2]*q[2] + p[3]*q[3];
            u[14+pair] += (p[1]*q[0] - p[0]*q[1]) + (p[3]*q[2] - p[2]*q[3]);
          }
        }
      }
      for (int j = 0; j < 20; ++j) u[j] /= count;
    }
    float level[4], rel[4];
    float all = 0.f;
    for (int j = 0; j < 4; ++j) {
      level[j] = static_cast<float>(sums[j] / bins);
      all += level[j];
    }
    for (int j = 0; j < 4; ++j) {
      rel[j] = std::sqrt(level[j] / (all + eps));
      if (j >= 3) continue;
      const float other = std::max(0.f, all - level[j]);
      const float receive = level[j] / (level[j] + .004f * all + eps);
      const float mixed = other / (other + .06f * all + eps);
      gate_[j] = std::sqrt(receive * mixed);
    }
    const float floor = all * 1.e-3f + eps;
    for (int g = 0; g < bands; ++g) {
      float* u = features_.data() + 32 * slot(g);
      // Copy the raw products before reusing those slots for the inputs.
      float raw[20], amplitude[4];
      std::copy_n(u, 20, raw);
      const float energy = raw[0] + raw[1] + raw[2] + raw[3];
      for (int j = 0; j < 4; ++j) {
        amplitude[j] = std::sqrt(raw[j] + floor);
        u[j] = std::sqrt(raw[j] / (energy + floor));
        u[4+j] = .25f * std::log1p(32.f * raw[j] / (floor + all));
        u[8+j] = raw[4+j] / (raw[j] + floor);
        u[24+j] = rel[j];
      }
      int pair = 0;
      for (int i = 0; i < 4; ++i) {
        for (int j = i+1; j < 4; ++j, ++pair) {
          const float scale = amplitude[i] * amplitude[j];
          u[12+pair] = raw[8+pair] / scale;
          u[18+pair] = raw[14+pair] / scale;
        }
      }
      u[28] = .25f * std::log1p(energy / (all + eps));
      std::copy_n(positions() + 3 * g, 3, u + 29);
    }
  }

  template<int groups, int stride_in = channels, bool output = false>
  static void dense(const float* matrix, const std::array<const float*, groups>& src,
                    float* dst, const float* skip = nullptr) noexcept {
    alignas(64) float acc[channels];
    std::copy_n(matrix + groups * stride_in * channels, channels, acc);
    for (int g = 0; g < groups; ++g) {
      if (!src[g]) continue;
      const float* row = matrix + g * stride_in * channels;
      for (int i = 0; i < stride_in; ++i, row += channels)
        for (int j = 0; j < channels; ++j)
          acc[j] += src[g][i] * row[j];
    }
    for (int j = 0; j < channels; ++j) {
      const float x = acc[j];
      if constexpr (output) {
        dst[j] = .60f * std::tanh(x);
      } else {
        dst[j] = (skip ? skip[j] : 0.f) + x / (1.f + std::exp(-x));
      }
    }
  }

  void weights() noexcept {
    const float* first = blob_.data();
    const float* adjacent = first + 33 * channels;
    const float* temporal = adjacent + 73 * channels;
    const float* merge = temporal + 169 * channels;
    const float* wide = merge + 49 * channels;
    const float* out = wide + 121 * channels;
    constexpr int stride = bands * channels;
    float* past = state_.data() + history;
    for (int g = 0; g < bands; ++g)
      dense<1,32>(first, {features_.data()+g*32}, first_.data()+g*channels);
    for (int i = 0; i < stride; i += channels) {
      const float* middle = first_.data()+i;
      dense<3>(adjacent, {i ? middle-channels : nullptr, middle, i+channels < stride ? middle+channels : nullptr},
               current_.data()+i, middle);
      const float* start = past + i;
      const float* center = current_.data()+i;
      alignas(64) float joint[channels];
      dense<7>(temporal, {start, start+stride, start+2*stride, start+3*stride,
                          start+4*stride, start+5*stride, center}, joint);
      dense<2>(merge, {center, joint}, merged_.data()+i, center);
    }
    slide(past, 6*stride, current_.data(), stride);
    for (int g = 0; g < bands; ++g) {
      auto read = [this](int i) -> const float* {
        return i < 0 || i >= bands ? nullptr : merged_.data() + channels*i;
      };
      alignas(64) float v[channels];
      dense<5>(wide, {read(g-5), read(g-2), read(g), read(g+2), read(g+5)}, v, read(g));
      dense<1,channels,true>(out, {v}, filter_.data() + 24*g);
    }
  }

  void transfer() noexcept {
    const float* gate = gate_.data();
    int bin = 0;
    for (int g = 0; g < bands; ++g) {
      for (int t = 0; t < width(g); ++t, ++bin) {
        const float* z = spectrum_.data() + bin*16;
        for (int k = 0; k < 3; ++k) {
          const float* w = filter_.data() + slot(g)*24 + 8*k;
          float* y = change_.data() + (k*spectrum_bins + bin)*4;
          for (int ch = 0; ch < 2; ++ch) {
            float aa = 0, bb = 0, ab = 0, ba = 0;
            for (int j = 0; j < 4; ++j) {
              const float* v = z + 4*j + 2*ch;
              aa += w[2*j] * v[0];
              bb += w[2*j+1] * v[1];
              ab += w[2*j] * v[1];
              ba += w[2*j+1] * v[0];
            }
            y[2*ch] = (aa-bb) * gate[k];
            y[2*ch+1] = (ab+ba) * gate[k];
          }
        }
      }
    }
  }

  void synthesize(int k) noexcept {
    // Reassemble a complex spectrum whose inverse is left + i * right.
    const float* s = change_.data() + k*spectrum_bins*4;
    work_[0] = {s[0], s[2]};
    work_[reverse_[bins]] = {0, 0};
    for (int j = 1; j < bins; ++j) {
      const double a = s[j*4], b = s[j*4+1], c = s[j*4+2], d = s[j*4+3];
      work_[reverse_[j]] = {a-d, b+c};
      work_[reverse_[n-j]] = {a+d, c-b};
    }
    transform(true);
    alignas(64) float sub[2][step];
    for (int c = 0; c < 2; ++c) reconstruct(s+bins*4,c,sub[c]);
    for (int i = 0; i < step; ++i) {
      const auto& pair = work_[i + 2 * step];
      for (int ch = 0; ch < 2; ++ch) {
        const int j = ch * step + i;
        original_[j] = emitted_[k * inputs + j];
        const float wide = static_cast<float>((ch ? pair.im : pair.re) / n);
        proposal_[j] = original_[j] + (wide+confidence_[k]*(4.f*sub[ch][i]));
      }
    }
  }

  // Project each completed stereo proposal into the intersection of the
  // two balls used in training. Accumulate distances in double precision.
  void protect(const float* dry, float* out) noexcept {
    const auto& p = original_;
    const auto& q = proposal_;
    double quiet=0, solo=0, energy=0, proposed=0, residual=0, px=0, qx=0;
    double full=0, base=0, gap=0;
    for (int i = 0; i < inputs; ++i) {
      const double x = dry[i], a = p[i], b = q[i], w = taper()[i%step];
      full += x*x;
      base += a*a;
      gap += (a-x)*(a-x);
      quiet += w*a*a;
      solo += w*(a-x)*(a-x);
      energy += w*x*x;
      proposed += w*b*b;
      residual += w*(b-x)*(b-x);
      px += w*a*x;
      qx += w*b*x;
    }
    // Use the same untapered physical evidence for the projection and final check.
    const double evidence = std::min(base,full-gap)/std::max(full,1.e-18);
    const double mix = std::clamp((evidence-1./16.)/(3./16.),0.,1.);
    const double fraction = mode()==0 ? 0. : mix*mix*(3.-2.*mix);
    const double extra = quiet*fraction;
    double factor = radius(proposed, quiet + extra);
    double budget = 0;
    for (int i = 0; i < inputs; ++i) {
      const double d = factor*q[i]-dry[i];
      budget += taper()[i%step]*d*d;
    }
    if (budget <= solo) {
      for (int i = 0; i < inputs; ++i) protected_[i] = static_cast<float>(factor*q[i]);
    } else {
      factor = radius(residual, solo);
      double sum = 0;
      for (int i = 0; i < inputs; ++i) {
        const double v = dry[i]+factor*(static_cast<double>(q[i])-dry[i]);
        protected_[i] = static_cast<float>(v);
        sum += taper()[i%step]*v*v;
      }
      if (sum > quiet + extra) {
        const double proj = (px + .5 * extra)/std::max(1.e-18, energy);
        const double request = qx/std::max(1.e-18, energy);
        double limit = 0, actual = 0;
        for (int i = 0; i < inputs; ++i) {
          const double a = p[i]-proj*dry[i], b = q[i]-request*dry[i], w = taper()[i%step];
          limit += w*a*a;
          actual += w*b*b;
        }
        factor = radius(actual, std::max(0., limit + extra * (1. - proj)));
        for (int i = 0; i < inputs; ++i)
          protected_[i] = static_cast<float>(proj*dry[i] + factor*(q[i]-request*dry[i]));
      }
    }
    double u=0,v=0,s=0,t=0;
    for (int i = 0; i < inputs; ++i) {
      out[i] = p[i] + taper()[i%step]*(protected_[i]-p[i]);
      const double a = p[i], b = out[i], x = dry[i];
      u += a*a;
      v += b*b;
      s += (a-x)*(a-x);
      t += (b-x)*(b-x);
    }
    constexpr double tolerance = 1.001151955538169;  // 0.005 dB
    if (!(v <= tolerance*u*(1.+fraction) && t <= tolerance*s)) std::copy_n(p.data(), inputs, out);
  }

  static double radius(double request, double budget) noexcept {
    return request <= budget ? 1. : std::sqrt(std::max(budget, 1.e-18) / std::max(request, 1.e-18));
  }

 public:
  explicit Transfer(const Blob& data) : blob_(data) {
    for (float x : blob_) if (!std::isfinite(x)) throw std::invalid_argument("Nonfinite transfer weights");
    if (blob_.back() != 0.f && blob_.back() != 1.f && blob_.back() != 2.f)
      throw std::invalid_argument("Unknown live transfer mode");
    for (int i = 0; i < step; ++i)
      if (!(divisor()[i] > 0.f)) throw std::invalid_argument("Invalid synthesis denominator");
    if (divisor()[0] != 1.f || taper()[0] != 0.f)
      throw std::invalid_argument("First output must be final at the previous call");
    const double pi = std::acos(-1.);
    for (int k = 0; k < bins; ++k) {
      const double angle = -2.*pi*k/n;
      roots_[k] = {std::cos(angle), std::sin(angle)};
    }
    for (int i = 1; i < n; ++i) reverse_[i] = (reverse_[i/2] >> 1) + (i%2)*bins;
  }

  void clear() noexcept { state_.fill(0.f); }
  const State& state() const noexcept { return state_; }
  bool restore(const State& previous) noexcept {
    for (float v : previous) if (!std::isfinite(v)) return false;
    state_ = previous;
    return true;
  }

  static constexpr int inline_alignment = step - 1;
  static constexpr int inline_delay = step + inline_alignment;

  // Call once after process(), or on the assembled release block. For
  // these exact workers the current waveform and spectral windows start
  // at zero, normalization starts at one and the correction starts at zero.
  // Use the newly returned states (spectral 3/8/12, waveform 4).
  static void emit_inline(const float* audio, const std::array<const float*,3>& tails,
                          const float* drum_wave, float* output) noexcept {
    for (int i = 0; i < 8; ++i) {
      float* channel = output + step*i;
      std::memmove(channel, channel+1, inline_alignment*sizeof(float));
    }
    for (int c = 0; c < 2; ++c) {
      const int j = c*step;
      const float d = tails[0][j]+drum_wave[j];
      const float b = tails[1][j], v = tails[2][j];
      float* last = output + j+inline_alignment;
      last[0] = d;
      last[inputs] = b;
      last[2*inputs] = v;
      last[3*inputs] = audio[j]-((d+b)+v);
    }
  }

  // All inputs are channel-major stereo arrays [2,128]. The aligned dry
  // block is the previous input. The new audio and numerator tails belong
  // to this same call. Output is [4,2,128] and must not overlap any input.
  void process(const float* dry, const float* audio,
               const std::array<const float*,3>& stems, const std::array<const float*,3>& tails,
               float* output) noexcept {
    for (int i = 0; i < inputs; ++i) {
      for (int k = 0; k < 3; ++k) {
        emitted_[k*inputs+i] = stems[k][i];
        pending_[k*inputs+i] = tails[k][i] / divisor()[i%step];
      }
      emitted_[3*inputs+i] = dry[i] - ((stems[0][i]+stems[1][i])+stems[2][i]);
      pending_[3*inputs+i] = audio[i] - ((pending_[i]+pending_[inputs+i])+pending_[2*inputs+i]);
    }
    spectra();
    analyze();
    weights();
    transfer();
    for (int k = 0; k < 3; ++k) {
      synthesize(k);
      protect(dry, output + k*inputs);
    }
    for (int i = 0; i < inputs; ++i)
      output[3*inputs+i] = dry[i] - ((output[i]+output[inputs+i])+output[2*inputs+i]);
    for (int c = 0; c < 8; ++c)
      slide(state_.data()+c*channel_history, prior_samples, emitted_.data()+c*step, step);
  }
};

}  // namespace lowband
}  // namespace stemgenrt
