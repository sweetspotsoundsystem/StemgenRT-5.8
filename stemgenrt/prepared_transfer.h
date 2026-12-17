// Streaming inference for the centered, doubly protected file transfer.
// The first-stage estimates and dry audio must refer to the same file samples.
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
namespace prepared {

class Transfer {
 public:
  static constexpr int step = 512;
  static constexpr int delay = 3072;
  static constexpr int inputs = 2 * step;
  static constexpr int outputs = 4 * inputs;
  static constexpr int state_size = 135177;
  static constexpr int parameter_count = 19384;
  static constexpr int blob_size = parameter_count + 2048 + 128 * 3 + step;

  // The five state arrays use the same order as the one-block ONNX graph.
  using State = std::array<float, state_size>;
  using Blob = std::array<float, blob_size>;

  // Load the exact file written by prepared_transfer_export.py off the audio
  // thread. Verify the file's SHA-256 against the export receipt separately.
  static Blob read(std::istream& source) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    constexpr char tag[] = "SGRT-PROTECTED1\n";
    const std::uint16_t one = 1;
    if (*reinterpret_cast<const unsigned char*>(&one) != 1)
      throw std::runtime_error("A little-endian host is required");
    char header[sizeof(tag) - 1];
    Blob data;
    if (!source.read(header, sizeof(header)) || std::memcmp(header, tag, sizeof(header)) ||
        !source.read(reinterpret_cast<char*>(data.data()), blob_size * sizeof(float)) ||
        source.peek() != std::char_traits<char>::eof() || source.bad())
      throw std::runtime_error("Invalid prepared transfer file");
    return data;
  }

 private:
  static constexpr int n = 2048, bins = n / 2, bands = 128;
  static constexpr int carrier = 10 * delay;
  static constexpr int history = carrier + 3 * bins * 16;
  static constexpr int allowance = history + 9 * bands * 32;
  static constexpr int overlap = allowance + 9;
  static_assert(overlap + 6 * delay == state_size);

  // Store the matrices input-major so each input scales a consecutive row.
  Blob blob_;
  State state_{};
  struct Pair {
    double re, im;
  };
  std::array<int, n> reverse_{};
  std::array<Pair, bins> roots_{};
  std::array<Pair, n> work_{};
  std::array<float, bins * 16> spectrum_{};
  std::array<float, bins * 12> change_{};
  std::array<float, bands * 32> features_{}, first_{}, current_{}, merged_{};
  std::array<float, bands * 24> filter_{};
  std::array<float, n> frame_{};
  std::array<float, inputs> original_{}, proposal_{}, protected_{};
  std::array<float, 3> gate_{};

  const float* window() const noexcept { return blob_.data() + parameter_count; }
  const float* positions() const noexcept { return window() + n; }
  const float* taper() const noexcept { return positions() + bands * 3; }

  static int width(int band) noexcept {
    constexpr int widths[] = {1, 3, 8, 20};
    return widths[band / 32];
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

  void spectra(const float* stems) noexcept {
    const float* w = window();
    for (int source = 0; source < 4; ++source) {
      const float* prior = state_.data() + source * 2 * delay + 3 * step;
      const float* fresh = stems + source * inputs;
      for (int t = 0; t < 3 * step; ++t)
        work_[reverse_[t]] = {prior[t] * w[t], prior[t + delay] * w[t]};
      for (int t = 0; t < step; ++t) {
        const float weight = w[3 * step + t];
        work_[reverse_[3 * step + t]] = {fresh[t] * weight, fresh[t + step] * weight};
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
    }
  }

  void analyze() noexcept {
    constexpr float eps = 1.e-10f;
    std::array<double, 4> sums{};
    // Each bin contributes four powers, four side powers and six complex
    // pair products. Preserve the channel order of the reference filter.
    int bin = 0;
    for (int g = 0; g < bands; ++g) {
      float* u = features_.data() + 32 * g;
      std::fill_n(u, 20, 0.f);
      const int count = width(g);
      for (int t = 0; t < count; ++t, ++bin) {
        const float* s = spectrum_.data() + 16 * bin;
        int pair = 0;
        for (int i = 0; i < 4; ++i) {
          const float* p = s + 4 * i;
          const float power = p[0]*p[0] + p[1]*p[1] + p[2]*p[2] + p[3]*p[3];
          u[i] += power;
          sums[i] += power;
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
    const float floor = all * 1.e-4f + eps;
    for (int g = 0; g < bands; ++g) {
      float* u = features_.data() + 32 * g;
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

  template<int groups, int channels = 32>
  static void dense(const float* matrix, const std::array<const float*, groups>& src,
                    float* dst, const float* skip = nullptr) noexcept {
    alignas(64) float acc[channels];
    std::copy_n(matrix + groups * 32 * channels, channels, acc);
    for (int g = 0; g < groups; ++g) {
      if (!src[g]) continue;
      const float* row = matrix + g * 32 * channels;
      for (int i = 0; i < 32; ++i, row += channels)
        for (int j = 0; j < channels; ++j)
          acc[j] += src[g][i] * row[j];
    }
    for (int j = 0; j < channels; ++j) {
      const float x = acc[j];
      if constexpr (channels == 24) {
        dst[j] = .60f * std::tanh(x);
      } else {
        dst[j] = (skip ? skip[j] : 0.f) + x / (1.f + std::exp(-x));
      }
    }
  }

  void weights() noexcept {
    const float* first = blob_.data();
    const float* adjacent = first + 33 * 32;
    const float* temporal = adjacent + 97 * 32;
    const float* merge = temporal + 225 * 32;
    const float* wide = merge + 65 * 32;
    const float* out = wide + 161 * 32;
    constexpr int stride = bands * 32;
    float* past = state_.data() + history;
    for (int i = 0; i < stride; i += 32)
      dense<1>(first, {features_.data()+i}, first_.data()+i);

    for (int i = 0; i < stride; i += 32) {
      const float* middle = first_.data()+i;
      dense<3>(adjacent, {i ? middle-32 : nullptr, middle, i+32 < stride ? middle+32 : nullptr},
               current_.data()+i, middle);
      const float* start = past + 3*stride + i;
      const float* center = start + 3*stride;
      alignas(64) float joint[32];
      dense<7>(temporal, {start, start+stride, start+2*stride, center, start+4*stride,
                           start+5*stride, current_.data()+i}, joint);
      dense<2>(merge, {center, joint}, merged_.data()+i, center);
    }
    slide(past, 9*stride, current_.data(), stride);
    for (int g = 0; g < bands; ++g) {
      auto read = [this](int i) -> const float* {
        return i < 0 || i >= bands ? nullptr : merged_.data() + 32*i;
      };
      alignas(64) float v[32];
      dense<5>(wide, {read(g-9), read(g-3), read(g), read(g+3), read(g+9)}, v, read(g));
      dense<1,24>(out, {v}, filter_.data() + 24*g);
    }
  }

  void transfer() noexcept {
    const float* gate = state_.data() + allowance;
    int bin = 0;
    for (int g = 0; g < bands; ++g) {
      for (int t = 0; t < width(g); ++t, ++bin) {
        const float* z = state_.data() + carrier + bin*16;
        for (int k = 0; k < 3; ++k) {
          const float* w = filter_.data() + g*24 + 8*k;
          float* y = change_.data() + (k*bins + bin)*4;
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
    slide(state_.data() + carrier, 3 * bins * 16, spectrum_.data(), bins * 16);
    slide(state_.data() + allowance, 9, gate_.data(), 3);
  }

  void synthesize(int k) noexcept {
    // Reassemble a complex spectrum whose inverse is left + i * right.
    const float* s = change_.data() + k*bins*4;
    work_[0] = {s[0], s[2]};
    work_[reverse_[bins]] = {0, 0};
    for (int j = 1; j < bins; ++j) {
      const double a = s[j*4], b = s[j*4+1], c = s[j*4+2], d = s[j*4+3];
      work_[reverse_[j]] = {a-d, b+c};
      work_[reverse_[n-j]] = {a+d, c-b};
    }
    transform(true);
    for (int ch = 0; ch < 2; ++ch) {
      for (int j = 0; j < n; ++j) {
        const double value = ch ? work_[j].im : work_[j].re;
        frame_[j] = static_cast<float>(value / n) * (window()[j] / 1.5f);
      }
      const int channel = 2*k+ch;
      float* tail = state_.data() + overlap + channel * delay;
      const float* dry_stem = state_.data() + channel * delay;
      for (int i = 0; i < step; ++i) {
        const float change = ((frame_[i]+tail[i])+tail[step+i])+tail[3*step+i];
        original_[ch*step+i] = dry_stem[i];
        proposal_[ch*step+i] = dry_stem[i] + change;
      }
      for (int part = 1; part <= 3; ++part) {
        slide(tail, part*step, frame_.data()+part*step, step);
        tail += part*step;
      }
    }
  }

  // Project each completed stereo proposal into the intersection of the
  // two balls used in training. Accumulate distances in double precision.
  void protect(const float* dry, float* out) noexcept {
    const auto& p = original_;
    const auto& q = proposal_;
    double quiet=0, solo=0, energy=0, proposed=0, residual=0, px=0, qx=0;
    for (int i = 0; i < inputs; ++i) {
      const double x = dry[i], a = p[i], b = q[i], w = taper()[i%step];
      quiet += w*a*a;
      solo += w*(a-x)*(a-x);
      energy += w*x*x;
      proposed += w*b*b;
      residual += w*(b-x)*(b-x);
      px += w*a*x;
      qx += w*b*x;
    }
    double factor = radius(proposed, quiet);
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
      if (sum > quiet) {
        const double proj = px/std::max(1.e-18, energy);
        const double request = qx/std::max(1.e-18, energy);
        double limit = 0, actual = 0;
        for (int i = 0; i < inputs; ++i) {
          const double a = p[i]-proj*dry[i], b = q[i]-request*dry[i], w = taper()[i%step];
          limit += w*a*a;
          actual += w*b*b;
        }
        factor = radius(actual, limit);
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
    if (!(v <= tolerance*u && t <= tolerance*s)) std::copy_n(p.data(), inputs, out);
  }

  static double radius(double request, double budget) noexcept {
    return request <= budget ? 1. : std::sqrt(std::max(budget, 1.e-18) / std::max(request, 1.e-18));
  }

 public:
  explicit Transfer(const Blob& data) : blob_(data) {
    for (float x : blob_) if (!std::isfinite(x)) throw std::invalid_argument("Nonfinite transfer weights");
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

  // Provide contiguous, channel-major float buffers of 1024 dry samples,
  // 4096 input and 4096 output samples. All three buffers must be disjoint.
  void process(const float* dry, const float* stems, float* output) noexcept {
    spectra(stems);
    analyze();
    weights();
    transfer();
    std::array<float, inputs> reference;
    for (int ch = 0; ch < 2; ++ch)
      std::copy_n(state_.data()+(8+ch)*delay, step, reference.data()+ch*step);
    for (int k = 0; k < 3; ++k) {
      synthesize(k);
      protect(reference.data(), output + k*inputs);
    }
    for (int i = 0; i < inputs; ++i)
      output[3*inputs+i] = reference[i] - ((output[i]+output[inputs+i])+output[2*inputs+i]);
    for (int c = 0; c < 10; ++c) {
      const float* src = c < 8 ? stems+c*step : dry+(c-8)*step;
      slide(state_.data()+c*delay, delay, src, step);
    }
  }
};

}  // namespace prepared
}  // namespace stemgenrt
