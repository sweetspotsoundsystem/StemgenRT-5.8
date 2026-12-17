// Two prepared file decks, one worker per deck, one fixed-rate audio consumer.
// Construct and reset the mixer with all three threads stopped.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace stemgenrt {
namespace prepared {

template<std::size_t Depth = 8>
class Mixer {
 public:
  using Index = std::uint64_t;
  static_assert(Depth >= 2 && Depth <= 256, "Depth counts groups of 512 samples");
  static_assert(std::atomic<Index>::is_always_lock_free, "Lock-free 64-bit counters required");
  static constexpr int group = 512;
  static constexpr int hop = 128;
  using Gains = std::array<float, 2 * 4 * hop>;  // Deck, stem, output sample.
  using Rates = std::array<int, 2>;              // Source samples per output hop.
  using Stereo = std::array<float, 2 * hop>;    // Channel, output sample.
  using Block = std::array<float, 4 * 2 * group>;  // Stem, channel, source sample.

  struct Read {
    bool valid;
    unsigned missing;  // Bit d means deck d contributed silence for this call.
    std::array<Index, 2> published;
  };

 private:
  struct Lane {
    alignas(64) std::atomic<Index> ready{0};
    alignas(64) std::atomic<Index> retired{0};
    Index position = 0;  // Audio thread only, in source samples.
    alignas(64) std::array<Block, Depth> audio{};
  };
  Lane lanes_[2]{};

 public:
  Mixer() = default;
  Mixer(const Mixer&) = delete;
  Mixer& operator=(const Mixer&) = delete;

  // Clear sequence numbers while stopped. Old samples remain inaccessible.
  void clear() noexcept {
    for (auto& lane : lanes_) {
      lane.position = 0;
      lane.ready.store(0, std::memory_order_relaxed);
      lane.retired.store(0, std::memory_order_relaxed);
    }
  }

  // One worker owns each lane. Start at group zero after discarding model
  // delay. Advance in order even after an underrun to preserve model state.
  bool accepts(unsigned deck, Index sequence) const noexcept {
    if (deck >= 2) return false;
    const auto& lane = lanes_[deck];
    return lane.ready.load(std::memory_order_relaxed) == sequence &&
           sequence < lane.retired.load(std::memory_order_acquire) + Depth;
  }

  // Supply contiguous, finite Drums, Bass, Vocals, Other samples. The caller
  // may immediately reuse its buffer. A rejected write changes no state.
  bool publish(unsigned deck, Index sequence, const Block& block) noexcept {
    if (!accepts(deck, sequence)) return false;
    auto& lane = lanes_[deck];
    lane.audio[sequence % Depth] = block;
    lane.ready.store(sequence + 1, std::memory_order_release);
    return true;
  }

  // One audio consumer. Read the two ready counts once and never wait.
  // Invalid rates silence the entire hop and leave both positions unchanged.
  // At a valid rate, missing audio on one side never delays the other deck.
  Read mix(const Rates& rates, const Gains& gains, Stereo& output) noexcept {
    std::fill(output.begin(), output.end(), 0.0f);
    Read result{false, 0, {}};
    for (int d = 0; d < 2; ++d) {
      if (rates[d] < 64 || rates[d] > 192 ||
          lanes_[d].position > std::numeric_limits<Index>::max() - 192)
        return result;
      result.published[d] = lanes_[d].ready.load(std::memory_order_acquire);
    }
    result.valid = true;
    for (int d = 0; d < 2; ++d) {
      auto& lane = lanes_[d];
      const int step = rates[d];
      const Index start = lane.position;
      // Always include a guard sample, even at integral positions.
      const Index last = start + ((hop - 1) * step) / hop + 1;
      if (last / group < result.published[d]) {
        for (int j = 0; j < hop; ++j) {
          const int offset = j * step;
          const Index i = start + offset / hop;
          const float f = (offset % hop) * (1.0f / hop);
          const auto& a = lane.audio[(i / group) % Depth];
          const auto& b = lane.audio[((i + 1) / group) % Depth];
          for (int k = 0; k < 4; ++k) {
            const float gain = gains[(4 * d + k) * hop + j];
            for (int c = 0; c < 2; ++c) {
              const int base = (2 * k + c) * group;
              const float u = a[base + i % group];
              const float v = b[base + (i + 1) % group];
              output[c * hop + j] += (u + (v - u) * f) * gain;
            }
          }
        }
      } else {
        result.missing |= 1u << d;
      }
      lane.position = start + step;
      lane.retired.store(lane.position / group, std::memory_order_release);
    }
    return result;
  }
};

}  // namespace prepared
}  // namespace stemgenrt
