// One producer runs a grouped file separator. One audio thread reads
// copied hops in the file's own time base. Each deck owns its own queue.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>

namespace stemgenrt {
namespace file_deck {

using Index = std::int64_t;
constexpr Index hop = 128;
static_assert(std::atomic<Index>::is_always_lock_free, "Use lock-free 64-bit counters");

// Input and output positions are hop indices relative to the prepared cue.
// File samples outside input_samples are zero padding. Each job runs one
// complete group, including any required flush at the end of the file.
struct Job {
  Index input;
  Index input_samples;
  Index output;
  Index skip;
  Index count;
};

enum class Status { ready, pending, expired, seek, invalid };

// Block is a fixed-size value containing all channels for one native hop.
// Keep every mutable operation on its designated thread. Create and
// destroy the deck while both threads are stopped.
template<class Block, std::size_t Group = 8>
class Deck {
  static_assert(Group > 0 && Group <= 32 && (Group & (Group - 1)) == 0);
  static_assert(std::is_trivially_copyable<Block>::value);
  static_assert(std::is_nothrow_default_constructible<Block>::value);
  static_assert(std::is_nothrow_copy_assignable<Block>::value);

  static constexpr Index group = static_cast<Index>(Group);
  const Index samples_;
  const Index length_;
  const Index history_;
  const Index lead_;
  const Index capacity_;
  std::unique_ptr<Block[]> audio_;

  // The consumer releases old slots only after finishing its copies.
  // The producer publishes complete groups only after writing the slots.
  alignas(64) std::atomic<Index> high_{0};
  alignas(64) std::atomic<Index> ready_{0};
  Index input_ = 0;  // Producer only.

  static Index hops(Index samples) {
    if (samples <= 0 || samples > std::numeric_limits<Index>::max() - group * hop)
      throw std::invalid_argument("Invalid number of stereo frames");
    return 1 + (samples - 1) / hop;
  }

  static Index capacity(Index history, Index lead) {
    if (history < 1 || lead < 1 ||
        history > std::numeric_limits<std::int32_t>::max() ||
        lead > std::numeric_limits<std::int32_t>::max())
      throw std::invalid_argument("History and lead must be positive hop counts");
    const auto size = history + lead + group - 1;
    if (static_cast<std::uint64_t>(size) > std::numeric_limits<std::size_t>::max() / sizeof(Block))
      throw std::length_error("Queue is too large");
    return size;
  }

  Block& slot(Index i) noexcept {
    return audio_[static_cast<std::size_t>(i % capacity_)];
  }

 public:
  // History includes the most recent requested hop. Lead counts desired
  // future hops. A group can overshoot its target by at most Group - 1.
  Deck(Index samples, Index history, Index lead)
      : samples_(samples), length_(hops(samples)), history_(history), lead_(lead),
        capacity_(capacity(history, lead)),
        audio_(std::make_unique<Block[]>(static_cast<std::size_t>(capacity_))) {}

  Index length() const noexcept { return length_; }
  Index slots() const noexcept { return capacity_; }
  Index valid_samples(Index i) const noexcept {
    if (i < 0 || i >= length_) return 0;
    return std::min(hop, samples_ - i * hop);
  }
  Index published() const noexcept { return ready_.load(std::memory_order_acquire); }

  // Producer only. An empty result means enough native audio is prepared.
  // Use an external worker wait policy with a bounded wake-up delay.
  std::optional<Job> next() const noexcept {
    const Index high = high_.load(std::memory_order_acquire);
    const Index first = input_ == 0 ? 0 : input_ - 1;
    if (first >= std::min(length_, high + lead_)) return std::nullopt;
    const Index skip = input_ == 0 ? 1 : 0;
    const Index count = std::min(length_ - first, group - skip);
    const Index real = std::clamp(samples_ - input_ * hop, Index{0}, group * hop);
    return Job{input_, real, first, skip, count};
  }

  // Producer only. Supply all Group output blocks in graph order, including
  // the initial delayed block. A stale or altered job leaves the queue intact.
  bool publish(const Job& job, const std::array<Block, Group>& blocks) noexcept {
    const auto wanted = next();
    if (!wanted || job.input != wanted->input ||
        job.input_samples != wanted->input_samples || job.output != wanted->output ||
        job.skip != wanted->skip || job.count != wanted->count) return false;
    for (Index j = 0; j < job.count; ++j)
      slot(job.output + j) = blocks[static_cast<std::size_t>(job.skip + j)];
    input_ += group;
    ready_.store(job.output + job.count, std::memory_order_release);
    return true;
  }

  // Consumer only. Include all taps and both sides of a loop seam in one
  // request. Repeated indices are allowed. Results are valid only on ready.
  // A miss clears the outputs. A pending request still advances demand.
  template<std::size_t N>
  Status read(const std::array<Index, N>& indices, std::array<Block, N>& result) noexcept {
    static_assert(N > 0);
    const auto bounds = std::minmax_element(indices.begin(), indices.end());
    const Index first = *bounds.first, last = *bounds.second;
    const Index high = high_.load(std::memory_order_relaxed);
    Status status = Status::invalid;
    if (first >= 0 && last < length_) {
      const Index end = std::max(high, last + 1);
      if (first < high - history_) {
        status = Status::expired;
      } else if (last >= high + lead_ || first < end - history_) {
        status = Status::seek;
      } else {
        if (last < published()) {
          for (std::size_t i = 0; i < N; ++i) result[i] = slot(indices[i]);
          status = Status::ready;
        } else {
          status = Status::pending;
        }
        // A producer observing end can fill indices below end + lead_ +
        // group - 1. At wrap, every overwritten index is below end - history_.
        if (end != high) high_.store(end, std::memory_order_release);
      }
    }
    if (status != Status::ready) result.fill(Block{});
    return status;
  }
};

}  // namespace file_deck
}  // namespace stemgenrt
