// Standalone C++17 checks for file_deck.h. Synthetic markers only.
#include "file_deck.h"

#include <atomic>
#include <iostream>
#include <string>
#include <thread>

namespace {
using namespace stemgenrt::file_deck;
using Marker = std::array<Index, 16>;

void require(bool ok, const char* reason) {
  if (!ok) throw std::runtime_error(reason);
}

Marker stamp(Index n) {
  Marker a{};
  for (std::size_t i = 0; i < a.size(); ++i)
    a[i] = (n + 2) * 31 + static_cast<Index>(i);
  return a;
}

template<std::size_t G>
std::array<Marker, G> predict(const Job& job) {
  std::array<Marker, G> group{};
  for (std::size_t i = 0; i < G; ++i)
    group[i] = stamp(job.input + static_cast<Index>(i) - 1);
  return group;
}

template<std::size_t G>
void fill(Deck<Marker, G>& deck) {
  while (auto j = deck.next()) require(deck.publish(*j, predict<G>(*j)), "Lost job");
}

template<std::size_t G>
void sequential(Index frames) {
  Deck<Marker, G> deck(frames, 5, 3);
  const Index length = (frames + hop - 1) / hop;
  require(deck.slots() == 5 + 3 + static_cast<Index>(G) - 1 && deck.length() == length, "Geometry");
  require(deck.valid_samples(-1) == 0 && deck.valid_samples(length) == 0, "File limits");
  Index input = 0, output = 0, consumed = 0, valid = 0;
  for (Index i = 0; i < length; ++i) {
    while (auto j = deck.next()) {
      require(j->input == input && j->output == output, "Noncontiguous");
      require(j->input_samples == std::clamp(frames - input * hop, Index{0},
                                            static_cast<Index>(G * hop)), "Padding");
      require(j->skip == (input == 0 ? 1 : 0), "Alignment");
      const auto blocks = predict<G>(*j);
      const auto before = deck.published();
      for (auto field : {&Job::input, &Job::input_samples, &Job::output, &Job::skip, &Job::count}) {
        Job changed = *j;
        ++(changed.*field);
        require(!deck.publish(changed, blocks) && before == deck.published(), "Altered job");
      }
      require(deck.publish(*j, blocks) && !deck.publish(*j, blocks), "Job replay");
      input += static_cast<Index>(G);
      consumed += j->input_samples;
      output += j->count;
      require(deck.published() == output && output <= i + 3 + static_cast<Index>(G) - 1,
              "Published range");
    }
    std::array<Marker, 2> got{};
    const Index prior = std::max(Index{0}, i - 4);
    require(deck.read({i, prior}, got) == Status::ready, "Unavailable marker");
    require(got[0] == stamp(i) && got[1] == stamp(prior), "Incorrect marker");
    valid += deck.valid_samples(i);
  }
  require(consumed == frames && valid == frames && output == length, "Wrong endpoint");
  require(input == (length / static_cast<Index>(G) + 1) * static_cast<Index>(G) && !deck.next(), "Missing or extra flush");
}

void boundaries() {
  using Limits = std::numeric_limits<Index>;
  for (auto args : std::array<std::array<Index, 3>, 8>{{
           {{-1, 1, 8}}, {{0, 1, 8}}, {{4, 0, 8}}, {{4, 1, 0}}, {{4, 1, -2}},
           {{Limits::max(), 1, 8}}, {{4, Limits::max(), 8}}, {{4, 1, Limits::max()}}}}) {
    bool failed = false;
    try { Deck<Marker> deck(args[0], args[1], args[2]); }
    catch (const std::invalid_argument&) { failed = true; }
    require(failed, "Invalid queue size accepted");
  }
  Deck<Marker> deck(1000 * hop, 5, 8);
  Deck<Marker> other(1000 * hop, 5, 8);
  const auto original = *deck.next();
  std::array<Marker, 2> got{}, zero{};
  auto bad = [&](Index a, Index b, Status s) {
    got.fill(stamp(1));
    require(deck.read({a, b}, got) == s && got == zero, "Wrong rejection or stale result");
  };
  bad(-1, 0, Status::invalid);
  bad(0, Limits::max(), Status::invalid);
  bad(1000, 1000, Status::invalid);
  bad(0, 5, Status::seek);
  bad(8, 8, Status::seek);
  // Simulate a worker that falls behind, including several complete wraps.
  for (Index i = 0; i <= 99; ++i) bad(i, i, Status::pending);
  require(deck.publish(original, predict<8>(original)), "Late job rejected");
  fill(deck);
  require(deck.published() >= 108 && deck.published() < 116, "Demand ignored");
  require(deck.read({99, 95}, got) == Status::ready && got[1] == stamp(95), "History");
  bad(94, 97, Status::expired);
  bad(96, 101, Status::seek);
  bad(108, 108, Status::seek);
  require(deck.read({95, 95}, got) == Status::ready, "Failure retired valid history");
  require(other.read({0, 0}, got) == Status::pending && got == zero, "Shared state");
}

void concurrent() {
  constexpr Index length = 140000;
  Deck<Marker> deck(length * hop, 23, 19);
  std::atomic<bool> stop{false}, failed{false};
  std::thread worker([&] {
    while (!stop.load()) {
      if (auto job = deck.next()) {
        if (!deck.publish(*job, predict<8>(*job))) {
          failed.store(true);
          break;
        }
      } else {
        std::this_thread::yield();
      }
    }
  });
  bool ok = true;
  std::array<Marker, 3> got{};
  for (Index i = 0; i < length && ok && !failed.load(); ++i) {
    const Index old = std::max(Index{0}, i - 22);
    const auto result = deck.read({i, old, i}, got);
    if (result == Status::pending) {
      ok = got == std::array<Marker, 3>{};
      std::this_thread::yield();
    } else {
      ok = result == Status::ready && got[0] == stamp(i) && got[1] == stamp(old) && got[0] == got[2];
    }
  }
  stop.store(true);
  worker.join();
  require(ok && !failed.load(), "Concurrent read failed");
  fill(deck);
  require(deck.read({length - 1, length - 2, length - 22}, got) == Status::ready &&
              got[2] == stamp(length - 22), "Incorrect tail");
}

template<std::size_t G>
void trace(Index frames, Index history, Index lead) {
  Deck<Marker, G> deck(frames, history, lead);
  std::array<Marker, 4> got{};
  Index jobs, a, b, c, d;
  while (std::cin >> jobs >> a >> b >> c >> d) {
    for (Index j = 0; j < jobs; ++j) {
      const auto job = deck.next();
      if (!job) break;
      require(deck.publish(*job, predict<G>(*job)), "Publication failed");
    }
    auto result = deck.read({a, b, c, d}, got);
    std::cout << static_cast<int>(result) << ' ' << deck.published();
    for (auto& item : got) std::cout << ' ' << item.front() << ' ' << item.back();
    std::cout << '\n';
  }
}

template<std::size_t G>
void run(int argc, char** argv) {
  if (argc == 3 && std::string(argv[1]) == "sequence") {
    for (Index n = 1; n <= 3 * 128 * 32 + 1; n += 37) sequential<G>(n);
    for (Index n = 1; n <= 128; ++n) {
      sequential<G>(128 * n);
      sequential<G>(128 * n - 1);
      sequential<G>(128 * n + 1);
    }
  } else if (argc == 6 && std::string(argv[1]) == "trace") {
    trace<G>(std::stoll(argv[3]), std::stoll(argv[4]), std::stoll(argv[5]));
  } else {
    throw std::runtime_error("Expected sequence or trace");
  }
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string(argv[1]) == "bounds") {
      boundaries();
    } else if (argc == 2 && std::string(argv[1]) == "concurrent") {
      concurrent();
    } else {
      if (argc < 3) throw std::runtime_error("Missing group size");
      switch (std::stoi(argv[2])) {
        case 1: run<1>(argc, argv); break;
        case 2: run<2>(argc, argv); break;
        case 4: run<4>(argc, argv); break;
        case 8: run<8>(argc, argv); break;
        case 16: run<16>(argc, argv); break;
        case 32: run<32>(argc, argv); break;
        default: throw std::runtime_error("Unknown group size");
      }
    }
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
