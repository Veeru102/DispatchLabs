// Queries racing metric changes, meant to run under ThreadSanitizer (see CMakeLists.txt).
//
// Several reader threads query a RoutingService and a TDService while a writer streams
// changes into them: partial updates, full customizations and new forecasts. The writer's
// sequence is fixed in advance, so the metric of every version is known; every answer a
// reader gets must equal plain Dijkstra (or, time-dependent, a single-threaded router)
// under the metric of the version it reports, and the versions one reader sees must never
// go backwards. Both publication modes are run. ThreadSanitizer adds the other half: no
// data race on the way, whether or not it changed an answer this time.
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>

#include "cch.h"
#include "dijkstra.h"
#include "nested_dissection.h"
#include "service.h"
#include "td.h"

using namespace dispatch;

namespace {

std::atomic<int> failures{0};
std::atomic<std::uint64_t> answers{0};

// Readers must have seen the metric change under them, or nothing raced.
void saw(std::atomic<std::uint64_t>& most, std::uint64_t v) {
  std::uint64_t m = most.load();
  while (v > m && !most.compare_exchange_weak(m, v)) {
  }
  answers.fetch_add(1);
}

#define CHECK(cond, ...)                                          \
  do {                                                            \
    if (!(cond)) {                                                \
      std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);   \
      std::fprintf(stderr, __VA_ARGS__);                          \
      std::fprintf(stderr, "\n");                                 \
      if (failures.fetch_add(1) > 5) std::exit(1);                \
    }                                                             \
  } while (0)

// A grid with one-way and two-way streets: big enough that a customization takes a while.
Graph grid(std::mt19937& rng, NodeId side) {
  std::vector<std::vector<std::pair<NodeId, Weight>>> adj(side * side);
  for (NodeId r = 0; r < side; ++r) {
    for (NodeId c = 0; c < side; ++c) {
      const NodeId v = r * side + c;
      auto link = [&](NodeId w) {
        const int mode = static_cast<int>(rng() % 5);  // mostly two-way
        if (mode != 1) adj[v].push_back({w, 1 + rng() % 100});
        if (mode != 2) adj[w].push_back({v, 1 + rng() % 100});
      };
      if (c + 1 < side) link(v + 1);
      if (r + 1 < side) link(v + side);
    }
  }
  Graph g;
  g.first_out.push_back(0);
  for (auto& out : adj) {
    for (auto [w, x] : out) {
      g.head.push_back(w);
      g.weight.push_back(x);
    }
    g.first_out.push_back(static_cast<std::uint32_t>(g.head.size()));
  }
  return g;
}

Graph with_metric(Graph g, const std::vector<Weight>& w) {
  g.weight = w;
  return g;
}

std::vector<NodeId> order_of(const Graph& g, std::mt19937& rng) {
  std::vector<double> x(g.node_count()), y(g.node_count());
  const auto side = static_cast<NodeId>(std::sqrt(static_cast<double>(g.node_count())));
  for (NodeId v = 0; v < g.node_count(); ++v) {
    x[v] = v % side + (rng() % 100) / 1000.0;
    y[v] = static_cast<double>(v / side);
  }
  return nested_dissection_order(g, x, y, DissectionOptions{});
}

// The static service. writes[k] is the k-th write; version v has had v - 1 of them.
void check_static(const Graph& g, Publication mode, std::uint32_t seed) {
  std::mt19937 rng(seed);
  const std::uint32_t m = g.arc_count();
  struct Write {
    bool full;
    std::vector<std::uint32_t> arcs;
    std::vector<Weight> weights;
  };
  std::vector<std::vector<Weight>> metric{g.weight};
  std::vector<Write> writes;
  for (int k = 0; k < 40; ++k) {
    std::vector<Weight> next = metric.back();
    Write w;
    w.full = k % 5 == 4;
    if (w.full) {
      for (Weight& x : next) x = 1 + rng() % 100;
      w.weights = next;
    } else {
      for (int j = 0; j < 1 + static_cast<int>(rng() % 20); ++j) {
        const std::uint32_t a = rng() % m;
        const Weight x = rng() % 8 == 0 ? kInf : 1 + rng() % 300;  // some roads close
        w.arcs.push_back(a);
        w.weights.push_back(x);
        next[a] = x;
      }
    }
    writes.push_back(std::move(w));
    metric.push_back(std::move(next));
  }
  constexpr std::uint32_t kPairs = 40;
  std::vector<NodeId> sources(kPairs), targets(kPairs);
  for (std::uint32_t i = 0; i < kPairs; ++i) {
    sources[i] = rng() % g.node_count();
    targets[i] = rng() % g.node_count();
  }
  // truth[v - 1][i]: the answer under version v's metric.
  std::vector<std::vector<Weight>> truth;
  for (const auto& w : metric) {
    const Graph weighted = with_metric(g, w);
    Dijkstra d(weighted);
    std::vector<Weight> row(kPairs);
    for (std::uint32_t i = 0; i < kPairs; ++i) row[i] = d.distance(sources[i], targets[i]);
    truth.push_back(std::move(row));
  }

  RoutingService service(g, order_of(g, rng), g.weight, mode);
  std::atomic<bool> done{false};
  std::atomic<std::uint64_t> most{0};

  std::vector<std::thread> readers;
  for (int r = 0; r < 4; ++r) {
    readers.emplace_back([&, r] {
      std::mt19937 local(seed * 31 + r);
      std::uint64_t last = 0;
      std::vector<Weight> batch(kPairs);
      while (!done.load()) {
        const std::uint32_t i = local() % kPairs;
        std::uint64_t v;
        if (local() % 4 == 0) {
          // A batch: every entry must come from the one version reported.
          v = service.distances(sources.data(), targets.data(), kPairs, batch.data(), 2);
          for (std::uint32_t j = 0; j < kPairs; ++j) {
            CHECK(batch[j] == truth[v - 1][j], "seed %u: batch entry %u wrong at version %llu",
                  seed, j, static_cast<unsigned long long>(v));
          }
        } else {
          Weight d;
          v = service.distance(sources[i], targets[i], &d);
          CHECK(v >= 1 && v <= truth.size(), "seed %u: version %llu out of range", seed,
                static_cast<unsigned long long>(v));
          CHECK(d == truth[v - 1][i], "seed %u: %u -> %u at version %llu: %u, want %u", seed,
                sources[i], targets[i], static_cast<unsigned long long>(v), d, truth[v - 1][i]);
        }
        CHECK(v >= last, "seed %u: a reader saw versions go backwards", seed);
        last = v;
        saw(most, v);
      }
    });
  }
  for (const Write& w : writes) {
    WriteReport report = w.full ? service.customize(w.weights) : service.update(w.arcs, w.weights);
    CHECK(report.visible_ns >= report.asked_ns, "seed %u: write visible before asked", seed);
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
  done = true;
  for (std::thread& t : readers) t.join();
  CHECK(service.version() == writes.size() + 1, "seed %u: version count", seed);
  CHECK(most.load() > writes.size() / 2, "seed %u: readers saw only %llu versions", seed,
        static_cast<unsigned long long>(most.load()));
}

// The time-dependent service: forecasts replace each other while readers ask both ways.
void check_td_service(const Graph& g, Publication mode, std::uint32_t seed) {
  std::mt19937 rng(seed * 7 + 3);
  const std::uint32_t m = g.arc_count();
  struct Forecast {
    std::vector<Time> starts;
    std::vector<Weight> times;
    std::vector<std::uint8_t> closed;
  };
  std::vector<Forecast> forecasts;
  for (int k = 0; k < 12; ++k) {
    Forecast f;
    const std::uint32_t epochs = 1 + rng() % 4;
    f.starts.push_back(0);
    for (std::uint32_t e = 1; e < epochs; ++e) f.starts.push_back(f.starts.back() + 1 + rng() % 500);
    f.times.resize(std::size_t{epochs} * m);
    for (Weight& x : f.times) x = 1 + rng() % 200;
    f.closed.resize(m);
    for (auto& c : f.closed) c = rng() % 15 == 0;
    forecasts.push_back(std::move(f));
  }
  constexpr std::uint32_t kPairs = 24;
  std::vector<NodeId> sources(kPairs), targets(kPairs);
  std::vector<Time> when(kPairs);
  for (std::uint32_t i = 0; i < kPairs; ++i) {
    sources[i] = rng() % g.node_count();
    targets[i] = rng() % g.node_count();
    when[i] = static_cast<Time>(rng() % 3000);
  }
  // Version 1 is every arc closed; version k + 1 is forecasts[k - 1].
  std::vector<std::vector<Time>> arrive(forecasts.size() + 1), depart(forecasts.size() + 1);
  arrive[0].assign(kPairs, kNever);
  depart[0].assign(kPairs, kNoDeparture);
  for (std::uint32_t i = 0; i < kPairs; ++i) {
    if (sources[i] == targets[i]) {
      arrive[0][i] = when[i];
      depart[0][i] = when[i] + 5000;
    }
  }
  for (std::size_t k = 0; k < forecasts.size(); ++k) {
    TDRouter single(g);
    single.set_metric(forecasts[k].starts, forecasts[k].times, forecasts[k].closed);
    for (std::uint32_t i = 0; i < kPairs; ++i) {
      arrive[k + 1].push_back(single.dijkstra(sources[i], targets[i], when[i]));
      depart[k + 1].push_back(single.latest_departure(sources[i], targets[i], when[i] + 5000));
    }
  }

  TDService service(g, order_of(g, rng), mode);
  std::atomic<bool> done{false};
  std::atomic<std::uint64_t> most{0};
  std::vector<std::thread> readers;
  for (int r = 0; r < 3; ++r) {
    readers.emplace_back([&, r] {
      std::mt19937 local(seed * 17 + r);
      std::uint64_t last = 0;
      while (!done.load()) {
        const std::uint32_t i = local() % kPairs;
        const bool astar = local() % 2, leave = local() % 2;
        TDService::Route got = leave
                                   ? service.leave_at(sources[i], targets[i], when[i], astar)
                                   : service.arrive_by(sources[i], targets[i], when[i] + 5000, astar);
        const std::uint64_t v = got.version;
        CHECK(v >= 1 && v <= arrive.size(), "seed %u: TD version out of range", seed);
        const Time want = leave ? arrive[v - 1][i] : depart[v - 1][i];
        CHECK(got.time == want, "seed %u: TD %s %u -> %u at version %llu: %lld, want %lld", seed,
              leave ? "leave-at" : "arrive-by", sources[i], targets[i],
              static_cast<unsigned long long>(v), static_cast<long long>(got.time),
              static_cast<long long>(want));
        CHECK(v >= last, "seed %u: a TD reader saw versions go backwards", seed);
        last = v;
        saw(most, v);
      }
    });
  }
  for (const Forecast& f : forecasts) {
    service.install(f.starts, f.times, f.closed);
    std::this_thread::sleep_for(std::chrono::microseconds(500));
  }
  done = true;
  for (std::thread& t : readers) t.join();
  CHECK(most.load() > forecasts.size() / 2, "seed %u: TD readers saw only %llu versions", seed,
        static_cast<unsigned long long>(most.load()));
}

}  // namespace

int main(int argc, char** argv) {
  const std::uint32_t rounds = argc > 1 ? static_cast<std::uint32_t>(std::atoi(argv[1])) : 8;
  for (std::uint32_t seed = 1; seed <= rounds; ++seed) {
    std::mt19937 rng(seed);
    const Graph g = grid(rng, 20 + seed % 3 * 5);
    for (Publication mode : {Publication::kLock, Publication::kSnapshot}) {
      check_static(g, mode, seed);
      check_td_service(g, mode, seed);
    }
    if (failures) return 1;
  }
  std::printf("ok: %u rounds, static and time-dependent services, lock and snapshot, %llu "
              "answers racing partial updates, full customizations and new forecasts\n",
              rounds, static_cast<unsigned long long>(answers.load()));
  return 0;
}
