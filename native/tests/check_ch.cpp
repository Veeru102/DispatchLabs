// Randomized cross-check of every CH query against plain Dijkstra, meant to run under
// AddressSanitizer and UndefinedBehaviorSanitizer (see CMakeLists.txt). Exits non-zero on
// the first disagreement and prints the seed that produced it.
//
// The graphs are chosen to be hostile rather than realistic: few distinct weights (so
// shortest paths tie constantly), zero-weight arcs, parallel arcs, self-loops, one-way
// arcs, several components, and a witness limit of zero (every possible shortcut added)
// alongside the normal one.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "cch.h"
#include "ch.h"
#include "ch_query.h"
#include "dijkstra.h"
#include "knn.h"
#include "nested_dissection.h"
#include "td.h"

using namespace dispatch;

namespace {

int failures = 0;

#define CHECK(cond, ...)                              \
  do {                                                \
    if (!(cond)) {                                    \
      std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
      std::fprintf(stderr, __VA_ARGS__);              \
      std::fprintf(stderr, "\n");                     \
      if (++failures > 5) std::exit(1);               \
    }                                                 \
  } while (0)

Graph random_graph(std::mt19937& rng, NodeId n, std::uint32_t arcs, Weight max_weight,
                   bool grid) {
  std::vector<std::vector<std::pair<NodeId, Weight>>> adj(n);
  std::uniform_int_distribution<Weight> weight(0, max_weight);
  std::uniform_int_distribution<NodeId> node(0, n - 1);
  if (grid) {
    NodeId side = 1;
    while ((side + 1) * (side + 1) <= n) ++side;
    for (NodeId r = 0; r < side; ++r) {
      for (NodeId c = 0; c < side; ++c) {
        NodeId v = r * side + c;
        auto link = [&](NodeId w) {
          int mode = static_cast<int>(rng() % 4);  // both ways, one way, other way, both
          Weight x = weight(rng);
          if (mode != 2) adj[v].push_back({w, x});
          if (mode != 1) adj[w].push_back({v, mode == 3 ? weight(rng) : x});
        };
        if (c + 1 < side) link(v + 1);
        if (r + 1 < side) link(v + side);
      }
    }
  }
  for (std::uint32_t i = 0; i < arcs; ++i) adj[node(rng)].push_back({node(rng), weight(rng)});
  Graph g;
  g.first_out.push_back(0);
  for (NodeId v = 0; v < n; ++v) {
    for (auto [w, x] : adj[v]) {
      g.head.push_back(w);
      g.weight.push_back(x);
    }
    g.first_out.push_back(static_cast<std::uint32_t>(g.head.size()));
  }
  return g;
}

Weight min_arc(const Graph& g, NodeId u, NodeId v) {
  Weight best = kInf;
  for (std::uint32_t a = g.first_out[u]; a < g.first_out[u + 1]; ++a) {
    if (g.head[a] == v && g.weight[a] < best) best = g.weight[a];
  }
  return best;
}

// Both kNN indexes against a brute-force scan over a random stream of adds, removes and
// queries with exclusions. Few distinct weights and several objects per node make ties at
// the k-th distance the common case rather than the exception.
void check_knn(const Graph& g, const ContractionHierarchy& ch, const std::vector<Weight>& truth,
               std::uint32_t seed) {
  const NodeId n = g.node_count();
  std::mt19937 rng(seed * 7919u + 1);
  NetworkExpansionKNN ine(g);
  BucketKNN buckets(ch);
  std::vector<NodeId> objects;  // one entry per object
  std::vector<Neighbour> a, b;
  for (int step = 0; step < 6 * static_cast<int>(n) + 20; ++step) {
    const std::uint32_t op = rng() % 10;
    if (op < 4 || objects.empty()) {
      NodeId v = rng() % n;
      objects.push_back(v);
      ine.add(v);
      buckets.add(v);
    } else if (op < 6) {
      std::size_t i = rng() % objects.size();
      ine.remove(objects[i]);
      buckets.remove(objects[i]);
      objects.erase(objects.begin() + static_cast<long>(i));
    } else {
      const NodeId q = rng() % n;
      const std::uint32_t k = 1 + rng() % 6;
      std::vector<NodeId> excluded;
      std::vector<bool> taken(objects.size(), false);
      for (std::size_t i = 0; i < objects.size(); ++i) {
        if (rng() % 5 == 0) {
          excluded.push_back(objects[i]);
          taken[i] = true;
        }
      }
      // Brute force: distance from each remaining object to q, k-th smallest with
      // multiplicity, then every object node at or within it.
      std::vector<std::pair<Weight, NodeId>> all;
      for (std::size_t i = 0; i < objects.size(); ++i) {
        Weight d = truth[std::size_t{objects[i]} * n + q];
        if (!taken[i] && d != kInf) all.emplace_back(d, objects[i]);
      }
      std::sort(all.begin(), all.end());
      Weight kth = all.size() >= k ? all[k - 1].first : kInf;
      std::vector<std::pair<Weight, NodeId>> expected;
      for (auto& e : all) {
        if (e.first <= kth && (expected.empty() || expected.back() != e)) expected.push_back(e);
      }
      ine.nearest(q, k, excluded.data(), excluded.size(), a);
      buckets.nearest(q, k, excluded.data(), excluded.size(), b);
      for (const std::vector<Neighbour>* got : {&a, &b}) {
        bool same = got->size() == expected.size();
        for (std::size_t i = 0; same && i < expected.size(); ++i) {
          same = (*got)[i].dist == expected[i].first && (*got)[i].node == expected[i].second;
        }
        if (!same) {
          for (const Neighbour& f : *got) std::fprintf(stderr, "  got (%u, %u)\n", f.dist, f.node);
          for (auto& e : expected) std::fprintf(stderr, "  want (%u, %u)\n", e.first, e.second);
        }
        CHECK(same, "seed %u: %s nearest(q=%u, k=%u) returned %zu nodes, expected %zu", seed,
              got == &a ? "network expansion" : "buckets", q, k, got->size(), expected.size());
      }
    }
  }
  for (NodeId v : objects) buckets.remove(v);
  CHECK(buckets.entries() == 0, "seed %u: %llu bucket entries left after removing everything",
        seed, static_cast<unsigned long long>(buckets.entries()));
}

// Every query type on `ch` against Dijkstra on `g`, all pairs. Returns the all-pairs truth.
std::vector<Weight> check_queries(const Graph& g, const ContractionHierarchy& ch,
                                  std::uint32_t witness_limit, std::uint32_t seed) {
  CHQuery query(ch);
  Dijkstra dijkstra(g);
  const NodeId n = g.node_count();

  std::vector<Weight> truth(std::size_t{n} * n);
  for (NodeId s = 0; s < n; ++s) dijkstra.distances_from_all(s, &truth[std::size_t{s} * n]);
  auto expected = [&](NodeId s, NodeId t) { return truth[std::size_t{s} * n + t]; };

  for (NodeId s = 0; s < n; ++s) {
    for (NodeId t = 0; t < n; ++t) {
      Weight d = query.distance(s, t);
      CHECK(d == expected(s, t), "seed %u limit %u: distance(%u,%u)=%u, dijkstra %u", seed,
            witness_limit, s, t, d, expected(s, t));
      CHECK(dijkstra.distance(s, t) == expected(s, t), "seed %u: p2p dijkstra(%u,%u)", seed, s, t);

      Weight pd;
      std::vector<NodeId> path = query.path(s, t, &pd);
      CHECK(pd == d, "seed %u: path distance differs", seed);
      if (d == kInf) {
        CHECK(path.empty(), "seed %u: path for unreachable pair", seed);
        continue;
      }
      CHECK(!path.empty() && path.front() == s && path.back() == t,
            "seed %u: path(%u,%u) has wrong ends", seed, s, t);
      std::uint64_t length = 0;
      for (std::size_t i = 0; i + 1 < path.size(); ++i) {
        Weight w = min_arc(g, path[i], path[i + 1]);
        CHECK(w != kInf, "seed %u: path(%u,%u) uses a missing arc %u->%u", seed, s, t, path[i],
              path[i + 1]);
        length += w;
      }
      CHECK(length == d, "seed %u limit %u: path(%u,%u) length %llu != %u", seed, witness_limit,
            s, t, static_cast<unsigned long long>(length), d);
    }
  }

  std::vector<Weight> field(n);
  for (NodeId t = 0; t < n; ++t) {
    query.distances_to_all(t, field.data());
    for (NodeId s = 0; s < n; ++s) {
      CHECK(field[s] == expected(s, t), "seed %u: to_all(%u)[%u]", seed, t, s);
    }
  }
  for (NodeId s = 0; s < n; ++s) {
    query.distances_from_all(s, field.data());
    for (NodeId t = 0; t < n; ++t) {
      CHECK(field[t] == expected(s, t), "seed %u: from_all(%u)[%u]", seed, s, t);
    }
  }

  std::mt19937 rng(seed);
  for (int round = 0; round < 4; ++round) {
    std::vector<NodeId> sources(rng() % (n + 3)), targets(rng() % (n + 3));
    for (NodeId& v : sources) v = rng() % n;
    for (NodeId& v : targets) v = rng() % n;  // repeats included on purpose
    std::vector<Weight> table(sources.size() * targets.size());
    query.distance_table(sources.data(), sources.size(), targets.data(), targets.size(),
                         table.data());
    for (std::size_t i = 0; i < sources.size(); ++i) {
      for (std::size_t j = 0; j < targets.size(); ++j) {
        CHECK(table[i * targets.size() + j] == expected(sources[i], targets[j]),
              "seed %u: table(%u,%u)", seed, sources[i], targets[j]);
      }
    }
  }

  return truth;
}

// The graph with each arc's weight replaced, and arcs weighted kInf left out: the metric a
// customized hierarchy must agree with.
Graph with_metric(const Graph& g, const std::vector<Weight>& w) {
  Graph out;
  out.first_out.push_back(0);
  for (NodeId u = 0; u < g.node_count(); ++u) {
    for (std::uint32_t a = g.first_out[u]; a < g.first_out[u + 1]; ++a) {
      if (w[a] == kInf) continue;
      out.head.push_back(g.head[a]);
      out.weight.push_back(w[a]);
    }
    out.first_out.push_back(static_cast<std::uint32_t>(out.head.size()));
  }
  return out;
}

std::vector<Weight> random_metric(std::mt19937& rng, std::size_t arcs, Weight max_weight) {
  std::vector<Weight> w(arcs);
  for (Weight& x : w) x = (rng() % 7 == 0) ? kInf : static_cast<Weight>(rng() % (max_weight + 1));
  return w;
}

bool same_customization(const ContractionHierarchy& a, const ContractionHierarchy& b) {
  return a.forward.weight == b.forward.weight && a.backward.weight == b.backward.weight &&
         a.forward.middle == b.forward.middle && a.backward.middle == b.backward.middle;
}

// A CCH under three orders (nested dissection, random, identity) and changing metrics:
// closures (kInf), reopenings, zero weights, ties. After every full customization and every
// partial update the hierarchy must answer every query exactly, and a partial update must
// leave it bit-identical to customizing from scratch with the same metric.
void check_cch(const Graph& g, std::uint32_t seed, Weight max_weight) {
  const NodeId n = g.node_count();
  std::mt19937 rng(seed * 104729u + 3);
  std::vector<double> x(n), y(n);
  for (NodeId v = 0; v < n; ++v) {
    x[v] = static_cast<double>(rng() % 1000);
    y[v] = static_cast<double>(rng() % 1000);
  }
  DissectionOptions dissect;
  dissect.leaf_size = 1 + rng() % 8;  // small leaves: exercise the cuts on tiny graphs
  std::vector<NodeId> nd = nested_dissection_order(g, x, y, dissect);
  std::vector<NodeId> sorted = nd;
  std::sort(sorted.begin(), sorted.end());
  bool permutation = sorted.size() == n;
  for (NodeId v = 0; permutation && v < n; ++v) permutation = sorted[v] == v;
  CHECK(permutation, "seed %u: nested dissection order is not a permutation", seed);
  CHECK(nested_dissection_order(g, x, y, dissect) == nd, "seed %u: order not deterministic",
        seed);
  std::vector<NodeId> shuffled(n), identity(n);
  for (NodeId v = 0; v < n; ++v) shuffled[v] = identity[v] = v;
  std::shuffle(shuffled.begin(), shuffled.end(), rng);

  int which = 0;
  for (const std::vector<NodeId>* order : {&nd, &shuffled, &identity}) {
    CustomizableCH cch(g, *order);
    // Alternate: partial updates all the way, and the default that may switch to full.
    if (++which % 2 == 1) cch.set_partial_cost(0);
    std::vector<Weight> metric = g.weight;
    cch.customize(metric);
    check_queries(with_metric(g, metric), cch.hierarchy(), 0, seed);
    for (int round = 0; round < 3; ++round) {
      std::vector<std::uint32_t> arcs;
      std::vector<Weight> weights;
      const std::uint32_t changes = g.arc_count() ? 1 + rng() % (g.arc_count() / 4 + 1) : 0;
      for (std::uint32_t i = 0; i < changes; ++i) {
        const std::uint32_t a = rng() % g.arc_count();
        const int kind = static_cast<int>(rng() % 4);  // close, reopen, slower, faster
        Weight w = kind == 0   ? kInf
                   : kind == 1 ? g.weight[a]
                   : kind == 2 ? static_cast<Weight>(std::min<std::uint64_t>(
                                     std::uint64_t{metric[a] == kInf ? g.weight[a] : metric[a]} +
                                         1 + rng() % (max_weight + 1),
                                     kInf - 1))
                               : static_cast<Weight>(rng() % (max_weight + 1));
        arcs.push_back(a);
        weights.push_back(w);
        metric[a] = w;  // a repeated arc: the last write wins, in both
      }
      cch.update(arcs, weights);
      CustomizableCH fresh(g, *order);
      fresh.customize(metric);
      CHECK(same_customization(cch.hierarchy(), fresh.hierarchy()),
            "seed %u round %d: partial update differs from full customization", seed, round);
      CHECK(cch.input_weights() == metric, "seed %u: input weights out of step", seed);
      std::vector<Weight> truth = check_queries(with_metric(g, metric), cch.hierarchy(), 0, seed);
      if (round == 2) check_knn(with_metric(g, metric), cch.hierarchy(), truth, seed);
    }
    std::vector<Weight> other = random_metric(rng, g.arc_count(), max_weight);
    cch.customize(other);
    check_queries(with_metric(g, other), cch.hierarchy(), 0, seed);
  }
}

// Time-dependent routing against a label-correcting reference: on a FIFO network the
// earliest arrival at each node is the fixed point of relaxing every open arc from every
// node's earliest arrival, which needs no queue at all.
void check_td(const Graph& g, std::uint32_t seed) {
  const NodeId n = g.node_count();
  const std::uint32_t m = g.arc_count();
  std::mt19937 rng(seed * 7919u + 11);
  const std::uint32_t epochs = 1 + rng() % 6;
  std::vector<Time> starts{0};
  for (std::uint32_t e = 1; e < epochs; ++e) starts.push_back(starts.back() + 1 + rng() % 400);
  std::vector<Weight> times(std::size_t{epochs} * m);
  std::vector<std::uint8_t> closed(m);
  std::vector<Weight> lower(m, kInf);
  for (std::uint32_t a = 0; a < m; ++a) {
    closed[a] = rng() % 10 == 0;
    for (std::uint32_t e = 0; e < epochs; ++e) {
      // A zero-weight arc stays zero throughout, as the expanded graph's arrival arcs do.
      const Weight w = g.weight[a] == 0 ? 0 : 1 + rng() % (rng() % 2 ? 5 : 900);
      times[std::size_t{e} * m + a] = w;
      lower[a] = std::min(lower[a], w);
    }
    if (closed[a]) lower[a] = kInf;
  }
  TDRouter router(g);
  router.set_metric(starts, times, closed);
  std::vector<double> x(n), y(n);
  for (NodeId v = 0; v < n; ++v) {
    x[v] = static_cast<double>(rng() % 1000);
    y[v] = static_cast<double>(rng() % 1000);
  }
  CustomizableCH bounds(g, nested_dissection_order(g, x, y, DissectionOptions{}));
  bounds.customize(lower);
  std::vector<NodeId> all(n);
  for (NodeId v = 0; v < n; ++v) all[v] = v;
  for (NodeId s = 0; s < n; ++s) {
    const Time depart = static_cast<Time>(rng() % (starts.back() + 300));
    std::vector<Time> truth(n, kNever);
    truth[s] = depart;
    for (bool changed = true; changed;) {
      changed = false;
      for (NodeId v = 0; v < n; ++v) {
        if (truth[v] == kNever) continue;
        for (std::uint32_t a = g.first_out[v]; a < g.first_out[v + 1]; ++a) {
          if (closed[a]) continue;
          const Time at = router.exit(truth[v], a);
          if (truth[g.head[a]] == kNever || at < truth[g.head[a]]) {
            truth[g.head[a]] = at;
            changed = true;
          }
        }
      }
    }
    std::vector<Time> many(n);
    router.one_to_many(s, depart, all.data(), n, many.data());
    CHECK(many == truth, "seed %u: TD one-to-many from %u differs", seed, s);
    for (NodeId t = 0; t < n; ++t) {
      for (int astar = 0; astar < 2; ++astar) {
        const Time got = astar ? router.astar(s, t, depart, bounds.hierarchy())
                               : router.dijkstra(s, t, depart);
        CHECK(got == truth[t], "seed %u: TD %s %u -> %u at %lld: %lld, want %lld", seed,
              astar ? "A*" : "Dijkstra", s, t, static_cast<long long>(depart),
              static_cast<long long>(got), static_cast<long long>(truth[t]));
        if (got == kNever) continue;
        Time at = depart;
        NodeId v = s;
        for (std::uint32_t a : router.path_arcs(s, t)) {
          CHECK(!closed[a] && a >= g.first_out[v] && a < g.first_out[v + 1],
                "seed %u: TD path is not an open walk", seed);
          at = router.exit(at, a);
          v = g.head[a];
        }
        CHECK(v == t && at == got, "seed %u: TD path does not arrive when reported", seed);
      }
    }
  }

  // latest_entry inverts exit exactly: the latest entry leaves by the deadline, one
  // centisecond later does not.
  const TDMetric& metric = router.metric();
  for (std::uint32_t a = 0; a < m; ++a) {
    for (int k = 0; k < 4; ++k) {
      const Time deadline = static_cast<Time>(rng() % (starts.back() + 2000));
      const Time le = metric.latest_entry(deadline, a);
      CHECK(metric.exit(le, a) <= deadline, "seed %u: latest_entry leaves too late", seed);
      if (metric.exit(le, a) != le) {  // a zero-time arc has no "one centisecond later"
        CHECK(metric.exit(le + 1, a) > deadline, "seed %u: latest_entry is not the latest",
              seed);
      }
    }
  }

  // Arrive-by against the leave-at router just checked: the latest departure is the largest
  // t whose earliest arrival meets the deadline, found by bisection (FIFO makes earliest
  // arrival non-decreasing in t). The epochs move 10^7 cs later so that every departure the
  // bisection tries is >= 0, where leave-at's "no arrival" (-1) cannot be a real arrival.
  constexpr Time kShift = 10'000'000;
  std::vector<Time> shifted(starts);
  for (Time& x : shifted) x += kShift;
  TDRouter forward(g), backward(g);
  forward.set_metric(shifted, times, closed);
  backward.set_metric(shifted, times, closed);
  const std::uint32_t pairs = n <= 30 ? n * n : 300;
  for (std::uint32_t k = 0; k < pairs; ++k) {
    const NodeId s = n <= 30 ? k / n : rng() % n, t = n <= 30 ? k % n : rng() % n;
    const Time deadline = kShift + static_cast<Time>(rng() % (starts.back() + 2000));
    Time lo = deadline - kShift;  // far before any epoch: every path's time is fixed there
    Time want = kNoDeparture;
    const Time early = forward.dijkstra(s, t, lo);
    if (early != kNever && early <= deadline) {
      Time hi = deadline;  // earliest arrival >= departure, so the answer is <= deadline
      while (lo < hi) {
        const Time mid = lo + (hi - lo + 1) / 2;
        const Time arrive = forward.dijkstra(s, t, mid);
        if (arrive != kNever && arrive <= deadline) {
          lo = mid;
        } else {
          hi = mid - 1;
        }
      }
      want = lo;
    }
    for (int astar = 0; astar < 2; ++astar) {
      const Time got = backward.latest_departure(s, t, deadline,
                                                 astar ? &bounds.hierarchy() : nullptr);
      CHECK(got == want, "seed %u: arrive-by %s %u -> %u by %lld: %lld, want %lld", seed,
            astar ? "A*" : "Dijkstra", s, t, static_cast<long long>(deadline),
            static_cast<long long>(got), static_cast<long long>(want));
      if (got == kNoDeparture) continue;
      Time at = got;
      NodeId v = s;
      for (std::uint32_t a : backward.path_arcs(s, t)) {
        CHECK(!closed[a] && a >= g.first_out[v] && a < g.first_out[v + 1],
              "seed %u: arrive-by path is not an open walk", seed);
        at = backward.exit(at, a);
        v = g.head[a];
      }
      CHECK(v == t && at <= deadline, "seed %u: arrive-by path misses the deadline", seed);
    }
  }
}

void check_graph(const Graph& g, std::uint32_t witness_limit, std::uint32_t seed) {
  BuildOptions options;
  options.witness_settle_limit = witness_limit;
  ContractionHierarchy ch = ContractionHierarchy::build(g, options);
  std::vector<Weight> truth = check_queries(g, ch, witness_limit, seed);

  // Round trip through a file, and refusal to load against another graph.
  std::string path = "check_ch_" + std::to_string(seed) + ".bin";
  ch.save(path);
  ContractionHierarchy loaded = ContractionHierarchy::load(path, g);
  CHECK(loaded.rank == ch.rank && loaded.forward.head == ch.forward.head &&
            loaded.backward.weight == ch.backward.weight,
        "seed %u: save/load changed the hierarchy", seed);
  Graph other = g;
  if (!other.weight.empty()) {
    other.weight[0] += 1;
    bool refused = false;
    try {
      ContractionHierarchy::load(path, other);
    } catch (const std::runtime_error&) {
      refused = true;
    }
    CHECK(refused, "seed %u: loaded a hierarchy against a different graph", seed);
  }
  std::remove(path.c_str());

  // Determinism: a second build is identical.
  ContractionHierarchy again = ContractionHierarchy::build(g, options);
  CHECK(again.rank == ch.rank && again.forward.head == ch.forward.head &&
            again.forward.weight == ch.forward.weight && again.backward.head == ch.backward.head,
        "seed %u: two builds differ", seed);

  check_knn(g, ch, truth, seed);
}

}  // namespace

int main(int argc, char** argv) {
  const std::uint32_t graphs = argc > 1 ? static_cast<std::uint32_t>(std::atoi(argv[1])) : 300;
  for (std::uint32_t seed = 1; seed <= graphs; ++seed) {
    std::mt19937 rng(seed);
    NodeId n = 1 + rng() % 70;
    bool grid = seed % 2 == 0;
    std::uint32_t arcs = rng() % (3 * n + 1);
    Weight max_weight = (seed % 3 == 0) ? 3 : 1000;  // few distinct weights: many ties
    Graph g = random_graph(rng, n, arcs, max_weight, grid);
    for (std::uint32_t limit : {0u, 2u, 500u}) check_graph(g, limit, seed);
    check_cch(g, seed, max_weight);
    check_td(g, seed);
    if (failures) return 1;
  }
  std::printf("ok: %u random graphs, all pairs, 3 witness limits, kNN streams, CCH under 3 orders"
              " and changing metrics, time-dependent Dijkstra and A*, leave at and arrive by\n",
              graphs);
  return 0;
}
