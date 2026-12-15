// Randomized cross-check of every CH query against plain Dijkstra, meant to run under
// AddressSanitizer and UndefinedBehaviorSanitizer (see CMakeLists.txt). Exits non-zero on
// the first disagreement and prints the seed that produced it.
//
// The graphs are chosen to be hostile rather than realistic: few distinct weights (so
// shortest paths tie constantly), zero-weight arcs, parallel arcs, self-loops, one-way
// arcs, several components, and a witness limit of zero (every possible shortcut added)
// alongside the normal one.
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "ch.h"
#include "ch_query.h"
#include "dijkstra.h"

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

void check_graph(const Graph& g, std::uint32_t witness_limit, std::uint32_t seed) {
  BuildOptions options;
  options.witness_settle_limit = witness_limit;
  ContractionHierarchy ch = ContractionHierarchy::build(g, options);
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
    if (failures) return 1;
  }
  std::printf("ok: %u random graphs, all pairs, 3 witness limits\n", graphs);
  return 0;
}
