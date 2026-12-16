#include "nested_dissection.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <future>
#include <numeric>
#include <stdexcept>

namespace dispatch {
namespace {

constexpr std::uint32_t kNone = 0xFFFFFFFFu;

// The whole graph as a simple undirected adjacency (no self-loops, no duplicates).
struct Undirected {
  std::vector<std::uint32_t> first;
  std::vector<NodeId> adj;

  explicit Undirected(const Graph& g) {
    const NodeId n = g.node_count();
    std::vector<std::vector<NodeId>> lists(n);
    for (NodeId u = 0; u < n; ++u) {
      for (std::uint32_t a = g.first_out[u]; a < g.first_out[u + 1]; ++a) {
        NodeId v = g.head[a];
        if (v == u) continue;
        lists[u].push_back(v);
        lists[v].push_back(u);
      }
    }
    first.assign(n + 1, 0);
    for (NodeId u = 0; u < n; ++u) {
      std::sort(lists[u].begin(), lists[u].end());
      lists[u].erase(std::unique(lists[u].begin(), lists[u].end()), lists[u].end());
      first[u + 1] = first[u] + static_cast<std::uint32_t>(lists[u].size());
    }
    adj.reserve(first[n]);
    for (auto& l : lists) adj.insert(adj.end(), l.begin(), l.end());
  }
};

// One cell, renumbered 0..k-1, with its internal adjacency and each arc's reverse.
struct Cell {
  std::vector<NodeId> nodes;  // local -> global
  std::vector<std::uint32_t> first;
  std::vector<std::uint32_t> adj;  // local heads
  std::vector<std::uint32_t> rev;  // index of the reverse arc
};

struct Cut {
  std::vector<std::uint32_t> separator;  // local ids
  std::uint32_t smaller_side = 0;
  std::uint64_t paths = 0;
  bool valid = false;
};

// Minimum vertex cut between the first and last `share` of the cell along direction
// (dx, dy), by repeated BFS augmentation on the node-split graph. Node i becomes in(i) =
// 2i and out(i) = 2i + 1 joined by a unit-capacity arc; cell arcs join out(i) to in(j)
// with unbounded capacity. Sources and sinks have no internal arc, so they are never cut.
Cut inertial_cut(const Cell& c, const std::vector<double>& x, const std::vector<double>& y,
                 double dx, double dy, double share) {
  const std::uint32_t k = static_cast<std::uint32_t>(c.nodes.size());
  std::vector<std::uint32_t> by_key(k);
  std::iota(by_key.begin(), by_key.end(), 0u);
  std::vector<double> key(k);
  for (std::uint32_t i = 0; i < k; ++i) key[i] = dx * x[c.nodes[i]] + dy * y[c.nodes[i]];
  std::sort(by_key.begin(), by_key.end(), [&](std::uint32_t a, std::uint32_t b) {
    return key[a] != key[b] ? key[a] < key[b] : c.nodes[a] < c.nodes[b];
  });
  const std::uint32_t side = std::max<std::uint32_t>(1, static_cast<std::uint32_t>(share * k));
  // role: 0 ordinary, 1 source, 2 sink
  std::vector<std::uint8_t> role(k, 0);
  for (std::uint32_t i = 0; i < side; ++i) role[by_key[i]] = 1;
  for (std::uint32_t i = k - side; i < k; ++i) role[by_key[i]] = 2;
  // A source next to a sink cannot be separated by cutting other nodes: demote it.
  for (std::uint32_t i = 0; i < k; ++i) {
    if (role[i] != 1) continue;
    for (std::uint32_t a = c.first[i]; a < c.first[i + 1]; ++a) {
      if (role[c.adj[a]] == 2) {
        role[i] = 0;
        break;
      }
    }
  }
  Cut cut;
  if (std::none_of(role.begin(), role.end(), [](std::uint8_t r) { return r == 1; })) return cut;

  std::vector<std::uint8_t> node_flow(k, 0);         // in(i) -> out(i) carries a unit
  std::vector<std::int8_t> arc_flow(c.adj.size(), 0);  // out(i) -> in(j) carries a unit
  std::vector<std::uint32_t> seen(2 * k, 0);
  std::vector<std::uint32_t> parent_state(2 * k), parent_arc(2 * k);
  std::vector<std::uint32_t> queue;
  queue.reserve(2 * k);
  std::uint32_t round = 0;

  // Breadth-first search of the residual graph from every source. Returns the in-state of
  // the sink reached, or kNone; with `seen` stamped `round` for every reached state.
  auto search = [&]() -> std::uint32_t {
    ++round;
    queue.clear();
    for (std::uint32_t i = 0; i < k; ++i) {
      if (role[i] == 1) {
        seen[2 * i + 1] = round;
        parent_state[2 * i + 1] = kNone;
        queue.push_back(2 * i + 1);
      }
    }
    for (std::size_t head = 0; head < queue.size(); ++head) {
      const std::uint32_t s = queue[head];
      const std::uint32_t i = s / 2;
      auto visit = [&](std::uint32_t t, std::uint32_t arc) {
        if (seen[t] == round) return false;
        seen[t] = round;
        parent_state[t] = s;
        parent_arc[t] = arc;
        queue.push_back(t);
        return true;
      };
      if (s % 2 == 0) {  // in(i)
        if (role[i] == 2) return s;
        if (node_flow[i] == 0) visit(2 * i + 1, kNone);
        // Cancel a unit some neighbour h pushed into i: in(i) -> out(h).
        for (std::uint32_t a = c.first[i]; a < c.first[i + 1]; ++a) {
          if (arc_flow[c.rev[a]] > 0) visit(2 * c.adj[a] + 1, c.rev[a] | 0x80000000u);
        }
      } else {  // out(i)
        for (std::uint32_t a = c.first[i]; a < c.first[i + 1]; ++a) {
          const std::uint32_t j = c.adj[a];
          if (role[j] != 1) visit(2 * j, a);
        }
        if (role[i] == 0 && node_flow[i] == 1) visit(2 * i, kNone);
      }
    }
    return kNone;
  };

  for (;;) {
    std::uint32_t t = search();
    if (t == kNone) break;
    ++cut.paths;
    while (parent_state[t] != kNone) {
      const std::uint32_t s = parent_state[t];
      const std::uint32_t arc = parent_arc[t];
      if (arc == kNone) {
        node_flow[s / 2] = (s % 2 == 0) ? 1 : 0;  // forward internal arc, or its cancellation
      } else if (arc & 0x80000000u) {
        --arc_flow[arc & 0x7FFFFFFFu];
      } else {
        ++arc_flow[arc];
      }
      t = s;
    }
  }
  // The last search stamped exactly the states reachable from the sources. The cut is
  // every ordinary node entered but not passed through.
  std::uint32_t reached = 0;
  for (std::uint32_t i = 0; i < k; ++i) {
    const bool in = seen[2 * i] == round, out = seen[2 * i + 1] == round;
    if (role[i] == 0 && in && !out) cut.separator.push_back(i);
    if (out) ++reached;
  }
  const std::uint32_t rest = k - reached - static_cast<std::uint32_t>(cut.separator.size());
  cut.smaller_side = std::min(reached, rest);
  cut.valid = !cut.separator.empty();
  return cut;
}

class Dissector {
 public:
  Dissector(const Graph& g, const std::vector<double>& x, const std::vector<double>& y,
            const DissectionOptions& options)
      : u_(g), x_(x), y_(y), options_(options), n_(g.node_count()), local_(n_, kNone),
        stamp_(n_, 0) {}

  std::vector<NodeId> run(DissectionStats& stats) {
    order_.reserve(n_);
    struct Task {
      std::vector<NodeId> nodes;
      bool emit;
    };
    std::vector<Task> tasks;
    std::vector<NodeId> all(n_);
    std::iota(all.begin(), all.end(), 0u);
    tasks.push_back({std::move(all), false});
    while (!tasks.empty()) {
      Task task = std::move(tasks.back());
      tasks.pop_back();
      if (task.emit) {
        order_.insert(order_.end(), task.nodes.begin(), task.nodes.end());
        continue;
      }
      std::vector<std::vector<NodeId>> parts = components(task.nodes);
      if (parts.size() > 1) {
        for (auto& p : parts) tasks.push_back({std::move(p), false});
        continue;
      }
      if (task.nodes.size() <= options_.leaf_size) {
        emit_leaf(task.nodes);
        continue;
      }
      std::vector<NodeId> sep = separator(task.nodes, stats);
      if (sep.empty()) {
        emit_leaf(task.nodes);
        continue;
      }
      if (stats.cuts == 1) stats.top_separator = static_cast<std::uint32_t>(sep.size());
      stats.separator_nodes += sep.size();
      std::vector<NodeId> rest;
      rest.reserve(task.nodes.size() - sep.size());
      ++round_;
      for (NodeId v : sep) stamp_[v] = round_;
      for (NodeId v : task.nodes) {
        if (stamp_[v] != round_) rest.push_back(v);
      }
      tasks.push_back({std::move(sep), true});  // after everything below it
      tasks.push_back({std::move(rest), false});
    }
    if (order_.size() != n_) throw std::logic_error("nested dissection lost nodes");
    return std::move(order_);
  }

 private:
  void mark(const std::vector<NodeId>& nodes) {
    ++round_;
    for (std::uint32_t i = 0; i < nodes.size(); ++i) {
      stamp_[nodes[i]] = round_;
      local_[nodes[i]] = i;
    }
  }

  std::vector<std::vector<NodeId>> components(const std::vector<NodeId>& nodes) {
    mark(nodes);
    std::vector<std::uint8_t> done(nodes.size(), 0);
    std::vector<std::vector<NodeId>> parts;
    for (std::uint32_t s = 0; s < nodes.size(); ++s) {
      if (done[s]) continue;
      std::vector<NodeId> part{nodes[s]};
      done[s] = 1;
      for (std::size_t h = 0; h < part.size(); ++h) {
        const NodeId v = part[h];
        for (std::uint32_t a = u_.first[v]; a < u_.first[v + 1]; ++a) {
          const NodeId w = u_.adj[a];
          if (stamp_[w] != round_ || done[local_[w]]) continue;
          done[local_[w]] = 1;
          part.push_back(w);
        }
      }
      std::sort(part.begin(), part.end());
      parts.push_back(std::move(part));
    }
    return parts;
  }

  // Low degree first: inside a small cell, contracting the sparse nodes first adds fewer
  // fill-in arcs than an arbitrary order.
  void emit_leaf(std::vector<NodeId> nodes) {
    mark(nodes);
    std::vector<std::uint32_t> degree(nodes.size(), 0);
    for (std::uint32_t i = 0; i < nodes.size(); ++i) {
      const NodeId v = nodes[i];
      for (std::uint32_t a = u_.first[v]; a < u_.first[v + 1]; ++a) {
        if (stamp_[u_.adj[a]] == round_) ++degree[i];
      }
    }
    std::vector<std::uint32_t> idx(nodes.size());
    std::iota(idx.begin(), idx.end(), 0u);
    std::sort(idx.begin(), idx.end(), [&](std::uint32_t a, std::uint32_t b) {
      return degree[a] != degree[b] ? degree[a] < degree[b] : nodes[a] < nodes[b];
    });
    for (std::uint32_t i : idx) order_.push_back(nodes[i]);
  }

  std::vector<NodeId> separator(const std::vector<NodeId>& nodes, DissectionStats& stats) {
    mark(nodes);
    Cell cell;
    cell.nodes = nodes;
    const std::uint32_t k = static_cast<std::uint32_t>(nodes.size());
    cell.first.assign(k + 1, 0);
    for (std::uint32_t i = 0; i < k; ++i) {
      const NodeId v = nodes[i];
      for (std::uint32_t a = u_.first[v]; a < u_.first[v + 1]; ++a) {
        const NodeId w = u_.adj[a];
        if (stamp_[w] == round_) cell.adj.push_back(local_[w]);
      }
      cell.first[i + 1] = static_cast<std::uint32_t>(cell.adj.size());
    }
    // Reverse arcs: each local list is sorted by global id, and local ids follow `nodes`,
    // which is sorted, so binary search on local heads works.
    cell.rev.resize(cell.adj.size());
    for (std::uint32_t i = 0; i < k; ++i) {
      for (std::uint32_t a = cell.first[i]; a < cell.first[i + 1]; ++a) {
        const std::uint32_t j = cell.adj[a];
        auto b = cell.adj.begin() + cell.first[j], e = cell.adj.begin() + cell.first[j + 1];
        cell.rev[a] = static_cast<std::uint32_t>(std::lower_bound(b, e, i) - cell.adj.begin());
      }
    }
    static constexpr double kDirs[4][2] = {
        {1.0, 0.0}, {0.0, 1.0}, {0.7071067811865476, 0.7071067811865476},
        {0.7071067811865476, -0.7071067811865476}};
    Cut cuts[4];
    if (options_.threads && k > 2000) {
      std::future<Cut> pending[4];
      for (int d = 0; d < 4; ++d) {
        pending[d] = std::async(std::launch::async, inertial_cut, std::cref(cell),
                                std::cref(x_), std::cref(y_), kDirs[d][0], kDirs[d][1],
                                options_.balance);
      }
      for (int d = 0; d < 4; ++d) cuts[d] = pending[d].get();
    } else {
      for (int d = 0; d < 4; ++d) {
        cuts[d] = inertial_cut(cell, x_, y_, kDirs[d][0], kDirs[d][1], options_.balance);
      }
    }
    // Fewest separator nodes per node split off; ties go to the earlier direction.
    int best = -1;
    double best_score = 0;
    for (int d = 0; d < 4; ++d) {
      stats.augmenting_paths += cuts[d].paths;
      if (!cuts[d].valid || cuts[d].smaller_side == 0) continue;
      const double score = static_cast<double>(cuts[d].separator.size()) / cuts[d].smaller_side;
      if (best < 0 || score < best_score) {
        best = d;
        best_score = score;
      }
    }
    std::vector<NodeId> sep;
    if (best < 0) return sep;
    ++stats.cuts;
    for (std::uint32_t i : cuts[best].separator) sep.push_back(nodes[i]);
    return sep;
  }

  Undirected u_;
  const std::vector<double>& x_;
  const std::vector<double>& y_;
  DissectionOptions options_;
  NodeId n_;
  std::vector<std::uint32_t> local_;
  std::vector<std::uint32_t> stamp_;
  std::uint32_t round_ = 0;
  std::vector<NodeId> order_;
};

}  // namespace

std::vector<NodeId> nested_dissection_order(const Graph& graph, const std::vector<double>& x,
                                            const std::vector<double>& y,
                                            const DissectionOptions& options,
                                            DissectionStats* stats) {
  if (x.size() != graph.node_count() || y.size() != graph.node_count()) {
    throw std::invalid_argument("one coordinate pair per node is required");
  }
  auto started = std::chrono::steady_clock::now();
  DissectionStats local;
  std::vector<NodeId> order = Dissector(graph, x, y, options).run(local);
  local.seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  if (stats != nullptr) *stats = local;
  return order;
}

}  // namespace dispatch
