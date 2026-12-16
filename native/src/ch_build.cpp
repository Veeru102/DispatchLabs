// Building a contraction hierarchy: node ordering, witness searches, shortcuts.
//
// The ordering is the classic lazy-free scheme with neighbour updates: every node gets a
// priority from a simulated contraction, the minimum is contracted for real, and the
// priorities of its neighbours (the only nodes whose contraction it changes) are recomputed.
// The priority is the one RoutingKit uses, which keeps search spaces small on road networks:
//
//   1000 * level + 1000 * added_arcs / removed_arcs + 1000 * added_hops / removed_hops
//
// where "hops" counts the original arcs a (shortcut) arc stands for, and a node's level is one
// more than the highest level among its contracted neighbours. The level term spreads the
// contraction evenly over the graph; the two quotients prefer nodes whose removal does not
// grow the graph.
//
// Everything here is deterministic: arcs are kept in insertion order, the queue breaks ties
// on node id, and nothing is parallel. The same graph always gives the same hierarchy.
#include <algorithm>
#include <chrono>
#include <numeric>

#include "ch.h"
#include "heap.h"

namespace dispatch {
namespace {

struct Arc {
  NodeId node;
  Weight weight;
  NodeId middle;
  std::uint32_t hops;
};

struct Shortcut {
  NodeId from;
  NodeId to;
  Weight weight;
  std::uint32_t hops;
};

void erase_arc_to(std::vector<Arc>& arcs, NodeId node) {
  for (std::size_t i = 0; i < arcs.size(); ++i) {
    if (arcs[i].node == node) {
      // Order matters for determinism only, and erase keeps it.
      arcs.erase(arcs.begin() + static_cast<std::ptrdiff_t>(i));
      return;
    }
  }
}

class Contractor {
 public:
  Contractor(const Graph& graph, const BuildOptions& options)
      : options_(options),
        n_(graph.node_count()),
        out_(n_),
        in_(n_),
        level_(n_, 0),
        wdist_(n_, kInf),
        wstamp_(n_, 0),
        target_mark_(n_, 0),
        target_limit_(n_, 0),
        wheap_(n_) {
    for (NodeId u = 0; u < n_; ++u) {
      for (std::uint32_t a = graph.first_out[u]; a < graph.first_out[u + 1]; ++a) {
        NodeId v = graph.head[a];
        if (u != v) insert_or_lower(u, v, graph.weight[a], kInvalidNode, 1);
      }
    }
    for (NodeId u = 0; u < n_; ++u) stats_.input_arcs += out_[u].size();
  }

  ContractionHierarchy run() {
    // Priorities fit in 32 bits; the low 32 bits of the key are the node id, so equal
    // priorities come out lowest id first.
    IndexedHeap<std::uint64_t> queue(n_);
    for (NodeId v = 0; v < n_; ++v) queue.push(v, key(v));

    std::vector<NodeId> order;
    order.reserve(n_);
    std::vector<std::uint32_t> fwd_first, bwd_first;
    std::vector<Arc> fwd_arcs, bwd_arcs;
    fwd_first.reserve(n_ + 1);
    bwd_first.reserve(n_ + 1);
    std::vector<NodeId> neighbours;

    while (!queue.empty()) {
      const NodeId v = queue.pop().first;
      find_shortcuts(v, shortcuts_);

      // Every arc still attached to v leads to a node contracted later, so these are
      // exactly v's upward arcs in the final hierarchy.
      order.push_back(v);
      fwd_first.push_back(static_cast<std::uint32_t>(fwd_arcs.size()));
      bwd_first.push_back(static_cast<std::uint32_t>(bwd_arcs.size()));
      fwd_arcs.insert(fwd_arcs.end(), out_[v].begin(), out_[v].end());
      bwd_arcs.insert(bwd_arcs.end(), in_[v].begin(), in_[v].end());

      neighbours.clear();
      for (const Arc& a : out_[v]) {
        neighbours.push_back(a.node);
        erase_arc_to(in_[a.node], v);
      }
      for (const Arc& a : in_[v]) {
        neighbours.push_back(a.node);
        erase_arc_to(out_[a.node], v);
      }
      std::vector<Arc>().swap(out_[v]);
      std::vector<Arc>().swap(in_[v]);

      for (const Shortcut& s : shortcuts_) insert_or_lower(s.from, s.to, s.weight, v, s.hops);

      std::sort(neighbours.begin(), neighbours.end());
      neighbours.erase(std::unique(neighbours.begin(), neighbours.end()), neighbours.end());
      for (NodeId x : neighbours) {
        level_[x] = std::max(level_[x], level_[v] + 1);
        stats_.max_level = std::max(stats_.max_level, level_[x]);
        queue.update(x, key(x));
      }
    }
    fwd_first.push_back(static_cast<std::uint32_t>(fwd_arcs.size()));
    bwd_first.push_back(static_cast<std::uint32_t>(bwd_arcs.size()));

    ContractionHierarchy ch;
    ch.order = std::move(order);
    ch.rank.assign(n_, 0);
    for (NodeId r = 0; r < n_; ++r) ch.rank[ch.order[r]] = r;
    ch.forward = to_rank_space(fwd_first, fwd_arcs, ch.rank);
    ch.backward = to_rank_space(bwd_first, bwd_arcs, ch.rank);
    for (NodeId m : ch.forward.middle) stats_.shortcuts += m != kInvalidNode;
    for (NodeId m : ch.backward.middle) stats_.shortcuts += m != kInvalidNode;
    ch.options = options_;
    ch.stats = stats_;
    return ch;
  }

 private:
  // Adds from -> to, or shortens the existing arc. Returns whether a new arc was added.
  bool insert_or_lower(NodeId from, NodeId to, Weight weight, NodeId middle, std::uint32_t hops) {
    for (Arc& a : out_[from]) {
      if (a.node != to) continue;
      if (weight < a.weight) {
        a = {to, weight, middle, hops};
        for (Arc& b : in_[to]) {
          if (b.node == from) {
            b = {from, weight, middle, hops};
            break;
          }
        }
      }
      return false;
    }
    out_[from].push_back({to, weight, middle, hops});
    in_[to].push_back({from, weight, middle, hops});
    return true;
  }

  bool has_arc(NodeId from, NodeId to) const {
    for (const Arc& a : out_[from]) {
      if (a.node == to) return true;
    }
    return false;
  }

  Weight wdist(NodeId x) const { return wstamp_[x] == stamp_ ? wdist_[x] : kInf; }

  // Dijkstra from `source` in what remains of the graph, never entering `skip`, until every
  // marked target is decided, or it hits the settle limit.
  //
  // A target w is decided as soon as either some path reaches it within its limit (a
  // tentative label is the length of a real path, so that is a witness: no shortcut) or it
  // is settled above it (no path can do better: shortcut). The search radius is the largest
  // limit among undecided targets, and shrinks as they are decided; most witnesses are a
  // block or two away, so most searches end long before the settle limit.
  void witness_search(NodeId source, NodeId skip, std::uint32_t targets) {
    if (++stamp_ == 0) {
      std::fill(wstamp_.begin(), wstamp_.end(), 0);
      stamp_ = 1;
    }
    Weight bound = undecided_bound();
    wstamp_[source] = stamp_;
    wdist_[source] = 0;
    wheap_.push(source, 0);
    std::uint32_t settled = 0;
    while (!wheap_.empty()) {
      auto [x, d] = wheap_.pop();
      if (d > bound) break;
      ++settled;
      if (target_mark_[x] == target_round_ && decide(x, targets, bound)) break;
      if (settled > options_.witness_settle_limit) break;
      for (const Arc& a : out_[x]) {
        const NodeId y = a.node;
        if (y == skip) continue;
        Weight nd = add_weights(d, a.weight);
        if (nd > bound || nd >= wdist(y)) continue;
        wstamp_[y] = stamp_;
        wdist_[y] = nd;
        wheap_.push_or_decrease(y, nd);
        if (target_mark_[y] == target_round_ && nd <= target_limit_[y] &&
            decide(y, targets, bound)) {
          wheap_.clear();
          goto done;
        }
      }
    }
    wheap_.clear();
  done:
    ++stats_.witness_searches;
    stats_.witness_settled += settled;
  }

  // Marks target w decided. Returns true when none are left; otherwise shrinks the bound.
  bool decide(NodeId w, std::uint32_t& targets, Weight& bound) {
    target_mark_[w] = 0;  // decided targets are not targets any more
    if (--targets == 0) return true;
    bound = undecided_bound();
    return false;
  }

  Weight undecided_bound() const {
    Weight bound = 0;
    for (NodeId w : target_list_) {
      if (target_mark_[w] == target_round_) bound = std::max(bound, target_limit_[w]);
    }
    return bound;
  }

  // The shortcuts contracting v would need right now.
  void find_shortcuts(NodeId v, std::vector<Shortcut>& result) {
    result.clear();
    const std::vector<Arc>& outs = out_[v];
    if (outs.empty()) return;
    for (const Arc& in : in_[v]) {
      const NodeId u = in.node;
      if (++target_round_ == 0) {
        std::fill(target_mark_.begin(), target_mark_.end(), 0);
        target_round_ = 1;
      }
      std::uint32_t targets = 0;
      target_list_.clear();
      for (const Arc& o : outs) {
        if (o.node == u) continue;
        target_mark_[o.node] = target_round_;
        target_limit_[o.node] = add_weights(in.weight, o.weight);
        target_list_.push_back(o.node);
        ++targets;
      }
      if (targets == 0) continue;
      witness_search(u, v, targets);
      for (const Arc& o : outs) {
        if (o.node == u) continue;
        Weight via = add_weights(in.weight, o.weight);
        // A witness of equal length is enough: the shortcut would add nothing.
        if (wdist(o.node) > via) result.push_back({u, o.node, via, in.hops + o.hops});
      }
    }
  }

  std::uint64_t key(NodeId v) {
    find_shortcuts(v, scratch_);
    std::uint64_t added = 0, added_hops = 0;
    for (const Shortcut& s : scratch_) {
      if (!has_arc(s.from, s.to)) ++added;
      added_hops += s.hops;
    }
    std::uint64_t removed = 0, removed_hops = 0;
    for (const Arc& a : out_[v]) removed_hops += a.hops;
    for (const Arc& a : in_[v]) removed_hops += a.hops;
    removed = out_[v].size() + in_[v].size();
    std::uint64_t priority = 1 + 1000ULL * level_[v];
    if (removed > 0) priority += 1000 * added / removed + 1000 * added_hops / removed_hops;
    priority = std::min<std::uint64_t>(priority, 0xFFFFFFFFULL);
    return (priority << 32) | v;
  }

  static UpwardGraph to_rank_space(const std::vector<std::uint32_t>& first,
                                   const std::vector<Arc>& arcs, const std::vector<NodeId>& rank) {
    UpwardGraph g;
    g.first_out = first;
    g.head.resize(arcs.size());
    g.weight.resize(arcs.size());
    g.middle.resize(arcs.size());
    std::vector<std::uint32_t> perm;
    for (std::size_t x = 0; x + 1 < first.size(); ++x) {
      // Sort each node's arcs by head rank: scans walk memory in order, and the result no
      // longer depends on the order arcs happened to be inserted.
      perm.resize(first[x + 1] - first[x]);
      std::iota(perm.begin(), perm.end(), first[x]);
      std::sort(perm.begin(), perm.end(), [&](std::uint32_t a, std::uint32_t b) {
        return rank[arcs[a].node] < rank[arcs[b].node];
      });
      for (std::size_t i = 0; i < perm.size(); ++i) {
        const Arc& a = arcs[perm[i]];
        std::size_t at = first[x] + i;
        g.head[at] = rank[a.node];
        g.weight[at] = a.weight;
        g.middle[at] = a.middle == kInvalidNode ? kInvalidNode : rank[a.middle];
      }
    }
    return g;
  }

  BuildOptions options_;
  NodeId n_;
  std::vector<std::vector<Arc>> out_, in_;
  std::vector<std::uint32_t> level_;
  std::vector<Weight> wdist_;
  std::vector<std::uint32_t> wstamp_;
  std::uint32_t stamp_ = 0;
  std::vector<std::uint32_t> target_mark_;
  std::vector<Weight> target_limit_;
  std::vector<NodeId> target_list_;
  std::uint32_t target_round_ = 0;
  IndexedHeap<Weight> wheap_;
  std::vector<Shortcut> shortcuts_, scratch_;
  BuildStats stats_;
};

}  // namespace

ContractionHierarchy ContractionHierarchy::build(const Graph& graph, const BuildOptions& options,
                                                 BuildStats* stats) {
  graph.validate();
  auto started = std::chrono::steady_clock::now();
  ContractionHierarchy ch = Contractor(graph, options).run();
  ch.graph_fingerprint = graph.fingerprint();
  ch.stats.seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  if (stats != nullptr) *stats = ch.stats;
  return ch;
}

std::size_t ContractionHierarchy::memory_bytes() const {
  return rank.capacity() * 4 + order.capacity() * 4 + forward.memory_bytes() +
         backward.memory_bytes() + elimination_parent.capacity() * 4;
}

}  // namespace dispatch
