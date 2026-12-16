// Time-dependent earliest-arrival routing on a FIFO metric.
//
// The metric is piecewise constant in time: epoch e starts at starts[e] (centiseconds) and
// gives every arc a time at that epoch's speed; the last epoch holds for ever. A car changes
// speed mid-arc at an epoch boundary (Ichoua, Gendreau, Potvin 2003), in integer
// centiseconds rounded up at each boundary, exactly as dispatch_sim/traffic/td.py drives
// it. That makes every arc FIFO (entering later never means leaving earlier), and on a FIFO
// network the earliest arrival at each node is the only label worth keeping: time-dependent
// Dijkstra is exact, with arrival times as keys.
//
// A* makes it goal-directed without losing exactness, given a potential that never
// overestimates and is consistent. CH-Potentials (Strasser, Zeitz 2021): customize a CCH
// with each arc's fastest time over all epochs; the exact shortest distance to the target
// under that metric is such a potential. It is computed per query with one walk up the
// target's elimination-tree path, then lazily per node the search touches:
//   pi(v) = min(d_back(v), min over upward arcs v -> w of lower(v, w) + pi(w)).
// No full time-dependent hierarchy (TCH, CATCHUp) is built: those store piecewise-linear
// functions per shortcut, which a piecewise-constant forecast replaced every few minutes
// would have to rebuild.
#pragma once

#include <cstdint>
#include <vector>

#include "ch.h"
#include "graph.h"
#include "heap.h"

namespace dispatch {

using Time = std::int64_t;  // centiseconds
inline constexpr Time kNever = -1;

class TDRouter {
 public:
  // The routing graph's topology; its weights are ignored.
  explicit TDRouter(const Graph& topology);

  // starts: epoch starts (cs), strictly increasing. times: epoch-major, starts.size() rows
  // of arc_count() arc times (cs; 0 only for an arc that takes no time in every epoch).
  // closed[a] != 0: arc a cannot be entered.
  void set_metric(std::vector<Time> starts, std::vector<Weight> times,
                  std::vector<std::uint8_t> closed);

  // When arc a, entered at t, is left.
  Time exit(Time t, std::uint32_t arc) const;
  std::uint32_t epoch_of(Time t) const;

  // Earliest arrival at target setting off from source at depart, or kNever.
  Time dijkstra(NodeId source, NodeId target, Time depart);
  // The same answer, A* with CH-Potentials from `lower`: a customizable hierarchy over the
  // same graph, customized with per-arc lower bounds of this metric (see top of file).
  Time astar(NodeId source, NodeId target, Time depart, const ContractionHierarchy& lower);
  // Earliest arrival at every target from one source: Dijkstra until all are settled.
  void one_to_many(NodeId source, Time depart, const NodeId* targets, std::size_t count,
                   Time* out);

  // The arcs of the route found by the last dijkstra() or astar(), in order.
  std::vector<std::uint32_t> path_arcs(NodeId source, NodeId target) const;
  std::uint64_t settled() const { return settled_; }
  NodeId node_count() const { return static_cast<NodeId>(first_out_.size() - 1); }
  std::uint32_t arc_count() const { return static_cast<std::uint32_t>(head_.size()); }
  std::uint32_t epochs() const { return static_cast<std::uint32_t>(starts_.size()); }
  std::size_t memory_bytes() const;

 private:
  void reset();
  void reach(NodeId v, Time t, std::uint32_t arc, Time key);
  Weight potential(NodeId v, const ContractionHierarchy& lower);

  std::vector<std::uint32_t> first_out_;
  std::vector<NodeId> head_;
  std::vector<NodeId> tail_;
  std::vector<Time> starts_;
  std::vector<Weight> times_;
  std::vector<std::uint8_t> closed_;

  std::vector<Time> arrival_;
  std::vector<std::uint32_t> via_;
  std::vector<NodeId> touched_;
  IndexedHeap<Time> heap_;
  std::uint64_t settled_ = 0;

  // CH-Potentials state, in the hierarchy's rank space.
  std::vector<Weight> back_;       // d_back per rank, kInf if not on the target's path
  std::vector<NodeId> back_touched_;
  std::vector<Weight> pi_;         // memoized potential per rank
  std::vector<std::uint32_t> pi_stamp_;
  std::uint32_t stamp_ = 0;
  std::vector<std::pair<NodeId, std::uint32_t>> stack_;
};

}  // namespace dispatch
