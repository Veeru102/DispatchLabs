// Time-dependent routing on a FIFO metric: earliest arrival (leave at) and latest departure
// (arrive by).
//
// The metric is piecewise constant in time: epoch e starts at starts[e] (centiseconds) and
// gives every arc a time at that epoch's speed; the last epoch holds for ever. A car changes
// speed mid-arc at an epoch boundary (Ichoua, Gendreau, Potvin 2003), in integer
// centiseconds rounded up at each boundary, exactly as dispatch_sim/traffic/td.py drives
// it. That makes every arc FIFO (entering later never means leaving earlier), and on a FIFO
// network the earliest arrival at each node is the only label worth keeping: time-dependent
// Dijkstra is exact, with arrival times as keys.
//
// FIFO also makes each arc's exit time a non-decreasing function of its entry time, so it
// has an exact inverse: the latest entry that still leaves by a deadline. Latest departure
// is then the mirror image, a Dijkstra backwards from the target that settles the node with
// the latest label first.
//
// A* makes either search goal-directed without losing exactness, given a potential that
// never overestimates and is consistent. CH-Potentials (Strasser, Zeitz 2021): customize a
// CCH with each arc's fastest time over all epochs; the exact shortest distance to the
// target (or, searching backwards, from the source) under that metric is such a potential,
// since an IGP traversal is never faster than the arc's fastest epoch. It is computed per
// query with one walk up the anchor's elimination-tree path, then lazily per node touched:
//   pi(v) = min(d_anchor(v), min over upward arcs v -> w of lower(v, w) + pi(w)).
// No full time-dependent hierarchy (TCH, CATCHUp) is built: those store piecewise-linear
// functions per shortcut, which a piecewise-constant forecast replaced every few minutes
// would have to rebuild.
//
// A TDMetric is immutable once built and may be shared by any number of TDRouters, one per
// thread; a TDRouter is a search's working memory and is not thread-safe.
#pragma once

#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "ch.h"
#include "graph.h"
#include "heap.h"

namespace dispatch {

using Time = std::int64_t;  // centiseconds
inline constexpr Time kNever = -1;  // no arrival (arrivals are never before departure >= 0)
// No departure: latest departures can be negative, so they need a sentinel of their own.
inline constexpr Time kNoDeparture = std::numeric_limits<Time>::min();

class TDMetric {
 public:
  // starts: epoch starts (cs), strictly increasing. times: epoch-major, starts.size() rows
  // of `arcs` arc times (cs; 0 only for an arc that takes no time in every epoch).
  // closed[a] != 0: arc a cannot be entered. Throws std::invalid_argument on a bad shape.
  TDMetric(std::uint32_t arcs, std::vector<Time> starts, std::vector<Weight> times,
           std::vector<std::uint8_t> closed);

  // When arc a, entered at t, is left.
  Time exit(Time t, std::uint32_t arc) const;
  // The latest entry into arc a that leaves it by `deadline`: the inverse of exit, exact
  // because exit is non-decreasing.
  Time latest_entry(Time deadline, std::uint32_t arc) const;
  std::uint32_t epoch_of(Time t) const;
  bool closed(std::uint32_t arc) const { return closed_[arc] != 0; }
  // Per arc, its fastest time over every epoch, or kInf if closed: the potentials' metric.
  std::vector<Weight> lower_bounds() const;

  std::uint32_t arcs() const { return arcs_; }
  std::uint32_t epochs() const { return static_cast<std::uint32_t>(starts_.size()); }
  std::size_t memory_bytes() const;

 private:
  std::uint32_t arcs_;
  std::vector<Time> starts_;
  std::vector<Weight> times_;
  std::vector<std::uint8_t> closed_;
  std::vector<Weight> slowest_;  // per arc, over every epoch: bounds latest_entry's search
};

// The graph a search walks, both ways. Immutable, and shared by every router over it.
struct TDTopology {
  explicit TDTopology(const Graph& graph);  // its weights are ignored
  NodeId node_count() const { return static_cast<NodeId>(first_out.size() - 1); }
  std::uint32_t arc_count() const { return static_cast<std::uint32_t>(head.size()); }
  std::size_t memory_bytes() const;

  std::vector<std::uint32_t> first_out;
  std::vector<NodeId> head;
  std::vector<NodeId> tail;
  std::vector<std::uint32_t> in_first;  // incoming arcs per node, for latest departure
  std::vector<std::uint32_t> in_arc;
};

class TDRouter {
 public:
  // The routing graph's topology; its weights are ignored. Until a metric is given every
  // arc is closed.
  explicit TDRouter(const Graph& topology);
  explicit TDRouter(std::shared_ptr<const TDTopology> topology);

  // Replace the metric with a new one this router owns (see TDMetric for the arguments).
  void set_metric(std::vector<Time> starts, std::vector<Weight> times,
                  std::vector<std::uint8_t> closed);
  // Answer from now on against `metric`, borrowed: whoever lends it keeps it alive for as
  // long as this router searches it (a service's reader holds a pin on it).
  void use(const TDMetric& metric);
  const TDMetric& metric() const { return *metric_; }

  Time exit(Time t, std::uint32_t arc) const { return metric_->exit(t, arc); }
  std::uint32_t epoch_of(Time t) const { return metric_->epoch_of(t); }

  // Earliest arrival at target setting off from source at depart, or kNever.
  Time dijkstra(NodeId source, NodeId target, Time depart);
  // The same answer, A* with CH-Potentials from `lower`: a customizable hierarchy over the
  // same graph, customized with this metric's lower bounds (see top of file).
  Time astar(NodeId source, NodeId target, Time depart, const ContractionHierarchy& lower);
  // Earliest arrival at every target from one source: Dijkstra until all are settled.
  void one_to_many(NodeId source, Time depart, const NodeId* targets, std::size_t count,
                   Time* out);

  // The latest departure from source that reaches target by `deadline`, or kNoDeparture.
  // `lower`, if given, makes it A*; the answer is the same.
  Time latest_departure(NodeId source, NodeId target, Time deadline,
                        const ContractionHierarchy* lower = nullptr);

  // The arcs of the route found by the last search, in driving order from source.
  std::vector<std::uint32_t> path_arcs(NodeId source, NodeId target) const;
  std::uint64_t settled() const { return settled_; }
  NodeId node_count() const { return topo_->node_count(); }
  std::uint32_t arc_count() const { return topo_->arc_count(); }
  const std::shared_ptr<const TDTopology>& topology() const { return topo_; }
  std::uint32_t epochs() const { return metric_->epochs(); }
  // The router's working memory, its topology and its metric (both possibly shared).
  std::size_t memory_bytes() const;

 private:
  void reset();
  void reach(NodeId v, Time t, std::uint32_t arc, Time key);
  // CH-Potentials anchored at `anchor`: `walk` takes the anchor up its elimination-tree
  // path, `up` continues from any other node. Target anchor: walk the backward graph, go
  // up the forward one (distances to the target); source anchor: the other way round.
  void anchor_potentials(NodeId anchor, const ContractionHierarchy& lower,
                         const UpwardGraph& walk);
  Weight potential(NodeId v, const ContractionHierarchy& lower, const UpwardGraph& up);

  std::shared_ptr<const TDTopology> topo_;
  std::shared_ptr<const TDMetric> owned_;  // set_metric()'s, if that is what is in use
  const TDMetric* metric_ = nullptr;

  std::vector<Time> label_;  // arrival (forward) or departure (backward) per node
  std::vector<std::uint32_t> via_;
  std::vector<NodeId> touched_;
  IndexedHeap<Time> heap_;
  std::uint64_t settled_ = 0;
  bool backward_ = false;  // whether the last search ran from the target

  // CH-Potentials state, in the hierarchy's rank space.
  std::vector<Weight> back_;  // distance between the anchor and nodes on its tree path
  std::vector<NodeId> back_touched_;
  std::vector<Weight> pi_;  // memoized potential per rank
  std::vector<std::uint32_t> pi_stamp_;
  std::uint32_t stamp_ = 0;
  std::vector<std::pair<NodeId, std::uint32_t>> stack_;
};

}  // namespace dispatch
