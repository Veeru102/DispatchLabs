#include "td.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace dispatch {

namespace {
// An unreached node, in either direction (a departure can be negative, an arrival -1 is
// not a sentinel the backward search could use).
constexpr Time kUnset = std::numeric_limits<Time>::min();
}  // namespace

// -- the metric -------------------------------------------------------------------------------

TDMetric::TDMetric(std::uint32_t arcs, std::vector<Time> starts, std::vector<Weight> times,
                   std::vector<std::uint8_t> closed)
    : arcs_(arcs), slowest_(arcs, 0) {
  if (starts.empty() || times.size() != starts.size() * arcs || closed.size() != arcs) {
    throw std::invalid_argument("metric shape does not match the graph");
  }
  for (std::size_t e = 1; e < starts.size(); ++e) {
    if (starts[e] <= starts[e - 1]) throw std::invalid_argument("epoch starts must increase");
  }
  for (std::size_t a = 0; a < arcs; ++a) {
    const bool zero = times[a] == 0;
    for (std::size_t e = 0; e < starts.size(); ++e) {
      const Weight w = times[e * arcs + a];
      if (w == kInf) throw std::invalid_argument("arc times must be finite; close arcs instead");
      if ((w == 0) != zero) throw std::invalid_argument("a zero-time arc must be zero throughout");
      slowest_[a] = std::max(slowest_[a], w);
    }
  }
  starts_ = std::move(starts);
  times_ = std::move(times);
  closed_ = std::move(closed);
}

std::uint32_t TDMetric::epoch_of(Time t) const {
  auto it = std::upper_bound(starts_.begin(), starts_.end(), t);
  return it == starts_.begin() ? 0 : static_cast<std::uint32_t>(it - starts_.begin() - 1);
}

Time TDMetric::exit(Time t, std::uint32_t arc) const {
  const std::size_t m = arcs_;
  std::uint32_t e = epoch_of(t);
  Time rem = times_[e * m + arc];
  while (true) {
    if (e + 1 >= starts_.size() || t + rem <= starts_[e + 1]) return t + rem;
    const Time end = starts_[e + 1];
    const unsigned __int128 left = static_cast<unsigned __int128>(rem - (end - t));
    const unsigned __int128 whole = times_[e * m + arc];
    ++e;
    const unsigned __int128 next = times_[e * m + arc];
    rem = static_cast<Time>((left * next + whole - 1) / whole);  // ceil, exactly
    t = end;
  }
}

Time TDMetric::latest_entry(Time deadline, std::uint32_t arc) const {
  if (slowest_[arc] == 0) return deadline;  // a zero-time arc: exit(t) == t
  // exit(t) >= t + 1, so the answer is below the deadline; and a traversal takes at most
  // the slowest epoch's time plus one centisecond of rounding per boundary crossed, so it
  // is at or above `lo`. The loop only guards that bound.
  Time hi = deadline - 1;
  Time lo = deadline - static_cast<Time>(slowest_[arc]) - static_cast<Time>(starts_.size());
  while (exit(lo, arc) > deadline) lo -= (deadline - lo);
  while (lo < hi) {  // invariant: exit(lo) <= deadline, and the answer is in [lo, hi]
    const Time mid = lo + (hi - lo + 1) / 2;
    if (exit(mid, arc) <= deadline) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return lo;
}

std::vector<Weight> TDMetric::lower_bounds() const {
  std::vector<Weight> out(arcs_, kInf);
  for (std::size_t e = 0; e < starts_.size(); ++e) {
    for (std::size_t a = 0; a < arcs_; ++a) out[a] = std::min(out[a], times_[e * arcs_ + a]);
  }
  for (std::size_t a = 0; a < arcs_; ++a) {
    if (closed_[a]) out[a] = kInf;
  }
  return out;
}

std::size_t TDMetric::memory_bytes() const {
  return starts_.capacity() * 8 + times_.capacity() * 4 + closed_.capacity() +
         slowest_.capacity() * 4;
}

// -- the router -------------------------------------------------------------------------------

TDTopology::TDTopology(const Graph& graph)
    : first_out(graph.first_out),
      head(graph.head),
      tail(graph.head.size()),
      in_first(graph.node_count() + 1, 0),
      in_arc(graph.head.size()) {
  for (NodeId v = 0; v < graph.node_count(); ++v) {
    for (std::uint32_t a = first_out[v]; a < first_out[v + 1]; ++a) {
      tail[a] = v;
      ++in_first[head[a] + 1];
    }
  }
  for (NodeId v = 0; v < graph.node_count(); ++v) in_first[v + 1] += in_first[v];
  std::vector<std::uint32_t> fill(in_first.begin(), in_first.end() - 1);
  for (std::uint32_t a = 0; a < head.size(); ++a) in_arc[fill[head[a]]++] = a;
}

std::size_t TDTopology::memory_bytes() const {
  return first_out.capacity() * 4 + head.capacity() * 4 + tail.capacity() * 4 +
         in_first.capacity() * 4 + in_arc.capacity() * 4;
}

TDRouter::TDRouter(const Graph& topology)
    : TDRouter(std::make_shared<const TDTopology>(topology)) {}

TDRouter::TDRouter(std::shared_ptr<const TDTopology> topology)
    : topo_(std::move(topology)),
      label_(topo_->node_count(), kUnset),
      via_(topo_->node_count(), 0),
      heap_(topo_->node_count()) {
  // A single epoch of zero-time arcs, all closed, until a metric is given.
  const std::uint32_t m = topo_->arc_count();
  owned_ = std::make_shared<const TDMetric>(m, std::vector<Time>{0}, std::vector<Weight>(m, 0),
                                            std::vector<std::uint8_t>(m, 1));
  metric_ = owned_.get();
}

void TDRouter::set_metric(std::vector<Time> starts, std::vector<Weight> times,
                          std::vector<std::uint8_t> closed) {
  owned_ = std::make_shared<const TDMetric>(arc_count(), std::move(starts), std::move(times),
                                            std::move(closed));
  metric_ = owned_.get();
}

void TDRouter::use(const TDMetric& metric) {
  if (metric.arcs() != arc_count()) {
    throw std::invalid_argument("the metric is for a different graph");
  }
  owned_.reset();
  metric_ = &metric;
}

std::size_t TDRouter::memory_bytes() const {
  return topo_->memory_bytes() + metric_->memory_bytes() + label_.capacity() * 8 + via_.capacity() * 4 + touched_.capacity() * 4 +
         heap_.memory_bytes() + back_.capacity() * 4 + pi_.capacity() * 4 +
         pi_stamp_.capacity() * 4;
}

void TDRouter::reset() {
  for (NodeId v : touched_) label_[v] = kUnset;
  touched_.clear();
  heap_.clear();
  settled_ = 0;
}

void TDRouter::reach(NodeId v, Time t, std::uint32_t arc, Time key) {
  if (label_[v] == kUnset) touched_.push_back(v);
  label_[v] = t;
  via_[v] = arc;
  heap_.push_or_decrease(v, key);
}

Time TDRouter::dijkstra(NodeId source, NodeId target, Time depart) {
  reset();
  backward_ = false;
  const TDMetric& m = *metric_;
  reach(source, depart, 0, depart);
  while (!heap_.empty()) {
    auto [v, t] = heap_.pop();
    ++settled_;
    if (v == target) return t;
    for (std::uint32_t a = topo_->first_out[v]; a < topo_->first_out[v + 1]; ++a) {
      if (m.closed(a)) continue;
      const NodeId w = topo_->head[a];
      const Time at = m.exit(t, a);
      if (label_[w] == kUnset || at < label_[w]) reach(w, at, a, at);
    }
  }
  return kNever;
}

void TDRouter::one_to_many(NodeId source, Time depart, const NodeId* targets,
                           std::size_t count, Time* out) {
  reset();
  backward_ = false;
  const TDMetric& m = *metric_;
  // Count each distinct target once; stop when all are settled.
  std::vector<std::uint8_t> wanted(node_count(), 0);
  std::size_t left = 0;
  for (std::size_t i = 0; i < count; ++i) {
    if (!wanted[targets[i]]) ++left;
    wanted[targets[i]] = 1;
  }
  reach(source, depart, 0, depart);
  while (!heap_.empty() && left) {
    auto [v, t] = heap_.pop();
    ++settled_;
    if (wanted[v]) {
      wanted[v] = 0;
      --left;
    }
    for (std::uint32_t a = topo_->first_out[v]; a < topo_->first_out[v + 1]; ++a) {
      if (m.closed(a)) continue;
      const NodeId w = topo_->head[a];
      const Time at = m.exit(t, a);
      if (label_[w] == kUnset || at < label_[w]) reach(w, at, a, at);
    }
  }
  // The loop ends with every target settled, or the queue empty: every label is final.
  for (std::size_t i = 0; i < count; ++i) {
    out[i] = label_[targets[i]] == kUnset ? kNever : label_[targets[i]];
  }
}

void TDRouter::anchor_potentials(NodeId anchor, const ContractionHierarchy& lower,
                                 const UpwardGraph& walk) {
  if (lower.elimination_parent.empty()) {
    throw std::invalid_argument("CH-Potentials need a customizable hierarchy");
  }
  if (lower.node_count() != node_count()) {
    throw std::invalid_argument("the hierarchy is for a different graph");
  }
  const NodeId n = node_count();
  if (back_.size() != n) {
    back_.assign(n, kInf);
    pi_.assign(n, kInf);
    pi_stamp_.assign(n, 0);
    stamp_ = 0;
  }
  if (++stamp_ == 0) {
    std::fill(pi_stamp_.begin(), pi_stamp_.end(), 0);
    stamp_ = 1;
  }
  // Exact distances between the anchor and every node on its elimination-tree path.
  for (NodeId x : back_touched_) back_[x] = kInf;
  back_touched_.clear();
  const NodeId r = lower.rank[anchor];
  back_[r] = 0;
  back_touched_.push_back(r);
  for (NodeId x = r; x != kInvalidNode; x = lower.elimination_parent[x]) {
    const Weight d = back_[x];
    if (d == kInf) continue;
    for (std::uint32_t a = walk.first_out[x]; a < walk.first_out[x + 1]; ++a) {
      const Weight nd = add_weights(d, walk.weight[a]);
      const NodeId y = walk.head[a];
      if (nd < back_[y]) {
        if (back_[y] == kInf) back_touched_.push_back(y);
        back_[y] = nd;
      }
    }
  }
}

Weight TDRouter::potential(NodeId v, const ContractionHierarchy& lower, const UpwardGraph& up) {
  // Iterative memoized recursion over the upward graph (a DAG in rank order).
  const NodeId r = lower.rank[v];
  if (pi_stamp_[r] == stamp_) return pi_[r];
  stack_.clear();
  stack_.push_back({r, up.first_out[r]});
  pi_[r] = back_[r];
  pi_stamp_[r] = stamp_;
  while (!stack_.empty()) {
    auto& [x, next] = stack_.back();
    if (next == up.first_out[x + 1]) {
      const NodeId done = x;
      stack_.pop_back();
      if (!stack_.empty()) {
        auto& [parent, arc] = stack_.back();
        const Weight via = add_weights(up.weight[arc], pi_[done]);
        if (via < pi_[parent]) pi_[parent] = via;
        ++arc;
      }
      continue;
    }
    const NodeId y = up.head[next];
    if (up.weight[next] == kInf) {
      ++next;
      continue;
    }
    if (pi_stamp_[y] == stamp_) {
      const Weight via = add_weights(up.weight[next], pi_[y]);
      if (via < pi_[x]) pi_[x] = via;
      ++next;
      continue;
    }
    pi_[y] = back_[y];
    pi_stamp_[y] = stamp_;
    stack_.push_back({y, up.first_out[y]});
  }
  return pi_[r];
}

Time TDRouter::astar(NodeId source, NodeId target, Time depart,
                     const ContractionHierarchy& lower) {
  // Potentials are distances *to* the target: walk the target up the backward graph (arc
  // y -> x stored at x), continue from other nodes up the forward one.
  anchor_potentials(target, lower, lower.backward);
  reset();
  backward_ = false;
  const TDMetric& m = *metric_;
  const Weight p0 = potential(source, lower, lower.forward);
  if (p0 == kInf) return kNever;
  reach(source, depart, 0, depart + p0);
  while (!heap_.empty()) {
    auto [v, key] = heap_.pop();
    ++settled_;
    const Time t_v = label_[v];
    if (v == target) return t_v;
    for (std::uint32_t a = topo_->first_out[v]; a < topo_->first_out[v + 1]; ++a) {
      if (m.closed(a)) continue;
      const NodeId w = topo_->head[a];
      const Time at = m.exit(t_v, a);
      if (label_[w] != kUnset && at >= label_[w]) continue;
      const Weight p = potential(w, lower, lower.forward);
      if (p == kInf) continue;  // the target is unreachable from w
      reach(w, at, a, at + p);
    }
  }
  return kNever;
}

Time TDRouter::latest_departure(NodeId source, NodeId target, Time deadline,
                                const ContractionHierarchy* lower) {
  // Potentials, if any, are distances *from* the source: the mirror image of astar().
  if (lower) anchor_potentials(source, *lower, lower->forward);
  reset();
  backward_ = true;
  const TDMetric& m = *metric_;
  // The heap pops its minimum, and the latest departure is wanted first: keys are negated.
  // With potentials a key is -(label - pi): the latest the source could leave through v.
  Weight p = lower ? potential(target, *lower, lower->backward) : 0;
  if (p == kInf) return kNoDeparture;
  reach(target, deadline, 0, -(deadline - static_cast<Time>(p)));
  while (!heap_.empty()) {
    auto [v, key] = heap_.pop();
    ++settled_;
    const Time t_v = label_[v];
    if (v == source) return t_v;
    for (std::uint32_t i = topo_->in_first[v]; i < topo_->in_first[v + 1]; ++i) {
      const std::uint32_t a = topo_->in_arc[i];
      if (m.closed(a)) continue;
      const NodeId u = topo_->tail[a];
      const Time leave = m.latest_entry(t_v, a);
      if (label_[u] != kUnset && leave <= label_[u]) continue;
      p = lower ? potential(u, *lower, lower->backward) : 0;
      if (p == kInf) continue;  // u is unreachable from the source
      reach(u, leave, a, -(leave - static_cast<Time>(p)));
    }
  }
  return kNoDeparture;
}

std::vector<std::uint32_t> TDRouter::path_arcs(NodeId source, NodeId target) const {
  std::vector<std::uint32_t> out;
  if (backward_) {
    // Each node's via arc leads towards the target.
    if (label_[source] == kUnset) return out;
    for (NodeId v = source; v != target; v = topo_->head[via_[v]]) out.push_back(via_[v]);
    return out;
  }
  if (label_[target] == kUnset) return out;
  for (NodeId v = target; v != source; v = topo_->tail[via_[v]]) out.push_back(via_[v]);
  std::reverse(out.begin(), out.end());
  return out;
}

}  // namespace dispatch
