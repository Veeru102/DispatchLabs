#include "td.h"

#include <algorithm>
#include <stdexcept>

namespace dispatch {

TDRouter::TDRouter(const Graph& topology)
    : first_out_(topology.first_out),
      head_(topology.head),
      tail_(topology.head.size()),
      arrival_(topology.node_count(), kNever),
      via_(topology.node_count(), 0),
      heap_(topology.node_count()) {
  for (NodeId v = 0; v < topology.node_count(); ++v) {
    for (std::uint32_t a = first_out_[v]; a < first_out_[v + 1]; ++a) tail_[a] = v;
  }
  // A single epoch of zero-time arcs, all closed, until set_metric().
  starts_ = {0};
  times_.assign(head_.size(), 0);
  closed_.assign(head_.size(), 1);
}

void TDRouter::set_metric(std::vector<Time> starts, std::vector<Weight> times,
                          std::vector<std::uint8_t> closed) {
  if (starts.empty() || times.size() != starts.size() * head_.size() ||
      closed.size() != head_.size()) {
    throw std::invalid_argument("metric shape does not match the graph");
  }
  for (std::size_t e = 1; e < starts.size(); ++e) {
    if (starts[e] <= starts[e - 1]) throw std::invalid_argument("epoch starts must increase");
  }
  const std::size_t m = head_.size();
  for (std::size_t a = 0; a < m; ++a) {
    bool zero = times[a] == 0;
    for (std::size_t e = 0; e < starts.size(); ++e) {
      const Weight w = times[e * m + a];
      if (w == kInf) throw std::invalid_argument("arc times must be finite; close arcs instead");
      if ((w == 0) != zero) throw std::invalid_argument("a zero-time arc must be zero throughout");
    }
  }
  starts_ = std::move(starts);
  times_ = std::move(times);
  closed_ = std::move(closed);
}

std::uint32_t TDRouter::epoch_of(Time t) const {
  auto it = std::upper_bound(starts_.begin(), starts_.end(), t);
  return it == starts_.begin() ? 0 : static_cast<std::uint32_t>(it - starts_.begin() - 1);
}

Time TDRouter::exit(Time t, std::uint32_t arc) const {
  const std::size_t m = head_.size();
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

std::size_t TDRouter::memory_bytes() const {
  return first_out_.capacity() * 4 + head_.capacity() * 4 + tail_.capacity() * 4 +
         starts_.capacity() * 8 + times_.capacity() * 4 + closed_.capacity() +
         arrival_.capacity() * 8 + via_.capacity() * 4 + touched_.capacity() * 4 +
         heap_.memory_bytes() + back_.capacity() * 4 + pi_.capacity() * 4 +
         pi_stamp_.capacity() * 4;
}

void TDRouter::reset() {
  for (NodeId v : touched_) arrival_[v] = kNever;
  touched_.clear();
  heap_.clear();
  settled_ = 0;
}

void TDRouter::reach(NodeId v, Time t, std::uint32_t arc, Time key) {
  if (arrival_[v] == kNever) touched_.push_back(v);
  arrival_[v] = t;
  via_[v] = arc;
  heap_.push_or_decrease(v, key);
}

Time TDRouter::dijkstra(NodeId source, NodeId target, Time depart) {
  reset();
  reach(source, depart, 0, depart);
  while (!heap_.empty()) {
    auto [v, t] = heap_.pop();
    ++settled_;
    if (v == target) return t;
    for (std::uint32_t a = first_out_[v]; a < first_out_[v + 1]; ++a) {
      if (closed_[a]) continue;
      const NodeId w = head_[a];
      const Time at = exit(t, a);
      if (arrival_[w] == kNever || at < arrival_[w]) reach(w, at, a, at);
    }
  }
  return kNever;
}

void TDRouter::one_to_many(NodeId source, Time depart, const NodeId* targets,
                           std::size_t count, Time* out) {
  reset();
  // Count each distinct target once; stop when all are settled.
  std::vector<std::uint8_t> wanted(first_out_.size() - 1, 0);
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
    for (std::uint32_t a = first_out_[v]; a < first_out_[v + 1]; ++a) {
      if (closed_[a]) continue;
      const NodeId w = head_[a];
      const Time at = exit(t, a);
      if (arrival_[w] == kNever || at < arrival_[w]) reach(w, at, a, at);
    }
  }
  // The loop ends with every target settled, or the queue empty: every label is final.
  for (std::size_t i = 0; i < count; ++i) out[i] = arrival_[targets[i]];
}

Weight TDRouter::potential(NodeId v, const ContractionHierarchy& lower) {
  // Iterative memoized recursion over the upward graph (a DAG in rank order).
  const UpwardGraph& up = lower.forward;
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
  // Backward distances to the target, on the target's elimination-tree path.
  for (NodeId x : back_touched_) back_[x] = kInf;
  back_touched_.clear();
  const NodeId t = lower.rank[target];
  back_[t] = 0;
  back_touched_.push_back(t);
  const UpwardGraph& down = lower.backward;
  for (NodeId x = t; x != kInvalidNode; x = lower.elimination_parent[x]) {
    const Weight d = back_[x];
    if (d == kInf) continue;
    for (std::uint32_t a = down.first_out[x]; a < down.first_out[x + 1]; ++a) {
      const Weight nd = add_weights(d, down.weight[a]);
      const NodeId y = down.head[a];
      if (nd < back_[y]) {
        if (back_[y] == kInf) back_touched_.push_back(y);
        back_[y] = nd;
      }
    }
  }

  reset();
  const Weight p0 = potential(source, lower);
  if (p0 == kInf) return kNever;
  reach(source, depart, 0, depart + p0);
  while (!heap_.empty()) {
    auto [v, key] = heap_.pop();
    ++settled_;
    const Time t_v = arrival_[v];
    if (v == target) return t_v;
    for (std::uint32_t a = first_out_[v]; a < first_out_[v + 1]; ++a) {
      if (closed_[a]) continue;
      const NodeId w = head_[a];
      const Time at = exit(t_v, a);
      if (arrival_[w] != kNever && at >= arrival_[w]) continue;
      const Weight p = potential(w, lower);
      if (p == kInf) continue;  // the target is unreachable from w
      reach(w, at, a, at + p);
    }
  }
  return kNever;
}

std::vector<std::uint32_t> TDRouter::path_arcs(NodeId source, NodeId target) const {
  std::vector<std::uint32_t> out;
  if (arrival_[target] == kNever) return out;
  for (NodeId v = target; v != source; v = tail_[via_[v]]) out.push_back(via_[v]);
  std::reverse(out.begin(), out.end());
  return out;
}

}  // namespace dispatch
