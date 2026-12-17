#include "ch_query.h"

#include <algorithm>
#include <stdexcept>

namespace dispatch {

namespace {
constexpr std::uint32_t kNoBucket = 0xFFFFFFFFu;
}

CHQuery::CHQuery(const ContractionHierarchy& ch)
    : ch_(&ch),
      node_count_(ch.node_count()),
      fwd_(ch.node_count()),
      bwd_(ch.node_count()),
      bucket_begin_(ch.node_count(), kNoBucket) {}

void CHQuery::rebind(const ContractionHierarchy& ch) {
  if (ch.node_count() != node_count_) {
    throw std::invalid_argument("rebind: the hierarchy is for a graph of another size");
  }
  ch_ = &ch;
}

std::size_t CHQuery::memory_bytes() const {
  auto search = [](const Search& s) {
    return s.dist.capacity() * 4 + s.parent.capacity() * 4 + s.touched.capacity() * 4 +
           s.heap.memory_bytes();
  };
  return search(fwd_) + search(bwd_) + field_.capacity() * 4 +
         buckets_.capacity() * sizeof(BucketEntry) + bucket_begin_.capacity() * 4;
}

NodeId CHQuery::settle(Search& s, const UpwardGraph& up, const UpwardGraph& stall) {
  auto [x, d] = s.heap.pop();
  ++settled_;
  for (std::uint32_t a = stall.first_out[x]; a < stall.first_out[x + 1]; ++a) {
    Weight above = s.dist[stall.head[a]];
    if (above != kInf && add_weights(above, stall.weight[a]) < d) return kInvalidNode;
  }
  for (std::uint32_t a = up.first_out[x]; a < up.first_out[x + 1]; ++a) {
    NodeId y = up.head[a];
    Weight nd = add_weights(d, up.weight[a]);
    if (nd < s.dist[y]) s.reach(y, nd, x);
  }
  return x;
}

void CHQuery::tree_walk(Search& s, NodeId from, const UpwardGraph& up) {
  s.reset();
  label(s, from, 0, kInvalidNode);
  for (NodeId x = from; x != kInvalidNode; x = ch_->elimination_parent[x]) {
    ++settled_;
    const Weight d = s.dist[x];
    if (d == kInf) continue;
    for (std::uint32_t a = up.first_out[x]; a < up.first_out[x + 1]; ++a) {
      const Weight nd = add_weights(d, up.weight[a]);
      if (nd < s.dist[up.head[a]]) label(s, up.head[a], nd, x);
    }
  }
}

Weight CHQuery::tree_bidirectional(NodeId s, NodeId t, NodeId* meet) {
  const std::vector<NodeId>& parent = ch_->elimination_parent;
  Weight best = kInf;
  // Relaxing from x cannot help once its label is no better than the best meeting: every
  // arc weight is non-negative.
  auto relax = [&](Search& side, const UpwardGraph& up, NodeId x) {
    ++settled_;
    const Weight d = side.dist[x];
    if (d == kInf || d >= best) return;
    for (std::uint32_t a = up.first_out[x]; a < up.first_out[x + 1]; ++a) {
      const Weight nd = add_weights(d, up.weight[a]);
      if (nd < side.dist[up.head[a]]) label(side, up.head[a], nd, x);
    }
  };
  label(fwd_, s, 0, kInvalidNode);
  label(bwd_, t, 0, kInvalidNode);
  // Walk the lower end up until the walks join at the lowest common ancestor; from there
  // they share every node, and each one's labels are final when it is reached.
  NodeId x = s, y = t;
  while (x != y) {
    if (y == kInvalidNode || (x != kInvalidNode && x < y)) {
      relax(fwd_, ch_->forward, x);
      x = parent[x];
    } else {
      relax(bwd_, ch_->backward, y);
      y = parent[y];
    }
  }
  for (; x != kInvalidNode; x = parent[x]) {
    const Weight through = add_weights(fwd_.dist[x], bwd_.dist[x]);
    if (through < best) {
      best = through;
      *meet = x;
    }
    relax(fwd_, ch_->forward, x);
    relax(bwd_, ch_->backward, x);
  }
  return best;
}

Weight CHQuery::bidirectional(NodeId source, NodeId target, NodeId* meet) {
  fwd_.reset();
  bwd_.reset();
  settled_ = 0;
  *meet = kInvalidNode;
  const NodeId s = ch_->rank[source], t = ch_->rank[target];
  if (s == t) {
    *meet = s;
    return 0;
  }
  if (tree()) return tree_bidirectional(s, t, meet);
  fwd_.reach(s, 0, kInvalidNode);
  bwd_.reach(t, 0, kInvalidNode);
  Weight best = kInf;
  while (true) {
    // A side is finished once nothing left in its queue can beat the best meeting found.
    const bool forward_live = !fwd_.heap.empty() && fwd_.heap.min_key() < best;
    const bool backward_live = !bwd_.heap.empty() && bwd_.heap.min_key() < best;
    if (!forward_live && !backward_live) break;
    const bool forward =
        forward_live && (!backward_live || fwd_.heap.min_key() <= bwd_.heap.min_key());
    Search& self = forward ? fwd_ : bwd_;
    const Search& other = forward ? bwd_ : fwd_;
    NodeId x = forward ? settle(fwd_, ch_->forward, ch_->backward)
                       : settle(bwd_, ch_->backward, ch_->forward);
    if (x == kInvalidNode || other.dist[x] == kInf) continue;
    Weight through = add_weights(self.dist[x], other.dist[x]);
    if (through < best) {
      best = through;
      *meet = x;
    }
  }
  return best;
}

Weight CHQuery::distance(NodeId source, NodeId target) {
  NodeId meet;
  return bidirectional(source, target, &meet);
}

NodeId CHQuery::middle_of(NodeId from, NodeId to) const {
  // An arc between two nodes lives in exactly one place: at the lower-ranked end, in the
  // forward graph if it points up and in the backward graph if it points down.
  const UpwardGraph& g = from < to ? ch_->forward : ch_->backward;
  const NodeId low = std::min(from, to), high = std::max(from, to);
  auto begin = g.head.begin() + g.first_out[low];
  auto end = g.head.begin() + g.first_out[low + 1];
  auto it = std::lower_bound(begin, end, high);
  return g.middle[static_cast<std::size_t>(it - g.head.begin())];
}

void CHQuery::unpack(NodeId from, NodeId to, std::vector<NodeId>& out) {
  // Appends the original-graph nodes after `from` up to and including `to`.
  std::vector<std::pair<NodeId, NodeId>>& stack = stack_;
  stack.clear();
  stack.emplace_back(from, to);
  while (!stack.empty()) {
    auto [x, y] = stack.back();
    stack.pop_back();
    NodeId m = middle_of(x, y);
    if (m == kInvalidNode) {
      out.push_back(ch_->order[y]);
    } else {
      stack.emplace_back(m, y);  // second half, done after the first
      stack.emplace_back(x, m);
    }
  }
}

std::vector<NodeId> CHQuery::path(NodeId source, NodeId target, Weight* distance) {
  NodeId meet;
  Weight d = bidirectional(source, target, &meet);
  if (distance != nullptr) *distance = d;
  std::vector<NodeId> out;
  if (d == kInf) return out;
  // The search path in rank space: up from the source to the meeting node, then down.
  // Parents only ever point at settled nodes, whose labels are final, so both chains are
  // intact even though the searches went on after the meeting node was found.
  const NodeId s = ch_->rank[source], t = ch_->rank[target];
  std::vector<NodeId> nodes;
  for (NodeId x = meet; x != s; x = fwd_.parent[x]) nodes.push_back(x);
  nodes.push_back(s);
  std::reverse(nodes.begin(), nodes.end());
  for (NodeId x = meet; x != t;) {
    x = bwd_.parent[x];
    nodes.push_back(x);
  }
  out.push_back(source);
  for (std::size_t i = 0; i + 1 < nodes.size(); ++i) unpack(nodes[i], nodes[i + 1], out);
  return out;
}

void CHQuery::distance_table(const NodeId* sources, std::size_t source_count,
                             const NodeId* targets, std::size_t target_count, Weight* out) {
  std::fill(out, out + source_count * target_count, kInf);
  settled_ = 0;
  if (source_count == 0 || target_count == 0) return;

  buckets_.clear();
  for (std::size_t j = 0; j < target_count; ++j) {
    const NodeId t = ch_->rank[targets[j]];
    if (tree()) {
      tree_walk(bwd_, t, ch_->backward);
      for (NodeId x = t; x != kInvalidNode; x = ch_->elimination_parent[x]) {
        if (bwd_.dist[x] != kInf) {
          buckets_.push_back({x, static_cast<std::uint32_t>(j), bwd_.dist[x]});
        }
      }
      continue;
    }
    bwd_.reset();
    bwd_.reach(t, 0, kInvalidNode);
    while (!bwd_.heap.empty()) {
      NodeId x = settle(bwd_, ch_->backward, ch_->forward);
      if (x != kInvalidNode) {
        buckets_.push_back({x, static_cast<std::uint32_t>(j), bwd_.dist[x]});
      }
    }
  }
  std::sort(buckets_.begin(), buckets_.end(), [](const BucketEntry& a, const BucketEntry& b) {
    return a.node != b.node ? a.node < b.node : a.target < b.target;
  });
  for (std::size_t k = 0; k < buckets_.size(); ++k) {
    if (k == 0 || buckets_[k].node != buckets_[k - 1].node) {
      bucket_begin_[buckets_[k].node] = static_cast<std::uint32_t>(k);
    }
  }

  // Once every target has a finite distance, a forward search can stop as soon as its
  // queue's minimum reaches the largest of them. Recomputing that maximum costs
  // target_count, so it is refreshed only every target_count / 16 settled nodes.
  const std::size_t refresh = std::max<std::size_t>(1, target_count / 16);
  for (std::size_t i = 0; i < source_count; ++i) {
    Weight* row = out + i * target_count;
    if (tree()) {
      const NodeId s = ch_->rank[sources[i]];
      tree_walk(fwd_, s, ch_->forward);
      for (NodeId x = s; x != kInvalidNode; x = ch_->elimination_parent[x]) {
        const Weight dx = fwd_.dist[x];
        if (dx == kInf || bucket_begin_[x] == kNoBucket) continue;
        for (std::size_t k = bucket_begin_[x]; k < buckets_.size() && buckets_[k].node == x; ++k) {
          Weight through = add_weights(dx, buckets_[k].dist);
          Weight& cell = row[buckets_[k].target];
          if (through < cell) cell = through;
        }
      }
      continue;
    }
    fwd_.reset();
    fwd_.reach(ch_->rank[sources[i]], 0, kInvalidNode);
    Weight bound = kInf;
    std::size_t since_refresh = 0;
    while (!fwd_.heap.empty() && fwd_.heap.min_key() < bound) {
      NodeId x = settle(fwd_, ch_->forward, ch_->backward);
      if (x != kInvalidNode && bucket_begin_[x] != kNoBucket) {
        const Weight dx = fwd_.dist[x];
        for (std::size_t k = bucket_begin_[x]; k < buckets_.size() && buckets_[k].node == x; ++k) {
          Weight through = add_weights(dx, buckets_[k].dist);
          Weight& cell = row[buckets_[k].target];
          if (through < cell) cell = through;
        }
      }
      if (++since_refresh >= refresh) {
        since_refresh = 0;
        bound = *std::max_element(row, row + target_count);
      }
    }
  }
  for (const BucketEntry& e : buckets_) bucket_begin_[e.node] = kNoBucket;
}

void CHQuery::distances_to_all(NodeId target, Weight* out) {
  const NodeId n = ch_->node_count();
  settled_ = 0;
  if (tree()) {
    tree_walk(bwd_, ch_->rank[target], ch_->backward);
  } else {
    bwd_.reset();
    bwd_.reach(ch_->rank[target], 0, kInvalidNode);
    while (!bwd_.heap.empty()) settle(bwd_, ch_->backward, ch_->forward);
  }
  // d(x, target) = min(label from the upward search, min over upward arcs x -> y of
  // w + d(y, target)). Every y is higher than x, so a descending sweep has it ready.
  field_.resize(n);
  const UpwardGraph& up = ch_->forward;
  for (NodeId x = n; x-- > 0;) {
    Weight d = bwd_.dist[x];
    for (std::uint32_t a = up.first_out[x]; a < up.first_out[x + 1]; ++a) {
      Weight through = add_weights(up.weight[a], field_[up.head[a]]);
      if (through < d) d = through;
    }
    field_[x] = d;
  }
  for (NodeId v = 0; v < n; ++v) out[v] = field_[ch_->rank[v]];
}

void CHQuery::distances_from_all(NodeId source, Weight* out) {
  const NodeId n = ch_->node_count();
  settled_ = 0;
  if (tree()) {
    tree_walk(fwd_, ch_->rank[source], ch_->forward);
  } else {
    fwd_.reset();
    fwd_.reach(ch_->rank[source], 0, kInvalidNode);
    while (!fwd_.heap.empty()) settle(fwd_, ch_->forward, ch_->backward);
  }
  field_.resize(n);
  const UpwardGraph& down = ch_->backward;  // arcs y -> x from higher y, stored at x
  for (NodeId x = n; x-- > 0;) {
    Weight d = fwd_.dist[x];
    for (std::uint32_t a = down.first_out[x]; a < down.first_out[x + 1]; ++a) {
      Weight through = add_weights(field_[down.head[a]], down.weight[a]);
      if (through < d) d = through;
    }
    field_[x] = d;
  }
  for (NodeId v = 0; v < n; ++v) out[v] = field_[ch_->rank[v]];
}

}  // namespace dispatch
