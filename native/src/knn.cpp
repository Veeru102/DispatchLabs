#include "knn.h"

#include <algorithm>
#include <stdexcept>

namespace dispatch {

namespace {

// Applies the per-query exclusions to `count` and undoes them on scope exit, so a query that
// throws (it does not, but a future one might) cannot leave objects hidden.
class Exclusions {
 public:
  Exclusions(std::vector<std::int32_t>& count, const NodeId* nodes, std::size_t n)
      : count_(count), nodes_(nodes), n_(n) {
    for (std::size_t i = 0; i < n_; ++i) {
      if (nodes_[i] >= count_.size()) throw std::out_of_range("excluded node out of range");
    }
    for (std::size_t i = 0; i < n_; ++i) --count_[nodes_[i]];
  }
  ~Exclusions() {
    for (std::size_t i = 0; i < n_; ++i) ++count_[nodes_[i]];
  }
  Exclusions(const Exclusions&) = delete;
  Exclusions& operator=(const Exclusions&) = delete;

 private:
  std::vector<std::int32_t>& count_;
  const NodeId* nodes_;
  std::size_t n_;
};

inline std::uint64_t key_of(Weight d, NodeId v) {
  return (static_cast<std::uint64_t>(d) << 32) | v;
}

}  // namespace

// -- incremental network expansion --------------------------------------------------------

NetworkExpansionKNN::NetworkExpansionKNN(const Graph& graph)
    : count_(graph.node_count(), 0), dist_(graph.node_count(), kInf), heap_(graph.node_count()) {
  const NodeId n = graph.node_count();
  reverse_.first_out.assign(n + 1, 0);
  for (NodeId h : graph.head) ++reverse_.first_out[h + 1];
  for (NodeId v = 0; v < n; ++v) reverse_.first_out[v + 1] += reverse_.first_out[v];
  reverse_.head.resize(graph.head.size());
  reverse_.weight.resize(graph.head.size());
  slot_of_.resize(graph.head.size());
  std::vector<std::uint32_t> fill(reverse_.first_out.begin(), reverse_.first_out.end() - 1);
  for (NodeId u = 0; u < n; ++u) {
    for (std::uint32_t a = graph.first_out[u]; a < graph.first_out[u + 1]; ++a) {
      std::uint32_t slot = fill[graph.head[a]]++;
      reverse_.head[slot] = u;
      reverse_.weight[slot] = graph.weight[a];
      slot_of_[a] = slot;
    }
  }
}

void NetworkExpansionKNN::set_weights(const Weight* weights, std::size_t count) {
  if (count != slot_of_.size()) throw std::invalid_argument("one weight per arc is required");
  for (std::size_t a = 0; a < count; ++a) reverse_.weight[slot_of_[a]] = weights[a];
}

void NetworkExpansionKNN::add(NodeId v) {
  if (v >= count_.size()) throw std::out_of_range("node out of range");
  ++count_[v];
  ++size_;
}

void NetworkExpansionKNN::remove(NodeId v) {
  if (v >= count_.size()) throw std::out_of_range("node out of range");
  if (count_[v] <= 0) throw std::invalid_argument("no object at this node");
  --count_[v];
  --size_;
}

void NetworkExpansionKNN::nearest(NodeId q, std::uint32_t k, const NodeId* excluded,
                                  std::size_t excluded_count, std::vector<Neighbour>& out) {
  out.clear();
  settled_ = 0;
  if (q >= count_.size()) throw std::out_of_range("query node out of range");
  if (k == 0) return;
  Exclusions scope(count_, excluded, excluded_count);

  for (NodeId x : touched_) dist_[x] = kInf;
  touched_.clear();
  heap_.clear();
  dist_[q] = 0;
  touched_.push_back(q);
  heap_.push(q, key_of(0, q));

  std::uint64_t found = 0;
  Weight kth = kInf;
  while (!heap_.empty()) {
    auto [x, key] = heap_.pop();
    const Weight d = static_cast<Weight>(key >> 32);
    // Past the k-th distance nothing can join: every tie at it has already been settled,
    // because equal keys come out before any larger one.
    if (d > kth) break;
    ++settled_;
    if (count_[x] > 0) {
      out.push_back({x, d});
      found += static_cast<std::uint64_t>(count_[x]);
      if (found >= k && kth == kInf) kth = d;
    }
    for (std::uint32_t a = reverse_.first_out[x]; a < reverse_.first_out[x + 1]; ++a) {
      const NodeId y = reverse_.head[a];
      const Weight nd = add_weights(d, reverse_.weight[a]);
      if (nd < dist_[y]) {
        if (dist_[y] == kInf) touched_.push_back(y);
        dist_[y] = nd;
        heap_.push_or_decrease(y, key_of(nd, y));
      }
    }
  }
  // Settled in (distance, node) order among what was queued, but a zero-weight arc can
  // queue a node at an already-settled distance with a smaller id. Sorting restores the
  // documented order; it is a handful of entries.
  std::sort(out.begin(), out.end(), [](const Neighbour& a, const Neighbour& b) {
    return a.dist != b.dist ? a.dist < b.dist : a.node < b.node;
  });
}

std::size_t NetworkExpansionKNN::memory_bytes() const {
  return reverse_.first_out.capacity() * 4 + reverse_.head.capacity() * 4 +
         reverse_.weight.capacity() * 4 + count_.capacity() * 4 + dist_.capacity() * 4 +
         touched_.capacity() * 4 + slot_of_.capacity() * 4 + heap_.memory_bytes();
}

// -- buckets on a contraction hierarchy ---------------------------------------------------

BucketKNN::BucketKNN(const ContractionHierarchy& ch)
    : ch_(ch),
      buckets_(ch.node_count()),
      count_(ch.node_count(), 0),
      dist_(ch.node_count(), kInf),
      heap_(ch.node_count()),
      best_(ch.node_count(), kInf) {}

void BucketKNN::upward_space(NodeId r) {
  // A forward upward search with stall-on-demand. A stalled node's label is not its
  // distance, and it is never the top of a shortest up-down path, so it gets no entry.
  space_.clear();
  settled_ = 0;
  for (NodeId x : touched_) dist_[x] = kInf;
  touched_.clear();
  heap_.clear();
  dist_[r] = 0;
  touched_.push_back(r);
  heap_.push(r, 0);
  const UpwardGraph& up = ch_.forward;
  const UpwardGraph& stall = ch_.backward;
  while (!heap_.empty()) {
    auto [x, d] = heap_.pop();
    ++settled_;
    bool stalled = false;
    for (std::uint32_t a = stall.first_out[x]; a < stall.first_out[x + 1]; ++a) {
      const Weight above = dist_[stall.head[a]];
      if (above != kInf && add_weights(above, stall.weight[a]) < d) {
        stalled = true;
        break;
      }
    }
    if (stalled) continue;
    space_.emplace_back(x, d);
    for (std::uint32_t a = up.first_out[x]; a < up.first_out[x + 1]; ++a) {
      const NodeId y = up.head[a];
      const Weight nd = add_weights(d, up.weight[a]);
      if (nd < dist_[y]) {
        if (dist_[y] == kInf) touched_.push_back(y);
        dist_[y] = nd;
        heap_.push_or_decrease(y, nd);
      }
    }
  }
}

void BucketKNN::add(NodeId v) {
  if (v >= count_.size()) throw std::out_of_range("node out of range");
  ++size_;
  settled_ = 0;
  if (count_[v]++ > 0) return;  // entries are per node, shared by every object there
  upward_space(ch_.rank[v]);
  for (auto [x, d] : space_) {
    std::vector<Entry>& bucket = buckets_[x];
    const Entry e{d, v};
    bucket.insert(std::upper_bound(bucket.begin(), bucket.end(), e), e);
  }
  entries_ += space_.size();
  spaces_.emplace(v, space_);
}

void BucketKNN::remove(NodeId v) {
  if (v >= count_.size()) throw std::out_of_range("node out of range");
  if (count_[v] <= 0) throw std::invalid_argument("no object at this node");
  --size_;
  settled_ = 0;
  if (--count_[v] > 0) return;
  auto found = spaces_.find(v);
  if (found == spaces_.end()) throw std::logic_error("no search space stored for this node");
  const std::vector<std::pair<NodeId, Weight>>& space = found->second;
  for (auto [x, d] : space) {
    std::vector<Entry>& bucket = buckets_[x];
    auto it = std::lower_bound(bucket.begin(), bucket.end(), Entry{d, v});
    if (it == bucket.end() || it->node != v || it->dist != d) {
      throw std::logic_error("bucket entry missing on removal");
    }
    bucket.erase(it);
  }
  entries_ -= space.size();
  settled_ = space.size();  // no search: the cost is the entries erased
  spaces_.erase(found);
}

void BucketKNN::recompute_bound(std::uint32_t k) {
  // The k-th smallest tentative distance, counting each node once per object on it. A
  // tentative distance only ever falls and the candidate set only grows, so this is always
  // at least the true k-th distance: pruning on it never discards an answer.
  scratch_.clear();
  std::uint64_t total = 0;
  for (NodeId v : candidates_) {
    if (count_[v] > 0) {
      scratch_.emplace_back(best_[v], count_[v]);
      total += static_cast<std::uint64_t>(count_[v]);
    }
  }
  if (total < k) {
    bound_ = kInf;
    return;
  }
  std::sort(scratch_.begin(), scratch_.end());
  std::uint64_t seen = 0;
  for (auto [d, c] : scratch_) {
    seen += static_cast<std::uint64_t>(c);
    if (seen >= k) {
      bound_ = d;
      return;
    }
  }
}

void BucketKNN::nearest(NodeId q, std::uint32_t k, const NodeId* excluded,
                        std::size_t excluded_count, std::vector<Neighbour>& out) {
  out.clear();
  settled_ = 0;
  scanned_ = 0;
  if (q >= count_.size()) throw std::out_of_range("query node out of range");
  if (k == 0) return;
  Exclusions scope(count_, excluded, excluded_count);

  for (NodeId v : candidates_) best_[v] = kInf;
  candidates_.clear();
  bound_ = kInf;

  for (NodeId x : touched_) dist_[x] = kInf;
  touched_.clear();
  heap_.clear();
  const NodeId r = ch_.rank[q];
  dist_[r] = 0;
  touched_.push_back(r);
  heap_.push(r, 0);
  const UpwardGraph& up = ch_.backward;
  const UpwardGraph& stall = ch_.forward;
  // Recomputing the bound costs a sort of the candidates; once there are at least k of them
  // it is redone whenever a bucket scan has improved one, which on road networks is a few
  // dozen times per query.
  while (!heap_.empty() && heap_.min_key() <= bound_) {
    auto [x, d] = heap_.pop();
    ++settled_;
    bool stalled = false;
    for (std::uint32_t a = stall.first_out[x]; a < stall.first_out[x + 1]; ++a) {
      const Weight above = dist_[stall.head[a]];
      if (above != kInf && add_weights(above, stall.weight[a]) < d) {
        stalled = true;
        break;
      }
    }
    if (stalled) continue;
    bool improved = false;
    for (const Entry& e : buckets_[x]) {
      ++scanned_;
      const Weight through = add_weights(d, e.dist);
      if (through > bound_) break;  // sorted: every later entry is at least as far
      if (count_[e.node] <= 0) continue;  // excluded for this query
      if (through < best_[e.node]) {
        if (best_[e.node] == kInf) candidates_.push_back(e.node);
        best_[e.node] = through;
        improved = true;
      }
    }
    if (improved) recompute_bound(k);
    for (std::uint32_t a = up.first_out[x]; a < up.first_out[x + 1]; ++a) {
      const NodeId y = up.head[a];
      const Weight nd = add_weights(d, up.weight[a]);
      if (nd < dist_[y]) {
        if (dist_[y] == kInf) touched_.push_back(y);
        dist_[y] = nd;
        heap_.push_or_decrease(y, nd);
      }
    }
  }
  for (NodeId v : candidates_) {
    if (count_[v] > 0 && best_[v] <= bound_) out.push_back({v, best_[v]});
  }
  std::sort(out.begin(), out.end(), [](const Neighbour& a, const Neighbour& b) {
    return a.dist != b.dist ? a.dist < b.dist : a.node < b.node;
  });
}

std::size_t BucketKNN::memory_bytes() const {
  std::size_t bytes = buckets_.capacity() * sizeof(std::vector<Entry>);
  for (const auto& b : buckets_) bytes += b.capacity() * sizeof(Entry);
  for (const auto& [v, space] : spaces_) {
    bytes += sizeof(v) + sizeof(space) + space.capacity() * sizeof(std::pair<NodeId, Weight>);
  }
  return bytes + count_.capacity() * 4 + dist_.capacity() * 4 + touched_.capacity() * 4 +
         heap_.memory_bytes() + best_.capacity() * 4 + candidates_.capacity() * 4 +
         space_.capacity() * sizeof(std::pair<NodeId, Weight>) +
         scratch_.capacity() * sizeof(std::pair<Weight, std::int32_t>);
}

}  // namespace dispatch
