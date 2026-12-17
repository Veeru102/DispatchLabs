#include "cch.h"

#include <algorithm>
#include <chrono>
#include <queue>
#include <stdexcept>

namespace dispatch {
namespace {

constexpr std::uint32_t kNone = 0xFFFFFFFFu;

double since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

}  // namespace

CustomizableCH::CustomizableCH(const Graph& topology, const std::vector<NodeId>& order) {
  auto started = std::chrono::steady_clock::now();
  if (topology.first_out.empty() || topology.first_out.back() != topology.head.size()) {
    throw std::invalid_argument("malformed CSR graph");
  }
  const NodeId n = topology.node_count();
  if (order.size() != n) throw std::invalid_argument("order must list every node once");
  ch_.order = order;
  ch_.rank.assign(n, kInvalidNode);
  for (NodeId r = 0; r < n; ++r) {
    if (order[r] >= n || ch_.rank[order[r]] != kInvalidNode) {
      throw std::invalid_argument("order is not a permutation");
    }
    ch_.rank[order[r]] = r;
  }

  // Chordal completion. Contracting x connects all its upper neighbours to each other; it
  // is enough to hand them to the lowest one, which passes them on when it is contracted.
  std::vector<std::vector<NodeId>> up(n);
  for (NodeId u = 0; u < n; ++u) {
    for (std::uint32_t a = topology.first_out[u]; a < topology.first_out[u + 1]; ++a) {
      const NodeId v = topology.head[a];
      if (v == u) continue;
      const NodeId ru = ch_.rank[u], rv = ch_.rank[v];
      up[std::min(ru, rv)].push_back(std::max(ru, rv));
    }
  }
  for (NodeId x = 0; x < n; ++x) {
    auto& list = up[x];
    std::sort(list.begin(), list.end());
    list.erase(std::unique(list.begin(), list.end()), list.end());
    if (list.size() > 1) {
      auto& parent = up[list[0]];
      parent.insert(parent.end(), list.begin() + 1, list.end());
    }
  }

  UpwardGraph& fw = ch_.forward;
  fw.first_out.assign(n + 1, 0);
  for (NodeId x = 0; x < n; ++x) {
    fw.first_out[x + 1] = fw.first_out[x] + static_cast<std::uint32_t>(up[x].size());
  }
  const std::uint32_t m = fw.first_out[n];
  fw.head.reserve(m);
  arc_tail_.reserve(m);
  for (NodeId x = 0; x < n; ++x) {
    fw.head.insert(fw.head.end(), up[x].begin(), up[x].end());
    arc_tail_.insert(arc_tail_.end(), up[x].size(), x);
    std::vector<NodeId>().swap(up[x]);
  }
  fw.weight.assign(m, kInf);
  fw.middle.assign(m, kInvalidNode);
  ch_.backward = fw;
  ch_.elimination_parent.assign(n, kInvalidNode);
  for (NodeId x = 0; x < n; ++x) {
    if (fw.first_out[x] < fw.first_out[x + 1]) ch_.elimination_parent[x] = fw.head[fw.first_out[x]];
  }

  // Lower neighbours of each node, by tail: what a partial update intersects.
  down_first_.assign(n + 1, 0);
  for (NodeId y : fw.head) ++down_first_[y + 1];
  for (NodeId y = 0; y < n; ++y) down_first_[y + 1] += down_first_[y];
  down_tail_.resize(m);
  down_arc_.resize(m);
  std::vector<std::uint32_t> fill(down_first_.begin(), down_first_.end() - 1);
  for (std::uint32_t a = 0; a < m; ++a) {
    const std::uint32_t at = fill[fw.head[a]]++;
    down_tail_[at] = arc_tail_[a];  // arcs are visited by ascending tail: lists come sorted
    down_arc_[at] = a;
  }

  const std::uint32_t inputs = topology.arc_count();
  input_arc_.assign(inputs, kNone);
  input_up_.assign(inputs, 0);
  inputs_first_.assign(m + 1, 0);
  for (NodeId u = 0; u < n; ++u) {
    for (std::uint32_t a = topology.first_out[u]; a < topology.first_out[u + 1]; ++a) {
      const NodeId v = topology.head[a];
      if (v == u) continue;
      const NodeId ru = ch_.rank[u], rv = ch_.rank[v];
      input_arc_[a] = find_arc(std::min(ru, rv), std::max(ru, rv));
      input_up_[a] = ru < rv ? 1 : 0;
      ++inputs_first_[input_arc_[a] + 1];
    }
  }
  for (std::uint32_t a = 0; a < m; ++a) inputs_first_[a + 1] += inputs_first_[a];
  inputs_.resize(inputs_first_[m]);
  fill.assign(inputs_first_.begin(), inputs_first_.end() - 1);
  for (std::uint32_t e = 0; e < inputs; ++e) {
    if (input_arc_[e] != kNone) inputs_[fill[input_arc_[e]]++] = e;
  }
  input_weight_.assign(inputs, kInf);
  queued_.assign(m, 0);
  for (NodeId x = 0; x < n; ++x) {
    const std::uint64_t d = fw.first_out[x + 1] - fw.first_out[x];
    triangles_ += d * (d - (d > 0 ? 1 : 0)) / 2;
  }
  ch_.options.witness_settle_limit = 0;
  ch_.stats.input_arcs = inputs;
  ch_.stats.shortcuts = m;
  build_seconds_ = since(started);
  ch_.stats.seconds = build_seconds_;
}

std::uint32_t CustomizableCH::find_arc(NodeId low, NodeId high) const {
  const UpwardGraph& fw = ch_.forward;
  auto b = fw.head.begin() + fw.first_out[low], e = fw.head.begin() + fw.first_out[low + 1];
  auto it = std::lower_bound(b, e, high);
  if (it == e || *it != high) throw std::logic_error("CCH arc missing: order not chordal");
  return static_cast<std::uint32_t>(it - fw.head.begin());
}

void CustomizableCH::customize(const std::vector<Weight>& weights) {
  if (weights.size() != input_weight_.size()) {
    throw std::invalid_argument("one weight per topology arc is required");
  }
  auto started = std::chrono::steady_clock::now();
  input_weight_ = weights;
  UpwardGraph& fw = ch_.forward;
  UpwardGraph& bw = ch_.backward;
  std::fill(fw.weight.begin(), fw.weight.end(), kInf);
  std::fill(bw.weight.begin(), bw.weight.end(), kInf);
  std::fill(fw.middle.begin(), fw.middle.end(), kInvalidNode);
  std::fill(bw.middle.begin(), bw.middle.end(), kInvalidNode);
  for (std::uint32_t e = 0; e < input_arc_.size(); ++e) {
    const std::uint32_t a = input_arc_[e];
    if (a == kNone) continue;
    Weight& w = input_up_[e] ? fw.weight[a] : bw.weight[a];
    w = std::min(w, weights[e]);
  }

  // Bottom up, pulling: x's upward arcs take every triangle below them, from the lowest
  // bottom node y up (the order update() rescans them in, so ties resolve identically).
  // Every arc below x is final by then, and the writes all land in x's own arcs.
  std::uint64_t triangles = 0;
  const NodeId n = ch_.node_count();
  arc_of_head_.resize(n);
  for (NodeId x = 0; x < n; ++x) {
    for (std::uint32_t a = fw.first_out[x]; a < fw.first_out[x + 1]; ++a) {
      arc_of_head_[fw.head[a]] = a;
    }
    for (std::uint32_t k = down_first_[x]; k < down_first_[x + 1]; ++k) {
      const NodeId y = down_tail_[k];
      const std::uint32_t yx = down_arc_[k];
      const Weight x_to_y = bw.weight[yx], y_to_x = fw.weight[yx];
      // y's upper neighbours above x are all upper neighbours of x (y's are a clique).
      for (std::uint32_t yz = fw.first_out[y + 1]; yz-- > fw.first_out[y];) {
        const NodeId z = fw.head[yz];
        if (z <= x) break;
        const std::uint32_t xz = arc_of_head_[z];
        ++triangles;
        const Weight there = add_weights(x_to_y, fw.weight[yz]);  // x -> y -> z
        if (there < fw.weight[xz]) {
          fw.weight[xz] = there;
          fw.middle[xz] = y;
        }
        const Weight back = add_weights(bw.weight[yz], y_to_x);  // z -> y -> x
        if (back < bw.weight[xz]) {
          bw.weight[xz] = back;
          bw.middle[xz] = y;
        }
      }
    }
  }
  customized_ = true;
  last_ = CustomizationStats{};
  last_.triangles = triangles;
  last_.seconds = since(started);
}

void CustomizableCH::reevaluate(std::uint32_t arc, Weight& up, Weight& down, NodeId& up_mid,
                                NodeId& down_mid, std::uint64_t& triangles) const {
  const UpwardGraph& fw = ch_.forward;
  const UpwardGraph& bw = ch_.backward;
  up = down = kInf;
  up_mid = down_mid = kInvalidNode;
  for (std::uint32_t k = inputs_first_[arc]; k < inputs_first_[arc + 1]; ++k) {
    const std::uint32_t e = inputs_[k];
    Weight& w = input_up_[e] ? up : down;
    w = std::min(w, input_weight_[e]);
  }
  // Lower triangles, ascending by their bottom node exactly as customize() applies them.
  const NodeId lo = arc_tail_[arc], hi = fw.head[arc];
  std::uint32_t p = down_first_[lo], pe = down_first_[lo + 1];
  std::uint32_t q = down_first_[hi], qe = down_first_[hi + 1];
  while (p < pe && q < qe) {
    if (down_tail_[p] < down_tail_[q]) {
      ++p;
    } else if (down_tail_[q] < down_tail_[p]) {
      ++q;
    } else {
      const NodeId x = down_tail_[p];
      const std::uint32_t ai = down_arc_[p], aj = down_arc_[q];  // x-lo, x-hi
      ++triangles;
      const Weight there = add_weights(bw.weight[ai], fw.weight[aj]);
      if (there < up) {
        up = there;
        up_mid = x;
      }
      const Weight back = add_weights(bw.weight[aj], fw.weight[ai]);
      if (back < down) {
        down = back;
        down_mid = x;
      }
      ++p;
      ++q;
    }
  }
}

CustomizationStats CustomizableCH::update(const std::vector<std::uint32_t>& arcs,
                                          const std::vector<Weight>& weights) {
  if (!customized_) throw std::logic_error("customize() before update()");
  if (arcs.size() != weights.size()) throw std::invalid_argument("one weight per arc");
  auto started = std::chrono::steady_clock::now();
  CustomizationStats stats;
  UpwardGraph& fw = ch_.forward;
  UpwardGraph& bw = ch_.backward;
  if (++round_ == 0) {  // stamps wrapped: start over
    std::fill(queued_.begin(), queued_.end(), 0);
    round_ = 1;
  }
  // By lower end: an arc depends only on arcs whose lower end is lower still, so popping in
  // this order sees every dependency final. Arc ids are laid out by lower end, so the
  // smallest id is always a valid next arc.
  std::vector<std::uint32_t> seeds;
  for (std::size_t i = 0; i < arcs.size(); ++i) {
    const std::uint32_t e = arcs[i];
    if (e >= input_weight_.size()) throw std::out_of_range("input arc out of range");
    if (input_weight_[e] == weights[i]) continue;
    input_weight_[e] = weights[i];
    const std::uint32_t a = input_arc_[e];
    if (a != kNone && queued_[a] != round_) {
      queued_[a] = round_;
      seeds.push_back(a);
    }
  }
  // So many arcs changed that the partial pass cannot win (see kWholesaleDivisor). Decided
  // before the heap is built, which for a whole-network change would cost more than the
  // difference it is deciding.
  if (partial_cost_ != 0 && seeds.size() * kWholesaleDivisor >= ch_.forward.head.size()) {
    customize(input_weight_);
    stats.full = true;
    stats.triangles = last_.triangles;
    stats.seconds = since(started);
    last_ = stats;
    return stats;
  }
  std::priority_queue<std::uint32_t, std::vector<std::uint32_t>, std::greater<>> queue(
      std::greater<>(), std::move(seeds));
  auto push = [&](std::uint32_t a) {
    if (queued_[a] == round_) return;
    queued_[a] = round_;
    queue.push(a);
  };
  while (!queue.empty()) {
    if (partial_cost_ != 0 && stats.triangles * partial_cost_ >= triangles_) {
      // input_weight_ already holds every change: the full pass is the same answer.
      const double partial_seconds = since(started);
      customize(input_weight_);
      stats.full = true;
      stats.triangles += last_.triangles;
      stats.seconds = partial_seconds + last_.seconds;
      last_ = stats;
      return stats;
    }
    const std::uint32_t a = queue.top();
    queue.pop();
    ++stats.arcs_reevaluated;
    Weight up, down;
    NodeId up_mid, down_mid;
    reevaluate(a, up, down, up_mid, down_mid, stats.triangles);
    const Weight old_up = fw.weight[a], old_down = bw.weight[a];
    const bool weight_changed = up != old_up || down != old_down;
    if (!weight_changed && up_mid == fw.middle[a] && down_mid == bw.middle[a]) continue;
    ++stats.arcs_changed;
    fw.weight[a] = up;
    bw.weight[a] = down;
    fw.middle[a] = up_mid;
    bw.middle[a] = down_mid;
    if (!weight_changed) continue;  // dependents read weights, never middles
    // Every triangle with a as a lower side: lo is its bottom node, b = (lo, z) its other
    // lower side, and its top arc joins hi and z. The top needs another look only if this
    // triangle could have set its value (the old sum was tight) or could set it now (the
    // new sum is no larger: "no larger", not "smaller", because a tie can move the middle
    // a full customization would have picked). The top has not been looked at yet this
    // round, so its weights are still the old metric's.
    const NodeId lo = arc_tail_[a], hi = fw.head[a];
    auto matters = [](Weight was, Weight now, Weight top) {
      return (was == top && top != kInf) || (now <= top && now != kInf);
    };
    // lo's upper neighbours are sorted and all adjacent to hi: below hi the top arcs are in
    // hi's lower list, above it in hi's upper list, both sorted. Two merges find them all.
    std::uint32_t below = down_first_[hi], above = fw.first_out[hi];
    for (std::uint32_t b = fw.first_out[lo]; b < fw.first_out[lo + 1]; ++b) {
      const NodeId z = fw.head[b];
      if (z == hi) continue;
      std::uint32_t top;
      if (z < hi) {
        while (down_tail_[below] < z) ++below;
        top = down_arc_[below];
      } else {
        while (fw.head[above] < z) ++above;
        top = above;
      }
      Weight up_was, up_now, down_was, down_now;  // the top's two directions, via lo
      if (hi < z) {  // top hi -> z: hi -> lo -> z; and z -> lo -> hi
        up_was = add_weights(old_down, fw.weight[b]);
        up_now = add_weights(down, fw.weight[b]);
        down_was = add_weights(bw.weight[b], old_up);
        down_now = add_weights(bw.weight[b], up);
      } else {  // top z -> hi: z -> lo -> hi; and hi -> lo -> z
        up_was = add_weights(bw.weight[b], old_up);
        up_now = add_weights(bw.weight[b], up);
        down_was = add_weights(old_down, fw.weight[b]);
        down_now = add_weights(down, fw.weight[b]);
      }
      if (matters(up_was, up_now, fw.weight[top]) || matters(down_was, down_now, bw.weight[top])) {
        push(top);
      }
    }
  }
  stats.seconds = since(started);
  last_ = stats;
  return stats;
}

std::size_t CustomizableCH::memory_bytes() const {
  return ch_.memory_bytes() + arc_tail_.capacity() * 4 + down_first_.capacity() * 4 +
         down_tail_.capacity() * 4 + down_arc_.capacity() * 4 + input_arc_.capacity() * 4 +
         input_up_.capacity() + inputs_first_.capacity() * 4 + inputs_.capacity() * 4 +
         input_weight_.capacity() * 4 + queued_.capacity() * 4 + arc_of_head_.capacity() * 4;
}

}  // namespace dispatch
