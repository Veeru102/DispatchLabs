// Plain Dijkstra, as a baseline with no preprocessing.
//
// Point-to-point queries stop as soon as the target is settled, which scipy cannot do; this
// is what "just run Dijkstra" costs when it is done well, and the bar a hierarchy's
// preprocessing has to be worth paying for. Same heap, same integer weights as the CH code.
#pragma once

#include <vector>

#include "graph.h"
#include "heap.h"

namespace dispatch {

class Dijkstra {
 public:
  explicit Dijkstra(const Graph& graph)
      : graph_(graph), dist_(graph.node_count(), kInf), heap_(graph.node_count()) {}

  Weight distance(NodeId source, NodeId target) {
    run(source, target);
    return dist_[target];
  }

  void distances_from_all(NodeId source, Weight* out) {
    run(source, kInvalidNode);
    for (NodeId v = 0; v < graph_.node_count(); ++v) out[v] = dist_[v];
  }

  std::uint64_t settled() const { return settled_; }
  NodeId node_count() const { return graph_.node_count(); }
  std::size_t memory_bytes() const {
    return dist_.capacity() * 4 + touched_.capacity() * 4 + heap_.memory_bytes();
  }

 private:
  void run(NodeId source, NodeId target) {
    for (NodeId x : touched_) dist_[x] = kInf;
    touched_.clear();
    heap_.clear();
    settled_ = 0;
    dist_[source] = 0;
    touched_.push_back(source);
    heap_.push(source, 0);
    while (!heap_.empty()) {
      auto [x, d] = heap_.pop();
      ++settled_;
      if (x == target) break;
      for (std::uint32_t a = graph_.first_out[x]; a < graph_.first_out[x + 1]; ++a) {
        NodeId y = graph_.head[a];
        Weight nd = add_weights(d, graph_.weight[a]);
        if (nd >= dist_[y]) continue;
        if (dist_[y] == kInf) touched_.push_back(y);
        dist_[y] = nd;
        heap_.push_or_decrease(y, nd);
      }
    }
  }

  const Graph& graph_;
  std::vector<Weight> dist_;
  std::vector<NodeId> touched_;
  IndexedHeap<Weight> heap_;
  std::uint64_t settled_ = 0;
};

}  // namespace dispatch
