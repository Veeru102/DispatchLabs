// Queries on a contraction hierarchy.
//
// - distance / path: bidirectional upward search with stall-on-demand. A node is stalled
//   (settled but not expanded) when a higher neighbour proves its label is not a shortest
//   distance; on road networks this roughly halves the search space.
// - distance_table: the bucket algorithm for many-to-many (Knopp et al. 2007). One backward
//   search per target leaves (target, distance) entries in buckets at the nodes it settles;
//   one forward search per source scans the buckets it meets. |S| + |T| searches instead of
//   |S| * |T| point-to-point queries.
// - distances_to_all / distances_from_all: PHAST (Delling et al. 2011). One upward search,
//   then a single sweep over all nodes in descending rank. This is the exact one-to-all
//   answer the Python field cache wants, at a fraction of a Dijkstra's cost.
//
// A query object owns its working memory (two distance arrays the size of the graph) and is
// not thread-safe; use one per thread. It only reads the hierarchy, which may therefore be
// shared, but only while nothing changes it: a CustomizableCH rewrites its hierarchy in
// place, so queries concurrent with customization need service.h.
#pragma once

#include <cstdint>
#include <vector>

#include "ch.h"
#include "heap.h"

namespace dispatch {

class CHQuery {
 public:
  explicit CHQuery(const ContractionHierarchy& ch);

  // Shortest-path distance, or kInf if there is none. Ids are the caller's.
  Weight distance(NodeId source, NodeId target);

  // The shortest path as original-graph nodes from source to target inclusive, with every
  // shortcut unpacked. Empty if there is no path.
  std::vector<NodeId> path(NodeId source, NodeId target, Weight* distance = nullptr);

  // out[i * targets + j] = distance(sources[i], targets[j]).
  void distance_table(const NodeId* sources, std::size_t source_count, const NodeId* targets,
                      std::size_t target_count, Weight* out);

  // out[v] = distance(v, target) for every node v.
  void distances_to_all(NodeId target, Weight* out);
  // out[v] = distance(source, v) for every node v.
  void distances_from_all(NodeId source, Weight* out);

  // Answer from now on against `ch`, another hierarchy (or another version of one) over a
  // graph with as many nodes. The working memory is kept: it is sized by node count.
  void rebind(const ContractionHierarchy& ch);

  // Nodes popped from a queue by the last call: the search-space size.
  std::uint64_t settled() const { return settled_; }
  NodeId node_count() const { return node_count_; }
  std::size_t memory_bytes() const;

 private:
  struct Search {
    std::vector<Weight> dist;
    std::vector<NodeId> parent;
    std::vector<NodeId> touched;
    IndexedHeap<Weight> heap;

    explicit Search(NodeId n) : dist(n, kInf), parent(n, kInvalidNode), heap(n) {}
    void reset() {
      for (NodeId x : touched) dist[x] = kInf;
      touched.clear();
      heap.clear();
    }
    void reach(NodeId x, Weight d, NodeId from) {
      if (dist[x] == kInf) touched.push_back(x);
      dist[x] = d;
      parent[x] = from;
      heap.push_or_decrease(x, d);
    }
  };

  struct BucketEntry {
    NodeId node;
    std::uint32_t target;
    Weight dist;
  };

  // Pops and settles the next node of s: relaxes `up` arcs unless `stall` arcs prove the
  // label is not a shortest distance. Returns the node, or kInvalidNode if it was stalled.
  NodeId settle(Search& s, const UpwardGraph& up, const UpwardGraph& stall);
  Weight bidirectional(NodeId source, NodeId target, NodeId* meet);
  // Customizable hierarchies: the same searches as walks up the elimination tree. Every
  // node a walk visits is final when it is reached, so no queue is needed.
  bool tree() const { return !ch_->elimination_parent.empty(); }
  Weight tree_bidirectional(NodeId s, NodeId t, NodeId* meet);
  void tree_walk(Search& s, NodeId from, const UpwardGraph& up);
  static void label(Search& s, NodeId x, Weight d, NodeId from) {
    if (s.dist[x] == kInf) s.touched.push_back(x);
    s.dist[x] = d;
    s.parent[x] = from;
  }
  NodeId middle_of(NodeId from, NodeId to) const;
  void unpack(NodeId from, NodeId to, std::vector<NodeId>& out);

  // Never dereferenced except during a call: after rebind() the previous hierarchy may be
  // gone (a service frees superseded versions), so nothing here may read it.
  const ContractionHierarchy* ch_;
  NodeId node_count_;
  Search fwd_, bwd_;
  std::vector<Weight> field_;
  std::vector<BucketEntry> buckets_;
  std::vector<std::uint32_t> bucket_begin_;
  std::vector<std::pair<NodeId, NodeId>> stack_;
  std::uint64_t settled_ = 0;
};

}  // namespace dispatch
