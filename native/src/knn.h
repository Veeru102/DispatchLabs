// Exact k-nearest-neighbour queries on a road network over a changing set of objects.
//
// The objects are idle dashers, held as a multiset of graph nodes (several can stand at one
// junction). A query asks for the objects nearest a node q by network distance *from* the
// object *to* q: deadhead is driven from the dasher to the pickup, and one-way streets make
// the two directions differ.
//
// Both indexes return every object node whose distance is at most the k-th smallest object
// distance, counting multiplicity, in order of (distance, node). That includes every tie at
// the k-th distance, so the caller can break ties by its own rule (the simulation's is the
// dasher id) and get exactly the answer a brute-force scan would.
//
// - NetworkExpansionKNN: incremental network expansion (Papadias et al., VLDB 2003). A
//   Dijkstra search from q over reversed arcs, collecting objects as it settles their nodes.
//   No preprocessing and O(1) updates; a query costs the ball around q that holds k objects,
//   so it grows as objects thin out.
// - BucketKNN: bucket-based search on a contraction hierarchy, the many-to-many idea
//   (Knopp et al. 2007) turned into a kNN index (as in Geisberger's and Delling's POI
//   queries). Each object's upward search space is stored in buckets at the nodes it settles,
//   sorted by distance. A query is one upward search from q that scans the buckets it meets
//   and stops once nothing left can beat the k-th best. Its cost barely depends on how many
//   objects there are or where; an update costs one upward search and a sorted insert per
//   node in it.
#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>

#include "ch.h"
#include "graph.h"
#include "heap.h"

namespace dispatch {

struct Neighbour {
  NodeId node;
  Weight dist;
};

class NetworkExpansionKNN {
 public:
  // Builds the reversed graph once; `graph` is not referenced afterwards.
  explicit NetworkExpansionKNN(const Graph& graph);

  void add(NodeId v);
  void remove(NodeId v);  // throws if v holds no object
  std::uint32_t count(NodeId v) const { return static_cast<std::uint32_t>(count_[v]); }
  std::uint64_t size() const { return size_; }

  // See the file comment. `excluded` lists object nodes to ignore for this query, one entry
  // per excluded object.
  void nearest(NodeId q, std::uint32_t k, const NodeId* excluded, std::size_t excluded_count,
               std::vector<Neighbour>& out);

  // Replace every arc's weight, given in the original graph's arc order; kInf closes an
  // arc. The objects stay where they are: the index is exact for the new metric at once.
  void set_weights(const Weight* weights, std::size_t count);

  std::uint64_t settled() const { return settled_; }
  NodeId node_count() const { return static_cast<NodeId>(count_.size()); }
  std::size_t memory_bytes() const;

 private:
  Graph reverse_;
  std::vector<std::uint32_t> slot_of_;  // original arc -> its slot in reverse_
  std::vector<std::int32_t> count_;
  std::uint64_t size_ = 0;
  std::vector<Weight> dist_;
  std::vector<NodeId> touched_;
  // Keyed on (distance, node), so which of several equally distant nodes settles first, and
  // the count of nodes a query settles, depends on nothing but the inputs.
  IndexedHeap<std::uint64_t> heap_;
  std::uint64_t settled_ = 0;
};

class BucketKNN {
 public:
  explicit BucketKNN(const ContractionHierarchy& ch);

  void add(NodeId v);
  void remove(NodeId v);  // throws if v holds no object
  std::uint32_t count(NodeId v) const { return static_cast<std::uint32_t>(count_[v]); }
  std::uint64_t size() const { return size_; }

  void nearest(NodeId q, std::uint32_t k, const NodeId* excluded, std::size_t excluded_count,
               std::vector<Neighbour>& out);

  // Nodes settled by the last operation: a query's search, an insertion's upward search, or
  // for a removal the entries it erased. The adaptive index prices its choices in these.
  std::uint64_t settled() const { return settled_; }
  std::uint64_t scanned() const { return scanned_; }   // bucket entries read by the last query
  std::uint64_t entries() const { return entries_; }   // bucket entries held
  NodeId node_count() const { return ch_.node_count(); }
  std::size_t memory_bytes() const;

 private:
  struct Entry {
    Weight dist;
    NodeId node;  // the object's node, in caller ids
    bool operator<(const Entry& o) const { return dist != o.dist ? dist < o.dist : node < o.node; }
  };

  // The nodes (rank ids) a forward upward search from rank `r` settles without stalling,
  // with their distances: where an object at r leaves bucket entries.
  void upward_space(NodeId r);
  void recompute_bound(std::uint32_t k);

  const ContractionHierarchy& ch_;
  std::vector<std::vector<Entry>> buckets_;  // by rank
  // Each occupied node's upward search space, kept from insertion so removal is a few
  // binary searches instead of a second search: about 1 KB per occupied node.
  std::unordered_map<NodeId, std::vector<std::pair<NodeId, Weight>>> spaces_;
  std::vector<std::int32_t> count_;          // by caller id
  std::uint64_t size_ = 0;
  std::uint64_t entries_ = 0;

  // One search's working memory, used both for upward_space and for queries.
  std::vector<Weight> dist_;
  std::vector<NodeId> touched_;
  IndexedHeap<Weight> heap_;
  std::vector<std::pair<NodeId, Weight>> space_;

  std::vector<Weight> best_;  // by caller id; kInf when untouched
  std::vector<NodeId> candidates_;
  std::vector<std::pair<Weight, std::int32_t>> scratch_;
  Weight bound_ = kInf;
  std::uint64_t settled_ = 0;
  std::uint64_t scanned_ = 0;
};

}  // namespace dispatch
