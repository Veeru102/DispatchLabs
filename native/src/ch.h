// Contraction hierarchies (Geisberger, Sanders, Schultes, Delling 2008).
//
// Nodes are removed ("contracted") one at a time, least important first. Removing v would
// break shortest paths u -> v -> w, so for each such pair a *shortcut* u -> w of the same
// length is added unless a witness path that avoids v is at least as short. The contraction
// order becomes each node's rank, and every shortest path in the original graph then has
// an equally long counterpart that only goes up in rank and then only down. A query searches
// upward from both ends and meets at the top, settling a few hundred nodes instead of the
// whole graph.
//
// The structure is stored in rank space: node r below is the r-th contracted node, and
// `order` / `rank` translate to and from the caller's ids. Renumbering this way puts the
// nodes a query touches near each other in memory, which is most of the speed of a query.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "graph.h"

namespace dispatch {

struct BuildOptions {
  // Each witness search settles at most this many nodes before giving up and keeping the
  // shortcut. Giving up early is always safe (an unneeded shortcut is still a real path);
  // it trades extra shortcuts, and so slower queries, for faster preprocessing.
  std::uint32_t witness_settle_limit = 500;
};

struct BuildStats {
  double seconds = 0;
  std::uint64_t input_arcs = 0;      // after dropping self-loops and parallel arcs
  std::uint64_t shortcuts = 0;       // shortcut arcs in the final hierarchy
  std::uint64_t witness_searches = 0;
  std::uint64_t witness_settled = 0;
  std::uint32_t max_level = 0;
};

// An upward graph in rank space: for each node, arcs to higher-ranked nodes.
struct UpwardGraph {
  std::vector<std::uint32_t> first_out;
  std::vector<NodeId> head;
  std::vector<Weight> weight;
  // The node a shortcut bypasses, or kInvalidNode for an arc of the original graph.
  std::vector<NodeId> middle;

  std::size_t memory_bytes() const {
    return first_out.capacity() * 4 + head.capacity() * 4 + weight.capacity() * 4 +
           middle.capacity() * 4;
  }
};

class ContractionHierarchy {
 public:
  static ContractionHierarchy build(const Graph& graph, const BuildOptions& options,
                                    BuildStats* stats = nullptr);

  void save(const std::string& path) const;
  // Throws if the file is not a hierarchy or was built from a different graph.
  static ContractionHierarchy load(const std::string& path, const Graph& graph);

  NodeId node_count() const { return static_cast<NodeId>(rank.size()); }
  std::size_t memory_bytes() const;

  std::vector<NodeId> rank;   // caller id -> rank
  std::vector<NodeId> order;  // rank -> caller id
  // forward: arcs x -> y with rank y > rank x, stored at x.
  UpwardGraph forward;
  // backward: arcs y -> x with rank y > rank x, stored at x with head y. A backward search
  // walks them from x up to y; a forward search uses them to stall x.
  UpwardGraph backward;
  // Set only for a customizable hierarchy (cch.h), whose upward graph is chordal: the
  // nodes reachable upward from x are exactly x's ancestors in this tree (parent = lowest
  // upper neighbour). Queries then walk the tree instead of running Dijkstra. Empty for a
  // hierarchy built by contraction, which has no such guarantee.
  std::vector<NodeId> elimination_parent;
  std::uint64_t graph_fingerprint = 0;
  BuildOptions options;
  BuildStats stats;
};

}  // namespace dispatch
