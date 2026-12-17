// A metric-independent node order for a customizable contraction hierarchy: nested
// dissection with separators found by inertial flow (Schild and Sommer 2015).
//
// A CCH's size and speed depend only on the order, never on the weights, and the order that
// makes it small is one that contracts small separators last: cut the network into two
// halves along few junctions, order each half recursively, and put the cut on top. Road
// networks have small separators (rivers, rail lines, expressways), which is why this works.
//
// Inertial flow finds a cut by projecting the junctions onto a line (four directions are
// tried), taking the first and last quarter as source and sink, and computing a minimum
// vertex cut between them with unit-capacity max flow. The best of the four directions is
// kept. The directions are independent, so they run on separate threads; which one wins is
// decided afterwards by a fixed rule, so the order is the same on every run.
#pragma once

#include <cstdint>
#include <vector>

#include "graph.h"

namespace dispatch {

struct DissectionOptions {
  // Share of a cell taken as source and as sink along the projection line.
  double balance = 0.25;
  // Cells this small are ordered directly (by degree) instead of being cut further.
  std::uint32_t leaf_size = 24;
  // Run the four projection directions in parallel.
  bool threads = true;
};

struct DissectionStats {
  double seconds = 0;
  std::uint64_t cuts = 0;
  std::uint64_t separator_nodes = 0;
  std::uint64_t augmenting_paths = 0;
  std::uint32_t top_separator = 0;
};

// Rank order (order[r] = node contracted r-th, so the top separator comes last). The graph
// is taken as undirected; arc weights are ignored. `x` and `y` are planar coordinates of
// each node (any isotropic projection; longitude scaled by cos(latitude) is enough).
std::vector<NodeId> nested_dissection_order(const Graph& graph, const std::vector<double>& x,
                                            const std::vector<double>& y,
                                            const DissectionOptions& options = {},
                                            DissectionStats* stats = nullptr);

}  // namespace dispatch
