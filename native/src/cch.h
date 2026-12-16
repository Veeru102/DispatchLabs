// Customizable contraction hierarchies (Dibbelt, Strasser, Wagner 2016).
//
// A CH bakes the weights into its shape: which shortcuts exist depends on which paths are
// shortest, so a changed weight means contracting again (9 s on the metro graph). A CCH
// separates the two. Its shape comes from a metric-independent order alone: contracting
// along it adds every arc that *any* metric could need (the order's chordal completion).
// The weights are filled in afterwards by *customization*: for each node from the bottom
// up, every pair of its upward arcs is a triangle that may improve the arc between their
// heads. That costs tens of milliseconds, and changing a few input arcs only re-evaluates
// the arcs that can depend on them.
//
// The result is held in an ordinary ContractionHierarchy, so every query, distance table,
// PHAST sweep and kNN index works on it unchanged. Forward and backward share the same
// arcs: arc a at x with head y carries w(x -> y) in forward and w(y -> x) in backward;
// a direction no metric path uses keeps kInf, which every query already treats as "no arc".
//
// Customization is exact and deterministic: triangles are applied in ascending order of
// their lowest node with a strict "<", so ties resolve the same way every time, and a
// partial update leaves weights *and* unpacking data bit-identical to a full customization
// with the same metric (checked in tests/check_ch.cpp).
#pragma once

#include <cstdint>
#include <vector>

#include "ch.h"

namespace dispatch {

struct CustomizationStats {
  double seconds = 0;
  std::uint64_t triangles = 0;        // full: triangles relaxed
  std::uint64_t arcs_reevaluated = 0;  // partial: arcs whose lower triangles were rescanned
  std::uint64_t arcs_changed = 0;      // partial: arcs whose weight or middle changed
  bool full = false;                   // partial: gave up and customized from scratch
};

// A partial update rescans each affected arc's lower triangles by merging two sorted lists
// behind a priority queue; the full pass walks every triangle once in memory order. Measured
// on the metro graph (1.13M arcs, 9.2M triangles, full pass 30 ms = 3.2 ns a triangle), a
// rescanned triangle costs 13-15 ns while updates are small and up to 26 ns as they spread.
// An update that has rescanned a fifth of the full pass's triangles has therefore spent
// about what customizing from scratch costs, and switches: no update costs much more than
// twice the cheaper of the two (the rent-or-buy bound again).
inline constexpr std::uint64_t kPartialTriangleCost = 5;

// An update whose changed arcs alone reach this share of all arcs (1/256: about 4,400 on the
// metro graph, where random changes make a partial pass 2x a full one) goes straight to the
// full pass. A traffic epoch changes nearly every arc, and paying the switch above first
// would cost five full passes instead of one.
inline constexpr std::uint64_t kWholesaleDivisor = 256;

class CustomizableCH {
 public:
  // `topology`: the road graph (its weights are ignored). `order[r]`: the node ranked r.
  CustomizableCH(const Graph& topology, const std::vector<NodeId>& order);

  // Full customization. One weight per arc of the topology graph, in its arc order; kInf
  // closes an arc.
  void customize(const std::vector<Weight>& weights);
  // Change some input arcs and re-evaluate only what can depend on them, or customize from
  // scratch once that is cheaper (see kPartialTriangleCost). Requires a prior customize().
  CustomizationStats update(const std::vector<std::uint32_t>& arcs,
                            const std::vector<Weight>& weights);

  const ContractionHierarchy& hierarchy() const { return ch_; }
  const std::vector<Weight>& input_weights() const { return input_weight_; }
  bool customized() const { return customized_; }
  std::uint64_t arc_count() const { return ch_.forward.head.size(); }
  std::uint64_t input_arc_count() const { return input_arc_.size(); }
  // Triangles in a full customization: fixed by the order, whatever the metric.
  std::uint64_t triangle_count() const { return triangles_; }
  double build_seconds() const { return build_seconds_; }
  const CustomizationStats& last() const { return last_; }
  // The triangle cost ratio update() switches at; 0 never switches (tests use it to keep
  // the partial path under test on graphs too small for it to win).
  void set_partial_cost(std::uint64_t ratio) { partial_cost_ = ratio; }
  std::size_t memory_bytes() const;

 private:
  std::uint32_t find_arc(NodeId low, NodeId high) const;  // rank space, low < high
  void reevaluate(std::uint32_t arc, Weight& up, Weight& down, NodeId& up_mid,
                  NodeId& down_mid, std::uint64_t& triangles) const;

  ContractionHierarchy ch_;
  std::vector<NodeId> arc_tail_;            // CCH arc -> its lower end
  std::vector<std::uint32_t> down_first_;   // per node y: arcs x -> y with x < y, by x
  std::vector<NodeId> down_tail_;
  std::vector<std::uint32_t> down_arc_;
  std::vector<std::uint32_t> input_arc_;    // input arc -> CCH arc, or kNone (self-loop)
  std::vector<std::uint8_t> input_up_;      // 1 if the input arc points up in rank
  std::vector<std::uint32_t> inputs_first_;  // CCH arc -> the input arcs it carries
  std::vector<std::uint32_t> inputs_;
  std::vector<Weight> input_weight_;
  std::vector<std::uint32_t> queued_;       // update(): stamp per CCH arc
  std::vector<std::uint32_t> arc_of_head_;  // customize(): x's arc to each upper neighbour
  std::uint32_t round_ = 0;
  std::uint64_t triangles_ = 0;
  std::uint64_t partial_cost_ = kPartialTriangleCost;
  bool customized_ = false;
  double build_seconds_ = 0;
  CustomizationStats last_;
};

}  // namespace dispatch
