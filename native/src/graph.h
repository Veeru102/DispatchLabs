// The directed road graph as the native code sees it: a compressed sparse row adjacency
// with integer weights, exactly as the Python side stores it (centimetres, rounded up).
#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace dispatch {

using NodeId = std::uint32_t;
using Weight = std::uint32_t;

inline constexpr NodeId kInvalidNode = std::numeric_limits<NodeId>::max();

// "No path". Path lengths are summed in 64 bits and anything that reaches this value is
// treated as unreachable; at one unit per centimetre that is 42,949 km, longer than any
// shortest path on Earth's road network.
inline constexpr Weight kInf = std::numeric_limits<Weight>::max();

inline Weight add_weights(Weight a, Weight b) {
  std::uint64_t sum = std::uint64_t{a} + b;
  return sum >= kInf ? kInf : static_cast<Weight>(sum);
}

struct Graph {
  std::vector<std::uint32_t> first_out;  // size node_count + 1
  std::vector<NodeId> head;
  std::vector<Weight> weight;

  NodeId node_count() const { return static_cast<NodeId>(first_out.size() - 1); }
  std::uint32_t arc_count() const { return static_cast<std::uint32_t>(head.size()); }

  void validate() const {
    if (first_out.empty() || first_out.front() != 0 || first_out.back() != head.size() ||
        head.size() != weight.size()) {
      throw std::invalid_argument("malformed CSR graph");
    }
    for (std::size_t i = 0; i + 1 < first_out.size(); ++i) {
      if (first_out[i] > first_out[i + 1]) throw std::invalid_argument("CSR offsets decrease");
    }
    const NodeId n = node_count();
    for (std::size_t a = 0; a < head.size(); ++a) {
      if (head[a] >= n) throw std::invalid_argument("arc head out of range");
      if (weight[a] >= kInf) throw std::invalid_argument("arc weight out of range");
    }
  }

  // A content hash, stored with a contraction hierarchy so it is never loaded against a
  // graph it was not built from. FNV-1a over the three arrays; not cryptographic.
  std::uint64_t fingerprint() const {
    std::uint64_t h = 1469598103934665603ULL;
    auto mix = [&h](const auto& values) {
      for (auto v : values) {
        for (std::size_t byte = 0; byte < sizeof(v); ++byte) {
          h ^= (static_cast<std::uint64_t>(v) >> (8 * byte)) & 0xFF;
          h *= 1099511628211ULL;
        }
      }
    };
    mix(first_out);
    mix(head);
    mix(weight);
    return h;
  }

  std::size_t memory_bytes() const {
    return first_out.capacity() * sizeof(std::uint32_t) + head.capacity() * sizeof(NodeId) +
           weight.capacity() * sizeof(Weight);
  }
};

}  // namespace dispatch
