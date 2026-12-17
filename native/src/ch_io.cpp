// Saving and loading a hierarchy. The file holds everything a query needs plus the
// fingerprint of the graph it was built from; loading checks both the fingerprint and the
// structure (ranks form a permutation, every arc goes upward, every middle node is below
// both ends), so a stale or corrupt file fails loudly instead of answering wrongly.
//
// Build time is deliberately not stored: the file is a pure function of the graph and the
// options, so two builds produce byte-identical files.
#include <cstring>
#include <fstream>
#include <stdexcept>

#include "ch.h"

namespace dispatch {
namespace {

constexpr char kMagic[8] = {'D', 'S', 'P', 'C', 'H', 0, 0, 1};
constexpr std::uint32_t kFormatVersion = 1;

template <typename T>
void write_value(std::ofstream& out, const T& value) {
  out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

template <typename T>
void write_vector(std::ofstream& out, const std::vector<T>& values) {
  write_value<std::uint64_t>(out, values.size());
  out.write(reinterpret_cast<const char*>(values.data()),
            static_cast<std::streamsize>(values.size() * sizeof(T)));
}

template <typename T>
T read_value(std::ifstream& in) {
  T value{};
  in.read(reinterpret_cast<char*>(&value), sizeof(T));
  if (!in) throw std::runtime_error("contraction hierarchy file is truncated");
  return value;
}

template <typename T>
std::vector<T> read_vector(std::ifstream& in, std::uint64_t limit) {
  auto size = read_value<std::uint64_t>(in);
  if (size > limit) throw std::runtime_error("contraction hierarchy file is corrupt");
  std::vector<T> values(size);
  in.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(size * sizeof(T)));
  if (!in) throw std::runtime_error("contraction hierarchy file is truncated");
  return values;
}

void write_upward(std::ofstream& out, const UpwardGraph& g) {
  write_vector(out, g.first_out);
  write_vector(out, g.head);
  write_vector(out, g.weight);
  write_vector(out, g.middle);
}

UpwardGraph read_upward(std::ifstream& in, std::uint64_t limit) {
  UpwardGraph g;
  g.first_out = read_vector<std::uint32_t>(in, limit);
  g.head = read_vector<NodeId>(in, limit);
  g.weight = read_vector<Weight>(in, limit);
  g.middle = read_vector<NodeId>(in, limit);
  return g;
}

void check_upward(const UpwardGraph& g, NodeId n) {
  if (g.first_out.size() != std::size_t{n} + 1 || g.first_out.front() != 0 ||
      g.first_out.back() != g.head.size() || g.head.size() != g.weight.size() ||
      g.head.size() != g.middle.size()) {
    throw std::runtime_error("contraction hierarchy has malformed arrays");
  }
  for (NodeId x = 0; x < n; ++x) {
    if (g.first_out[x] > g.first_out[x + 1]) {
      throw std::runtime_error("contraction hierarchy offsets decrease");
    }
    for (std::uint32_t a = g.first_out[x]; a < g.first_out[x + 1]; ++a) {
      if (g.head[a] <= x || g.head[a] >= n) {
        throw std::runtime_error("contraction hierarchy has a non-upward arc");
      }
      if (g.middle[a] != kInvalidNode && g.middle[a] >= x) {
        throw std::runtime_error("contraction hierarchy has a misplaced middle node");
      }
      if (g.weight[a] >= kInf) throw std::runtime_error("contraction hierarchy weight overflow");
    }
  }
}

}  // namespace

void ContractionHierarchy::save(const std::string& path) const {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) throw std::runtime_error("cannot write " + path);
  out.write(kMagic, sizeof(kMagic));
  write_value(out, kFormatVersion);
  write_value(out, graph_fingerprint);
  write_value(out, options.witness_settle_limit);
  write_value(out, stats.input_arcs);
  write_value(out, stats.shortcuts);
  write_value(out, stats.witness_searches);
  write_value(out, stats.witness_settled);
  write_value(out, stats.max_level);
  write_vector(out, rank);
  write_vector(out, order);
  write_upward(out, forward);
  write_upward(out, backward);
  if (!out) throw std::runtime_error("failed writing " + path);
}

ContractionHierarchy ContractionHierarchy::load(const std::string& path, const Graph& graph) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read " + path);
  char magic[sizeof(kMagic)];
  in.read(magic, sizeof(magic));
  if (!in || std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) {
    throw std::runtime_error(path + " is not a contraction hierarchy file");
  }
  if (read_value<std::uint32_t>(in) != kFormatVersion) {
    throw std::runtime_error(path + " has an unsupported format version");
  }
  ContractionHierarchy ch;
  ch.graph_fingerprint = read_value<std::uint64_t>(in);
  if (ch.graph_fingerprint != graph.fingerprint()) {
    throw std::runtime_error(path + " was built from a different graph");
  }
  ch.options.witness_settle_limit = read_value<std::uint32_t>(in);
  ch.stats.input_arcs = read_value<std::uint64_t>(in);
  ch.stats.shortcuts = read_value<std::uint64_t>(in);
  ch.stats.witness_searches = read_value<std::uint64_t>(in);
  ch.stats.witness_settled = read_value<std::uint64_t>(in);
  ch.stats.max_level = read_value<std::uint32_t>(in);

  const NodeId n = graph.node_count();
  // Generous: a hierarchy rarely has more than a few times the input's arcs.
  const std::uint64_t limit = 64ULL * (std::uint64_t{graph.arc_count()} + n + 1);
  ch.rank = read_vector<NodeId>(in, limit);
  ch.order = read_vector<NodeId>(in, limit);
  ch.forward = read_upward(in, limit);
  ch.backward = read_upward(in, limit);

  if (ch.rank.size() != n || ch.order.size() != n) {
    throw std::runtime_error("contraction hierarchy has the wrong node count");
  }
  for (NodeId r = 0; r < n; ++r) {
    if (ch.order[r] >= n || ch.rank[ch.order[r]] != r) {
      throw std::runtime_error("contraction hierarchy ranks are not a permutation");
    }
  }
  check_upward(ch.forward, n);
  check_upward(ch.backward, n);
  return ch;
}

}  // namespace dispatch
