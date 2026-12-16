// Python bindings. Node ids are the graph's own junction indices; distances are integer
// centimetres, with -1 for "no path" in scalar and int64 results. The one-to-all fields are
// returned as raw uint32 (unreachable = 2**32 - 1) because they are large and are cached.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "ch.h"
#include "ch_query.h"
#include "dijkstra.h"

namespace nb = nanobind;
using namespace nb::literals;
using namespace dispatch;

namespace {

template <typename T>
using Array1 = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
template <typename T>
using NumpyOut = nb::ndarray<nb::numpy, T>;

template <typename T>
NumpyOut<T> to_numpy(std::vector<T>&& values, std::initializer_list<std::size_t> shape) {
  auto* owned = new std::vector<T>(std::move(values));
  nb::capsule owner(owned, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
  return NumpyOut<T>(owned->data(), shape.size(), shape.begin(), owner);
}

std::int64_t as_signed(Weight w) { return w == kInf ? -1 : static_cast<std::int64_t>(w); }

void check_node(NodeId v, NodeId n) {
  if (v >= n) throw nb::index_error("node id out of range");
}

std::vector<NodeId> checked_ids(const Array1<std::uint32_t>& ids, NodeId n) {
  std::vector<NodeId> out(ids.data(), ids.data() + ids.shape(0));
  for (NodeId v : out) check_node(v, n);
  return out;
}

Graph make_graph(Array1<std::int64_t> indptr, Array1<std::int32_t> indices,
                 Array1<std::uint32_t> weights) {
  if (indptr.shape(0) < 1) throw std::invalid_argument("indptr is empty");
  if (indices.shape(0) != weights.shape(0)) {
    throw std::invalid_argument("indices and weights differ in length");
  }
  if (indices.shape(0) >= 0xFFFFFFFFull) throw std::invalid_argument("too many arcs");
  Graph g;
  g.first_out.resize(indptr.shape(0));
  for (std::size_t i = 0; i < indptr.shape(0); ++i) {
    std::int64_t v = indptr.data()[i];
    if (v < 0 || v > static_cast<std::int64_t>(indices.shape(0))) {
      throw std::invalid_argument("indptr out of range");
    }
    g.first_out[i] = static_cast<std::uint32_t>(v);
  }
  g.head.resize(indices.shape(0));
  for (std::size_t i = 0; i < indices.shape(0); ++i) {
    if (indices.data()[i] < 0) throw std::invalid_argument("negative node id");
    g.head[i] = static_cast<NodeId>(indices.data()[i]);
  }
  g.weight.assign(weights.data(), weights.data() + weights.shape(0));
  g.validate();
  return g;
}

// Times each query on its own, in C++, so the latency excludes Python call overhead.
template <typename Query>
nb::tuple timed(Query&& query, const Array1<std::uint32_t>& sources,
                const Array1<std::uint32_t>& targets, NodeId n) {
  if (sources.shape(0) != targets.shape(0)) {
    throw std::invalid_argument("sources and targets differ in length");
  }
  std::vector<NodeId> s = checked_ids(sources, n), t = checked_ids(targets, n);
  std::vector<std::int64_t> dist(s.size());
  std::vector<std::uint64_t> ns(s.size());
  {
    nb::gil_scoped_release release;
    for (std::size_t i = 0; i < s.size(); ++i) {
      auto started = std::chrono::steady_clock::now();
      Weight d = query(s[i], t[i]);
      auto finished = std::chrono::steady_clock::now();
      dist[i] = as_signed(d);
      ns[i] = static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(finished - started).count());
    }
  }
  return nb::make_tuple(to_numpy(std::move(dist), {s.size()}), to_numpy(std::move(ns), {s.size()}));
}

nb::dict stats_dict(const ContractionHierarchy& ch) {
  nb::dict d;
  d["seconds"] = ch.stats.seconds;
  d["input_arcs"] = ch.stats.input_arcs;
  d["shortcuts"] = ch.stats.shortcuts;
  d["upward_arcs"] = ch.forward.head.size() + ch.backward.head.size();
  d["witness_searches"] = ch.stats.witness_searches;
  d["witness_settled"] = ch.stats.witness_settled;
  d["max_level"] = ch.stats.max_level;
  d["witness_settle_limit"] = ch.options.witness_settle_limit;
  return d;
}

}  // namespace

NB_MODULE(_core, m) {
  m.doc() = "Native routing core: contraction hierarchies and a Dijkstra baseline.";
  m.attr("UNREACHABLE") = -1;
  m.attr("UNREACHABLE_U32") = static_cast<std::uint64_t>(kInf);

  nb::class_<Graph>(m, "Graph")
      .def(nb::new_(&make_graph), "indptr"_a, "indices"_a, "weights"_a,
           "A directed graph in CSR form: int64 offsets, int32 heads, uint32 weights.")
      .def_prop_ro("node_count", &Graph::node_count)
      .def_prop_ro("arc_count", &Graph::arc_count)
      .def_prop_ro("fingerprint", &Graph::fingerprint)
      .def_prop_ro("memory_bytes", &Graph::memory_bytes);

  nb::class_<ContractionHierarchy>(m, "ContractionHierarchy")
      .def_static(
          "build",
          [](const Graph& g, std::uint32_t witness_settle_limit) {
            BuildOptions options;
            options.witness_settle_limit = witness_settle_limit;
            nb::gil_scoped_release release;
            return ContractionHierarchy::build(g, options);
          },
          "graph"_a, "witness_settle_limit"_a = BuildOptions{}.witness_settle_limit)
      .def_static(
          "load",
          [](const std::string& path, const Graph& g) {
            nb::gil_scoped_release release;
            return ContractionHierarchy::load(path, g);
          },
          "path"_a, "graph"_a)
      .def("save", &ContractionHierarchy::save, "path"_a)
      .def_prop_ro("node_count", &ContractionHierarchy::node_count)
      .def_prop_ro("memory_bytes", &ContractionHierarchy::memory_bytes)
      .def_prop_ro("stats", &stats_dict)
      // A fresh copy each time, owned by the array: not a view into the hierarchy.
      .def_prop_ro(
          "rank",
          [](const ContractionHierarchy& ch) {
            std::vector<NodeId> copy = ch.rank;
            return to_numpy(std::move(copy), {ch.rank.size()});
          },
          nb::rv_policy::take_ownership);

  nb::class_<CHQuery>(m, "CHQuery")
      .def(nb::init<const ContractionHierarchy&>(), "hierarchy"_a, nb::keep_alive<1, 2>())
      .def(
          "distance",
          [](CHQuery& q, NodeId s, NodeId t) {
            check_node(s, q.node_count());
            check_node(t, q.node_count());
            return as_signed(q.distance(s, t));
          },
          "source"_a, "target"_a)
      .def(
          "path",
          [](CHQuery& q, NodeId s, NodeId t) {
            check_node(s, q.node_count());
            check_node(t, q.node_count());
            Weight d;
            std::vector<NodeId> nodes = q.path(s, t, &d);
            std::size_t size = nodes.size();
            return nb::make_tuple(as_signed(d), to_numpy(std::move(nodes), {size}));
          },
          "source"_a, "target"_a)
      .def(
          "distance_table",
          [](CHQuery& q, Array1<std::uint32_t> sources, Array1<std::uint32_t> targets) {
            const NodeId n = q.node_count();
            std::vector<NodeId> s = checked_ids(sources, n), t = checked_ids(targets, n);
            std::vector<Weight> raw(s.size() * t.size());
            {
              nb::gil_scoped_release release;
              q.distance_table(s.data(), s.size(), t.data(), t.size(), raw.data());
            }
            std::vector<std::int64_t> out(raw.size());
            for (std::size_t i = 0; i < raw.size(); ++i) out[i] = as_signed(raw[i]);
            return to_numpy(std::move(out), {s.size(), t.size()});
          },
          "sources"_a, "targets"_a)
      .def(
          "distances_to_all",
          [](CHQuery& q, NodeId t) {
            const NodeId n = q.node_count();
            check_node(t, n);
            std::vector<Weight> out(n);
            {
              nb::gil_scoped_release release;
              q.distances_to_all(t, out.data());
            }
            return to_numpy(std::move(out), {n});
          },
          "target"_a)
      .def(
          "distances_from_all",
          [](CHQuery& q, NodeId s) {
            const NodeId n = q.node_count();
            check_node(s, n);
            std::vector<Weight> out(n);
            {
              nb::gil_scoped_release release;
              q.distances_from_all(s, out.data());
            }
            return to_numpy(std::move(out), {n});
          },
          "source"_a)
      .def(
          "time_distances",
          [](CHQuery& q, Array1<std::uint32_t> sources, Array1<std::uint32_t> targets) {
            return timed([&q](NodeId s, NodeId t) { return q.distance(s, t); }, sources,
                         targets, q.node_count());
          },
          "sources"_a, "targets"_a)
      .def_prop_ro("settled", &CHQuery::settled)
      .def_prop_ro("memory_bytes", &CHQuery::memory_bytes);

  nb::class_<Dijkstra>(m, "Dijkstra")
      .def(nb::init<const Graph&>(), "graph"_a, nb::keep_alive<1, 2>())
      .def(
          "distance",
          [](Dijkstra& d, NodeId s, NodeId t) {
            check_node(s, d.node_count());
            check_node(t, d.node_count());
            return as_signed(d.distance(s, t));
          },
          "source"_a, "target"_a)
      .def(
          "distances_from_all",
          [](Dijkstra& d, NodeId s) {
            const NodeId n = d.node_count();
            check_node(s, n);
            std::vector<Weight> out(n);
            {
              nb::gil_scoped_release release;
              d.distances_from_all(s, out.data());
            }
            return to_numpy(std::move(out), {n});
          },
          "source"_a)
      .def(
          "time_distances",
          [](Dijkstra& d, Array1<std::uint32_t> sources, Array1<std::uint32_t> targets) {
            return timed([&d](NodeId s, NodeId t) { return d.distance(s, t); }, sources,
                         targets, d.node_count());
          },
          "sources"_a, "targets"_a)
      .def_prop_ro("settled", &Dijkstra::settled)
      .def_prop_ro("memory_bytes", &Dijkstra::memory_bytes);
}
