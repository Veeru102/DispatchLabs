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

#include "cch.h"
#include "ch.h"
#include "ch_query.h"
#include "dijkstra.h"
#include "knn.h"
#include "nested_dissection.h"
#include "service.h"
#include "td.h"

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

// The two kNN indexes share one Python interface.
template <typename Index>
void bind_knn(nb::class_<Index>& cls) {
  cls.def(
         "add",
         [](Index& x, NodeId v) {
           check_node(v, x.node_count());
           x.add(v);
         },
         "node"_a)
      .def(
          "add_many",
          [](Index& x, Array1<std::uint32_t> nodes) {
            for (std::size_t i = 0; i < nodes.shape(0); ++i) check_node(nodes(i), x.node_count());
            nb::gil_scoped_release release;
            for (std::size_t i = 0; i < nodes.shape(0); ++i) x.add(nodes(i));
          },
          "nodes"_a)
      .def(
          "remove",
          [](Index& x, NodeId v) {
            check_node(v, x.node_count());
            x.remove(v);
          },
          "node"_a)
      .def("count", [](const Index& x, NodeId v) {
        check_node(v, x.node_count());
        return x.count(v);
      })
      .def("__len__", [](const Index& x) { return x.size(); })
      .def(
          "nearest",
          [](Index& x, NodeId q, std::uint32_t k, Array1<std::uint32_t> excluded) {
            check_node(q, x.node_count());
            for (std::size_t i = 0; i < excluded.shape(0); ++i) {
              check_node(excluded(i), x.node_count());
            }
            std::vector<Neighbour> found;
            x.nearest(q, k, excluded.data(), excluded.shape(0), found);
            std::vector<std::uint32_t> nodes(found.size());
            std::vector<std::int64_t> dist(found.size());
            for (std::size_t i = 0; i < found.size(); ++i) {
              nodes[i] = found[i].node;
              dist[i] = found[i].dist;
            }
            return nb::make_tuple(to_numpy(std::move(nodes), {found.size()}),
                                  to_numpy(std::move(dist), {found.size()}));
          },
          "query"_a, "k"_a, "excluded"_a)
      .def(
          "replay",
          // Runs a recorded stream of operations entirely in C++ and times each one, so two
          // indexes can be compared without the interpreter in the measurement. kinds: 0 add,
          // 1 remove, 2 query (k from ks, exclusions excluded[offsets[i]:offsets[i+1]]).
          // Returns per-op nanoseconds and every query's answer, flattened.
          [](Index& x, Array1<std::uint8_t> kinds, Array1<std::uint32_t> nodes,
             Array1<std::uint32_t> ks, Array1<std::uint64_t> offsets,
             Array1<std::uint32_t> excluded) {
            const std::size_t n = kinds.shape(0);
            if (nodes.shape(0) != n || ks.shape(0) != n || offsets.shape(0) != n + 1) {
              throw std::invalid_argument("replay arrays differ in length");
            }
            for (std::size_t i = 0; i < n; ++i) check_node(nodes(i), x.node_count());
            std::vector<std::uint64_t> ns(n);
            std::vector<std::uint64_t> answer_offsets(1, 0);
            std::vector<std::uint32_t> answer_nodes;
            std::vector<std::int64_t> answer_dist;
            std::vector<std::uint64_t> settled(n, 0);
            {
              nb::gil_scoped_release release;
              std::vector<Neighbour> found;
              for (std::size_t i = 0; i < n; ++i) {
                const auto start = std::chrono::steady_clock::now();
                if (kinds(i) == 0) {
                  x.add(nodes(i));
                } else if (kinds(i) == 1) {
                  x.remove(nodes(i));
                } else {
                  x.nearest(nodes(i), ks(i), excluded.data() + offsets(i),
                            offsets(i + 1) - offsets(i), found);
                }
                const auto stop = std::chrono::steady_clock::now();
                ns[i] = static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count());
                if (kinds(i) == 2) {
                  settled[i] = x.settled();
                  for (const Neighbour& f : found) {
                    answer_nodes.push_back(f.node);
                    answer_dist.push_back(f.dist);
                  }
                  answer_offsets.push_back(answer_nodes.size());
                }
              }
            }
            const std::size_t queries = answer_offsets.size() - 1;
            const std::size_t total = answer_nodes.size();
            return nb::make_tuple(to_numpy(std::move(ns), {n}), to_numpy(std::move(settled), {n}),
                                  to_numpy(std::move(answer_offsets), {queries + 1}),
                                  to_numpy(std::move(answer_nodes), {total}),
                                  to_numpy(std::move(answer_dist), {total}));
          },
          "kinds"_a, "nodes"_a, "ks"_a, "offsets"_a, "excluded"_a)
      .def_prop_ro("settled", &Index::settled)
      .def_prop_ro("memory_bytes", &Index::memory_bytes);
}

nb::dict customization_dict(const CustomizationStats& s) {
  nb::dict d;
  d["seconds"] = s.seconds;
  d["triangles"] = s.triangles;
  d["arcs_reevaluated"] = s.arcs_reevaluated;
  d["arcs_changed"] = s.arcs_changed;
  d["full"] = s.full;
  return d;
}

template <typename T>
std::vector<T> to_vector(const Array1<T>& a) {
  return std::vector<T>(a.data(), a.data() + a.shape(0));
}

Publication publication(const std::string& mode) {
  if (mode == "lock") return Publication::kLock;
  if (mode == "snapshot") return Publication::kSnapshot;
  throw std::invalid_argument("mode must be 'lock' or 'snapshot'");
}

const char* publication_name(Publication p) { return p == Publication::kLock ? "lock" : "snapshot"; }

nb::dict write_dict(const WriteReport& r) {
  nb::dict d;
  d["version"] = r.timing.version;
  d["wait_seconds"] = r.timing.wait_seconds;
  d["apply_seconds"] = r.timing.apply_seconds;
  d["publish_seconds"] = r.timing.publish_seconds;
  d["asked_ns"] = r.asked_ns;
  d["visible_ns"] = r.visible_ns;
  d["pinned_versions"] = r.pinned_versions;
  d["customization"] = customization_dict(r.customization);
  return d;
}

nb::dict load_dict(LoadRecords&& r) {
  nb::dict d;
  const std::size_t k = r.latency_ns.size();
  d["start_ns"] = to_numpy(std::move(r.start_ns), {k});
  d["latency_ns"] = to_numpy(std::move(r.latency_ns), {k});
  d["version"] = to_numpy(std::move(r.version), {k});
  d["answer"] = to_numpy(std::move(r.answer), {k});
  d["pair"] = to_numpy(std::move(r.pair), {k});
  d["thread"] = to_numpy(std::move(r.thread), {k});
  return d;
}

nb::tuple route_tuple(TDService::Route&& r, bool arrive_by) {
  const std::size_t k = r.arcs.size();
  nb::object time = nb::none();
  if (arrive_by ? r.time != kNoDeparture : r.time != kNever) time = nb::int_(r.time);
  return nb::make_tuple(time, to_numpy(std::move(r.arcs), {k}), r.version, r.settled);
}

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

  m.def(
      "nested_dissection_order",
      [](const Graph& g, Array1<double> x, Array1<double> y, double balance,
         std::uint32_t leaf_size, bool threads) {
        std::vector<double> xs = to_vector(x), ys = to_vector(y);
        DissectionOptions options;
        options.balance = balance;
        options.leaf_size = leaf_size;
        options.threads = threads;
        DissectionStats stats;
        std::vector<NodeId> order;
        {
          nb::gil_scoped_release release;
          order = nested_dissection_order(g, xs, ys, options, &stats);
        }
        nb::dict d;
        d["seconds"] = stats.seconds;
        d["cuts"] = stats.cuts;
        d["separator_nodes"] = stats.separator_nodes;
        d["augmenting_paths"] = stats.augmenting_paths;
        d["top_separator"] = stats.top_separator;
        const std::size_t n = order.size();
        return nb::make_tuple(to_numpy(std::move(order), {n}), d);
      },
      "graph"_a, "x"_a, "y"_a, "balance"_a = DissectionOptions{}.balance,
      "leaf_size"_a = DissectionOptions{}.leaf_size, "threads"_a = true,
      "Metric-independent rank order (order[r] = node) by nested dissection.");

  nb::class_<CustomizableCH>(m, "CustomizableCH")
      .def(
          "__init__",
          [](CustomizableCH* self, const Graph& g, Array1<std::uint32_t> order) {
            std::vector<NodeId> o = to_vector(order);
            nb::gil_scoped_release release;
            new (self) CustomizableCH(g, o);
          },
          "topology"_a, "order"_a)
      .def(
          "customize",
          [](CustomizableCH& c, Array1<std::uint32_t> weights) {
            std::vector<Weight> w = to_vector(weights);
            nb::gil_scoped_release release;
            c.customize(w);
          },
          "weights"_a, "Full customization: one uint32 weight per topology arc.")
      .def(
          "update",
          [](CustomizableCH& c, Array1<std::uint32_t> arcs, Array1<std::uint32_t> weights) {
            std::vector<std::uint32_t> a = to_vector(arcs);
            std::vector<Weight> w = to_vector(weights);
            CustomizationStats stats;
            {
              nb::gil_scoped_release release;
              stats = c.update(a, w);
            }
            return customization_dict(stats);
          },
          "arcs"_a, "weights"_a, "Change some input arcs; re-evaluate only what depends on them.")
      .def("set_partial_cost", &CustomizableCH::set_partial_cost, "ratio"_a,
           "Price of a partial triangle relative to a full one, for choosing between them; "
           "0 always updates partially.")
      // The hierarchy the customization writes into, for CHQuery and the kNN indexes. It is
      // the same object after every customization: queries built on it see new weights.
      .def_prop_ro(
          "hierarchy", [](CustomizableCH& c) { return &c.hierarchy(); },
          nb::rv_policy::reference_internal)
      .def_prop_ro("customized", &CustomizableCH::customized)
      .def_prop_ro("arc_count", &CustomizableCH::arc_count)
      .def_prop_ro("input_arc_count", &CustomizableCH::input_arc_count)
      .def_prop_ro("triangle_count", &CustomizableCH::triangle_count)
      .def_prop_ro("build_seconds", &CustomizableCH::build_seconds)
      .def_prop_ro("memory_bytes", &CustomizableCH::memory_bytes)
      .def_prop_ro("last", [](const CustomizableCH& c) { return customization_dict(c.last()); });

  nb::class_<NetworkExpansionKNN> ine(m, "NetworkExpansionKNN");
  ine.def(nb::init<const Graph&>(), "graph"_a)
      .def(
          "set_weights",
          [](NetworkExpansionKNN& x, Array1<std::uint32_t> weights) {
            x.set_weights(weights.data(), weights.shape(0));
          },
          "weights"_a, "Replace every arc weight (original arc order); 2**32 - 1 closes it.");
  bind_knn(ine);

  nb::class_<TDRouter>(m, "TDRouter")
      .def(nb::init<const Graph&>(), "topology"_a)
      .def(
          "set_metric",
          [](TDRouter& r, Array1<std::int64_t> starts, Array1<std::uint32_t> times,
             Array1<std::uint8_t> closed) {
            std::vector<Time> s = to_vector(starts);
            std::vector<Weight> t = to_vector(times);
            std::vector<std::uint8_t> c = to_vector(closed);
            nb::gil_scoped_release release;
            r.set_metric(std::move(s), std::move(t), std::move(c));
          },
          "starts"_a, "times"_a, "closed"_a,
          "Epoch starts (cs), epoch-major arc times (cs) and a closed flag per arc.")
      .def(
          "exit",
          [](const TDRouter& r, Time t, std::uint32_t arc) {
            if (arc >= r.arc_count()) throw nb::index_error("arc out of range");
            return r.exit(t, arc);
          },
          "t"_a, "arc"_a)
      .def(
          "dijkstra",
          [](TDRouter& r, NodeId s, NodeId t, Time depart) {
            check_node(s, r.node_count());
            check_node(t, r.node_count());
            nb::gil_scoped_release release;
            return r.dijkstra(s, t, depart);
          },
          "source"_a, "target"_a, "depart"_a, "Earliest arrival (cs), or -1.")
      .def(
          "astar",
          [](TDRouter& r, NodeId s, NodeId t, Time depart, const ContractionHierarchy& lower) {
            check_node(s, r.node_count());
            check_node(t, r.node_count());
            nb::gil_scoped_release release;
            return r.astar(s, t, depart, lower);
          },
          "source"_a, "target"_a, "depart"_a, "lower"_a,
          "Earliest arrival (cs), or -1, by A* with CH-Potentials from `lower`.")
      .def(
          "one_to_many",
          [](TDRouter& r, NodeId s, Time depart, Array1<std::uint32_t> targets) {
            check_node(s, r.node_count());
            std::vector<NodeId> t = checked_ids(targets, r.node_count());
            std::vector<Time> out(t.size());
            {
              nb::gil_scoped_release release;
              r.one_to_many(s, depart, t.data(), t.size(), out.data());
            }
            const std::size_t k = out.size();
            return to_numpy(std::move(out), {k});
          },
          "source"_a, "depart"_a, "targets"_a)
      .def(
          "path_arcs",
          [](const TDRouter& r, NodeId s, NodeId t) {
            std::vector<std::uint32_t> arcs = r.path_arcs(s, t);
            const std::size_t k = arcs.size();
            return to_numpy(std::move(arcs), {k});
          },
          "source"_a, "target"_a, "Routing arcs of the last query's route.")
      .def(
          "time_queries",
          [](TDRouter& r, Array1<std::uint32_t> sources, Array1<std::uint32_t> targets,
             Array1<std::int64_t> departs, const ContractionHierarchy* lower) {
            const std::size_t k = sources.shape(0);
            if (targets.shape(0) != k || departs.shape(0) != k) {
              throw std::invalid_argument("sources, targets and departs differ in length");
            }
            std::vector<NodeId> s = checked_ids(sources, r.node_count());
            std::vector<NodeId> t = checked_ids(targets, r.node_count());
            std::vector<Time> arrive(k);
            std::vector<std::uint64_t> ns(k), settled(k);
            {
              nb::gil_scoped_release release;
              for (std::size_t i = 0; i < k; ++i) {
                auto started = std::chrono::steady_clock::now();
                arrive[i] = lower ? r.astar(s[i], t[i], departs.data()[i], *lower)
                                  : r.dijkstra(s[i], t[i], departs.data()[i]);
                auto finished = std::chrono::steady_clock::now();
                ns[i] = static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(finished - started)
                        .count());
                settled[i] = r.settled();
              }
            }
            return nb::make_tuple(to_numpy(std::move(arrive), {k}), to_numpy(std::move(ns), {k}),
                                  to_numpy(std::move(settled), {k}));
          },
          "sources"_a, "targets"_a, "departs"_a, "lower"_a = nb::none(),
          "Arrivals, nanoseconds and settled nodes per query (A* if `lower` is given).")
      .def(
          "latest_entry",
          [](const TDRouter& r, Time deadline, std::uint32_t arc) {
            if (arc >= r.arc_count()) throw nb::index_error("arc out of range");
            return r.metric().latest_entry(deadline, arc);
          },
          "deadline"_a, "arc"_a, "The latest entry into `arc` that leaves it by `deadline`.")
      .def(
          "latest_departure",
          [](TDRouter& r, NodeId s, NodeId t, Time deadline, const ContractionHierarchy* lower) {
            check_node(s, r.node_count());
            check_node(t, r.node_count());
            Time out;
            {
              nb::gil_scoped_release release;
              out = r.latest_departure(s, t, deadline, lower);
            }
            return out == kNoDeparture ? nb::object(nb::none()) : nb::object(nb::int_(out));
          },
          "source"_a, "target"_a, "deadline"_a, "lower"_a = nb::none(),
          "The latest departure (cs) that arrives by `deadline`, or None; A* if `lower`.")
      .def_prop_ro("settled", &TDRouter::settled)
      .def_prop_ro("epochs", &TDRouter::epochs)
      .def_prop_ro("memory_bytes", &TDRouter::memory_bytes);

  m.def("steady_ns", &steady_ns, "The steady clock the services time themselves with (ns).");

  nb::class_<RoutingService>(m, "RoutingService",
                             "Shortest paths from many threads while the metric changes: every "
                             "answer comes from one published version, and says which.")
      .def(
          "__init__",
          [](RoutingService* self, const Graph& g, Array1<std::uint32_t> order,
             Array1<std::uint32_t> weights, const std::string& mode) {
            std::vector<NodeId> o = to_vector(order);
            std::vector<Weight> w = to_vector(weights);
            const Publication p = publication(mode);
            nb::gil_scoped_release release;
            new (self) RoutingService(g, o, w, p);
          },
          "topology"_a, "order"_a, "weights"_a, "mode"_a = "snapshot")
      .def(
          "update",
          [](RoutingService& svc, Array1<std::uint32_t> arcs, Array1<std::uint32_t> weights) {
            std::vector<std::uint32_t> a = to_vector(arcs);
            std::vector<Weight> w = to_vector(weights);
            WriteReport r;
            {
              nb::gil_scoped_release release;
              r = svc.update(a, w);
            }
            return write_dict(r);
          },
          "arcs"_a, "weights"_a, "Change some arcs' weights (2**32 - 1 closes one).")
      .def(
          "customize",
          [](RoutingService& svc, Array1<std::uint32_t> weights) {
            std::vector<Weight> w = to_vector(weights);
            WriteReport r;
            {
              nb::gil_scoped_release release;
              r = svc.customize(w);
            }
            return write_dict(r);
          },
          "weights"_a, "Replace every weight.")
      .def(
          "distance",
          [](RoutingService& svc, NodeId s, NodeId t) {
            check_node(s, svc.node_count());
            check_node(t, svc.node_count());
            Weight d;
            std::uint64_t v;
            {
              nb::gil_scoped_release release;
              v = svc.distance(s, t, &d);
            }
            return nb::make_tuple(as_signed(d), v);
          },
          "source"_a, "target"_a, "(distance or -1, version).")
      .def(
          "path",
          [](RoutingService& svc, NodeId s, NodeId t) {
            check_node(s, svc.node_count());
            check_node(t, svc.node_count());
            Weight d;
            std::vector<NodeId> nodes;
            std::uint64_t v;
            {
              nb::gil_scoped_release release;
              v = svc.path(s, t, &d, &nodes);
            }
            const std::size_t k = nodes.size();
            return nb::make_tuple(as_signed(d), to_numpy(std::move(nodes), {k}), v);
          },
          "source"_a, "target"_a, "(distance or -1, routing nodes, version).")
      .def(
          "distances",
          [](RoutingService& svc, Array1<std::uint32_t> sources, Array1<std::uint32_t> targets,
             unsigned threads) {
            const std::size_t k = sources.shape(0);
            if (targets.shape(0) != k) throw std::invalid_argument("sources and targets differ");
            std::vector<NodeId> s = checked_ids(sources, svc.node_count());
            std::vector<NodeId> t = checked_ids(targets, svc.node_count());
            std::vector<Weight> raw(k);
            std::uint64_t v;
            {
              nb::gil_scoped_release release;
              v = svc.distances(s.data(), t.data(), k, raw.data(), threads);
            }
            std::vector<std::int64_t> out(k);
            for (std::size_t i = 0; i < k; ++i) out[i] = as_signed(raw[i]);
            return nb::make_tuple(to_numpy(std::move(out), {k}), v);
          },
          "sources"_a, "targets"_a, "threads"_a = 1, "(distances, version): one version for all.")
      .def(
          "table",
          [](RoutingService& svc, Array1<std::uint32_t> sources, Array1<std::uint32_t> targets,
             unsigned threads) {
            std::vector<NodeId> s = checked_ids(sources, svc.node_count());
            std::vector<NodeId> t = checked_ids(targets, svc.node_count());
            std::vector<Weight> raw(s.size() * t.size());
            std::uint64_t v;
            {
              nb::gil_scoped_release release;
              v = svc.table(s.data(), s.size(), t.data(), t.size(), raw.data(), threads);
            }
            std::vector<std::int64_t> out(raw.size());
            for (std::size_t i = 0; i < raw.size(); ++i) out[i] = as_signed(raw[i]);
            return nb::make_tuple(to_numpy(std::move(out), {s.size(), t.size()}), v);
          },
          "sources"_a, "targets"_a, "threads"_a = 1, "(matrix, version): one version for all.")
      .def(
          "load",
          [](RoutingService& svc, Array1<std::uint32_t> sources, Array1<std::uint32_t> targets,
             unsigned readers, double seconds, std::uint64_t seed) {
            const std::size_t k = sources.shape(0);
            if (k == 0 || targets.shape(0) != k) throw std::invalid_argument("bad workload");
            std::vector<NodeId> s = checked_ids(sources, svc.node_count());
            std::vector<NodeId> t = checked_ids(targets, svc.node_count());
            LoadRecords r;
            {
              nb::gil_scoped_release release;
              r = svc.load(s.data(), t.data(), k, readers, seconds, seed);
            }
            return load_dict(std::move(r));
          },
          "sources"_a, "targets"_a, "readers"_a, "seconds"_a, "seed"_a = 1,
          "Benchmark: `readers` threads query random pairs for `seconds`; per-query records.")
      .def_prop_ro("version", &RoutingService::version)
      .def_prop_ro("mode", [](const RoutingService& s) { return publication_name(s.mode()); })
      .def_prop_ro("contexts", &RoutingService::contexts)
      .def_prop_ro("node_count", &RoutingService::node_count)
      .def_prop_ro("memory_bytes", &RoutingService::memory_bytes);

  nb::class_<TDService>(m, "TDService",
                        "Time-dependent leave-at and arrive-by routing from many threads while "
                        "forecasts replace each other.")
      .def(
          "__init__",
          [](TDService* self, const Graph& g, Array1<std::uint32_t> order, const std::string& mode) {
            std::vector<NodeId> o = to_vector(order);
            const Publication p = publication(mode);
            nb::gil_scoped_release release;
            new (self) TDService(g, o, p);
          },
          "topology"_a, "order"_a, "mode"_a = "snapshot")
      .def(
          "install",
          [](TDService& svc, Array1<std::int64_t> starts, Array1<std::uint32_t> times,
             Array1<std::uint8_t> closed) {
            std::vector<Time> s = to_vector(starts);
            std::vector<Weight> t = to_vector(times);
            std::vector<std::uint8_t> c = to_vector(closed);
            WriteReport r;
            {
              nb::gil_scoped_release release;
              r = svc.install(std::move(s), std::move(t), std::move(c));
            }
            return write_dict(r);
          },
          "starts"_a, "times"_a, "closed"_a, "Publish a new forecast.")
      .def(
          "leave_at",
          [](TDService& svc, NodeId s, NodeId t, Time depart, bool astar) {
            check_node(s, svc.node_count());
            check_node(t, svc.node_count());
            TDService::Route r;
            {
              nb::gil_scoped_release release;
              r = svc.leave_at(s, t, depart, astar);
            }
            return route_tuple(std::move(r), false);
          },
          "source"_a, "target"_a, "depart"_a, "astar"_a = true,
          "(arrival or None, arcs, version, settled).")
      .def(
          "arrive_by",
          [](TDService& svc, NodeId s, NodeId t, Time deadline, bool astar) {
            check_node(s, svc.node_count());
            check_node(t, svc.node_count());
            TDService::Route r;
            {
              nb::gil_scoped_release release;
              r = svc.arrive_by(s, t, deadline, astar);
            }
            return route_tuple(std::move(r), true);
          },
          "source"_a, "target"_a, "deadline"_a, "astar"_a = true,
          "(latest departure or None, arcs, version, settled).")
      .def(
          "arrivals",
          [](TDService& svc, Array1<std::uint32_t> sources, Array1<std::uint32_t> targets,
             Array1<std::int64_t> departs, unsigned threads, bool astar) {
            const std::size_t k = sources.shape(0);
            if (targets.shape(0) != k || departs.shape(0) != k) {
              throw std::invalid_argument("sources, targets and departs differ in length");
            }
            std::vector<NodeId> s = checked_ids(sources, svc.node_count());
            std::vector<NodeId> t = checked_ids(targets, svc.node_count());
            std::vector<Time> d = to_vector(departs), out(k);
            std::uint64_t v;
            {
              nb::gil_scoped_release release;
              v = svc.arrivals(s.data(), t.data(), d.data(), k, out.data(), threads, astar);
            }
            return nb::make_tuple(to_numpy(std::move(out), {k}), v);
          },
          "sources"_a, "targets"_a, "departs"_a, "threads"_a = 1, "astar"_a = true,
          "(arrivals with -1 for none, version): one version for all.")
      .def(
          "load",
          [](TDService& svc, Array1<std::uint32_t> sources, Array1<std::uint32_t> targets,
             Array1<std::int64_t> departs, unsigned readers, double seconds, std::uint64_t seed,
             bool astar) {
            const std::size_t k = sources.shape(0);
            if (k == 0 || targets.shape(0) != k || departs.shape(0) != k) {
              throw std::invalid_argument("bad workload");
            }
            std::vector<NodeId> s = checked_ids(sources, svc.node_count());
            std::vector<NodeId> t = checked_ids(targets, svc.node_count());
            std::vector<Time> d = to_vector(departs);
            LoadRecords r;
            {
              nb::gil_scoped_release release;
              r = svc.load(s.data(), t.data(), d.data(), k, readers, seconds, seed, astar);
            }
            return load_dict(std::move(r));
          },
          "sources"_a, "targets"_a, "departs"_a, "readers"_a, "seconds"_a, "seed"_a = 1,
          "astar"_a = true, "Benchmark: leave-at queries from `readers` threads for `seconds`.")
      .def_prop_ro("version", &TDService::version)
      .def_prop_ro("mode", [](const TDService& s) { return publication_name(s.mode()); })
      .def_prop_ro("contexts", &TDService::contexts)
      .def_prop_ro("node_count", &TDService::node_count)
      .def_prop_ro("memory_bytes", &TDService::memory_bytes);

  nb::class_<BucketKNN> buckets(m, "BucketKNN");
  buckets.def(nb::init<const ContractionHierarchy&>(), "hierarchy"_a, nb::keep_alive<1, 2>())
      .def_prop_ro("scanned", &BucketKNN::scanned)
      .def_prop_ro("entries", &BucketKNN::entries);
  bind_knn(buckets);
}
