// RoutingKit's contraction hierarchy behind the same interface as ours, so the benchmark can
// run both on identical graphs, weights and queries. Built only when DISPATCH_ROUTINGKIT_DIR
// is set; nothing in the simulation depends on it.
//
// Query semantics are matched to ours: point-to-point distance and node path, and a
// many-to-many table built the way RoutingKit recommends (targets pinned once, one forward
// search per source).
#include <algorithm>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <chrono>
#include <routingkit/constants.h>
#include <routingkit/contraction_hierarchy.h>
#include <routingkit/customizable_contraction_hierarchy.h>
#include <routingkit/nested_dissection.h>
#include <vector>

#include "graph.h"

namespace nb = nanobind;
using namespace nb::literals;
using dispatch::Graph;
using dispatch::NodeId;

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

std::int64_t as_signed(unsigned d) {
  return d >= RoutingKit::inf_weight ? -1 : static_cast<std::int64_t>(d);
}

// RoutingKit's infinity is 2^31 - 1, and its customization relies on inf + inf not
// overflowing. Ours is 2^32 - 1. Passing ours through unchanged makes a closed arc's sums wrap
// to small numbers, and RoutingKit then routes through the closure: so clamp at the border.
std::vector<unsigned> rk_weights(const Array1<std::uint32_t>& weights) {
  std::vector<unsigned> w(weights.data(), weights.data() + weights.shape(0));
  for (unsigned& x : w) x = std::min(x, RoutingKit::inf_weight);
  return w;
}

RoutingKit::ContractionHierarchy build(const Graph& g, unsigned max_pop_count, double* seconds) {
  std::vector<unsigned> tail, head, weight;
  tail.reserve(g.arc_count());
  for (NodeId u = 0; u < g.node_count(); ++u) {
    for (std::uint32_t a = g.first_out[u]; a < g.first_out[u + 1]; ++a) tail.push_back(u);
  }
  head.assign(g.head.begin(), g.head.end());
  weight.assign(g.weight.begin(), g.weight.end());
  auto started = std::chrono::steady_clock::now();
  auto ch = RoutingKit::ContractionHierarchy::build(g.node_count(), std::move(tail),
                                                    std::move(head), std::move(weight),
                                                    {}, max_pop_count);
  *seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  return ch;
}

std::size_t side_bytes(const RoutingKit::ContractionHierarchy::Side& s) {
  return 4 * (s.first_out.capacity() + s.head.capacity() + s.weight.capacity() +
              s.shortcut_first_arc.capacity() + s.shortcut_second_arc.capacity()) +
         s.is_shortcut_an_original_arc.size() / 8;
}

class RoutingKitCH {
 public:
  RoutingKitCH(const Graph& g, unsigned max_pop_count)
      : ch_(build(g, max_pop_count, &seconds_)), query_(ch_) {}

  void check(NodeId v) const {
    if (v >= ch_.node_count()) throw nb::index_error("node id out of range");
  }

  unsigned distance(NodeId s, NodeId t) {
    query_.reset().add_source(s).add_target(t).run();
    return query_.get_distance();
  }

  std::vector<unsigned> path(NodeId s, NodeId t, unsigned* d) {
    *d = distance(s, t);
    if (*d >= RoutingKit::inf_weight) return {};
    return query_.get_node_path();
  }

  std::vector<std::int64_t> table(const std::vector<unsigned>& sources,
                                  const std::vector<unsigned>& targets) {
    std::vector<std::int64_t> out(sources.size() * targets.size(), -1);
    if (sources.empty() || targets.empty()) return out;
    query_.reset().pin_targets(targets);
    std::vector<unsigned> row(targets.size());
    for (std::size_t i = 0; i < sources.size(); ++i) {
      query_.reset_source().add_source(sources[i]).run_to_pinned_targets();
      query_.get_distances_to_targets(row.data());
      for (std::size_t j = 0; j < targets.size(); ++j) {
        out[i * targets.size() + j] = as_signed(row[j]);
      }
    }
    return out;
  }

  std::size_t memory_bytes() const {
    return 4 * (ch_.rank.capacity() + ch_.order.capacity()) + side_bytes(ch_.forward) +
           side_bytes(ch_.backward);
  }

  double seconds() const { return seconds_; }
  NodeId node_count() const { return ch_.node_count(); }
  std::size_t upward_arcs() const { return ch_.forward.head.size() + ch_.backward.head.size(); }

 private:
  double seconds_ = 0;
  RoutingKit::ContractionHierarchy ch_;
  RoutingKit::ContractionHierarchyQuery query_;
};

double seconds_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

std::vector<unsigned> tails_of(const Graph& g) {
  std::vector<unsigned> tail;
  tail.reserve(g.arc_count());
  for (NodeId u = 0; u < g.node_count(); ++u) {
    for (std::uint32_t a = g.first_out[u]; a < g.first_out[u + 1]; ++a) tail.push_back(u);
  }
  return tail;
}

// RoutingKit's customizable CH: its own order (inertial flow), customization, partial
// customization and query, given the same graph and weights as ours.
class RoutingKitCCH {
 public:
  RoutingKitCCH(const Graph& g, std::vector<unsigned> order) {
    auto started = std::chrono::steady_clock::now();
    cch_ = RoutingKit::CustomizableContractionHierarchy(
        std::move(order), tails_of(g), std::vector<unsigned>(g.head.begin(), g.head.end()));
    build_seconds_ = seconds_since(started);
    weights_.assign(g.arc_count(), RoutingKit::inf_weight);
    metric_ = RoutingKit::CustomizableContractionHierarchyMetric(cch_, weights_);
    partial_ = RoutingKit::CustomizableContractionHierarchyPartialCustomization(cch_);
  }

  double customize(const std::vector<unsigned>& weights) {
    if (weights.size() != weights_.size()) throw std::invalid_argument("one weight per arc");
    weights_ = weights;
    auto started = std::chrono::steady_clock::now();
    metric_.reset(cch_, weights_);
    metric_.customize();
    query_.reset(metric_);
    return seconds_since(started);
  }

  double update(const std::vector<unsigned>& arcs, const std::vector<unsigned>& weights) {
    auto started = std::chrono::steady_clock::now();
    partial_.reset();
    for (std::size_t i = 0; i < arcs.size(); ++i) {
      weights_.at(arcs[i]) = weights[i];
      partial_.update_arc(arcs[i]);
    }
    partial_.customize(metric_);
    return seconds_since(started);
  }

  unsigned distance(NodeId s, NodeId t) {
    query_.reset().add_source(s).add_target(t).run();
    return query_.get_distance();
  }

  std::size_t arc_count() const { return cch_.cch_arc_count(); }
  double build_seconds() const { return build_seconds_; }
  NodeId node_count() const { return cch_.node_count(); }

 private:
  RoutingKit::CustomizableContractionHierarchy cch_;
  std::vector<unsigned> weights_;
  RoutingKit::CustomizableContractionHierarchyMetric metric_;
  RoutingKit::CustomizableContractionHierarchyPartialCustomization partial_;
  RoutingKit::CustomizableContractionHierarchyQuery query_;
  double build_seconds_ = 0;
};

std::vector<unsigned> checked(const RoutingKitCH& rk, const Array1<std::uint32_t>& ids) {
  std::vector<unsigned> out(ids.data(), ids.data() + ids.shape(0));
  for (unsigned v : out) rk.check(v);
  return out;
}

}  // namespace

NB_MODULE(_routingkit, m) {
  m.doc() = "RoutingKit's contraction hierarchy, as a benchmark baseline.";
  nb::class_<RoutingKitCH>(m, "RoutingKitCH")
      .def(
          "__init__",
          [](RoutingKitCH* self, const Graph& g, unsigned max_pop_count) {
            nb::gil_scoped_release release;
            new (self) RoutingKitCH(g, max_pop_count);
          },
          "graph"_a, "max_pop_count"_a = RoutingKit::ContractionHierarchy::default_max_pop_count)
      .def(
          "distance",
          [](RoutingKitCH& rk, NodeId s, NodeId t) {
            rk.check(s);
            rk.check(t);
            return as_signed(rk.distance(s, t));
          },
          "source"_a, "target"_a)
      .def(
          "path",
          [](RoutingKitCH& rk, NodeId s, NodeId t) {
            rk.check(s);
            rk.check(t);
            unsigned d;
            std::vector<unsigned> nodes = rk.path(s, t, &d);
            std::size_t size = nodes.size();
            return nb::make_tuple(as_signed(d), to_numpy(std::move(nodes), {size}));
          },
          "source"_a, "target"_a)
      .def(
          "distance_table",
          [](RoutingKitCH& rk, Array1<std::uint32_t> sources, Array1<std::uint32_t> targets) {
            std::vector<unsigned> s = checked(rk, sources), t = checked(rk, targets);
            std::vector<std::int64_t> out;
            {
              nb::gil_scoped_release release;
              out = rk.table(s, t);
            }
            return to_numpy(std::move(out), {s.size(), t.size()});
          },
          "sources"_a, "targets"_a)
      .def(
          "time_distances",
          [](RoutingKitCH& rk, Array1<std::uint32_t> sources, Array1<std::uint32_t> targets) {
            std::vector<unsigned> s = checked(rk, sources), t = checked(rk, targets);
            if (s.size() != t.size()) throw std::invalid_argument("length mismatch");
            std::vector<std::int64_t> dist(s.size());
            std::vector<std::uint64_t> ns(s.size());
            {
              nb::gil_scoped_release release;
              for (std::size_t i = 0; i < s.size(); ++i) {
                auto started = std::chrono::steady_clock::now();
                unsigned d = rk.distance(s[i], t[i]);
                auto finished = std::chrono::steady_clock::now();
                dist[i] = as_signed(d);
                ns[i] = static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(finished - started)
                        .count());
              }
            }
            return nb::make_tuple(to_numpy(std::move(dist), {s.size()}),
                                  to_numpy(std::move(ns), {s.size()}));
          },
          "sources"_a, "targets"_a)
      .def_prop_ro("memory_bytes", &RoutingKitCH::memory_bytes)
      .def_prop_ro("build_seconds", &RoutingKitCH::seconds)
      .def_prop_ro("upward_arcs", &RoutingKitCH::upward_arcs)
      .def_prop_ro("node_count", &RoutingKitCH::node_count);

  m.def(
      "inertial_flow_order",
      [](const Graph& g, Array1<float> latitude, Array1<float> longitude) {
        std::vector<float> lat(latitude.data(), latitude.data() + latitude.shape(0));
        std::vector<float> lon(longitude.data(), longitude.data() + longitude.shape(0));
        std::vector<unsigned> head(g.head.begin(), g.head.end()), tail = tails_of(g);
        std::vector<unsigned> order;
        double seconds;
        {
          nb::gil_scoped_release release;
          auto started = std::chrono::steady_clock::now();
          order = RoutingKit::compute_nested_node_dissection_order_using_inertial_flow(
              g.node_count(), tail, head, lat, lon);
          seconds = seconds_since(started);
        }
        const std::size_t n = order.size();
        return nb::make_tuple(to_numpy(std::move(order), {n}), seconds);
      },
      "graph"_a, "latitude"_a, "longitude"_a);

  nb::class_<RoutingKitCCH>(m, "RoutingKitCCH")
      .def(
          "__init__",
          [](RoutingKitCCH* self, const Graph& g, Array1<std::uint32_t> order) {
            std::vector<unsigned> o(order.data(), order.data() + order.shape(0));
            nb::gil_scoped_release release;
            new (self) RoutingKitCCH(g, std::move(o));
          },
          "graph"_a, "order"_a)
      .def(
          "customize",
          [](RoutingKitCCH& c, Array1<std::uint32_t> weights) {
            std::vector<unsigned> w = rk_weights(weights);
            nb::gil_scoped_release release;
            return c.customize(w);
          },
          "weights"_a)
      .def(
          "update",
          [](RoutingKitCCH& c, Array1<std::uint32_t> arcs, Array1<std::uint32_t> weights) {
            std::vector<unsigned> a(arcs.data(), arcs.data() + arcs.shape(0));
            std::vector<unsigned> w = rk_weights(weights);
            nb::gil_scoped_release release;
            return c.update(a, w);
          },
          "arcs"_a, "weights"_a)
      .def(
          "distance",
          [](RoutingKitCCH& c, NodeId s, NodeId t) {
            if (s >= c.node_count() || t >= c.node_count()) throw nb::index_error("node id");
            return as_signed(c.distance(s, t));
          },
          "source"_a, "target"_a)
      .def(
          "time_distances",
          [](RoutingKitCCH& c, Array1<std::uint32_t> sources, Array1<std::uint32_t> targets) {
            if (sources.shape(0) != targets.shape(0)) throw std::invalid_argument("lengths");
            const std::size_t k = sources.shape(0);
            for (std::size_t i = 0; i < k; ++i) {
              if (sources.data()[i] >= c.node_count() || targets.data()[i] >= c.node_count()) {
                throw nb::index_error("node id out of range");
              }
            }
            std::vector<std::int64_t> dist(k);
            std::vector<std::uint64_t> ns(k);
            {
              nb::gil_scoped_release release;
              for (std::size_t i = 0; i < k; ++i) {
                auto started = std::chrono::steady_clock::now();
                unsigned d = c.distance(sources.data()[i], targets.data()[i]);
                auto finished = std::chrono::steady_clock::now();
                dist[i] = as_signed(d);
                ns[i] = static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(finished - started)
                        .count());
              }
            }
            return nb::make_tuple(to_numpy(std::move(dist), {k}), to_numpy(std::move(ns), {k}));
          },
          "sources"_a, "targets"_a)
      .def_prop_ro("arc_count", &RoutingKitCCH::arc_count)
      .def_prop_ro("build_seconds", &RoutingKitCCH::build_seconds);
}
