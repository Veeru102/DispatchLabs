// Routing services: queries from any number of threads while traffic changes the metric.
//
// A CustomizableCH changes its hierarchy in place, and a CHQuery reads that hierarchy with
// no synchronization of its own, so the two cannot run at once (corrections C11). The
// services here put a Publisher (publish.h) between them: every query, or every batch, pins
// one version of the metric and answers entirely from it, and reports which version that
// was. The publication mode is a constructor argument so the reader-writer lock and
// snapshot publication can be measured on the same workload.
//
// Query working memory (a CHQuery or TDRouter: arrays the size of the graph) is kept in a
// pool and borrowed per call, so a service serves any number of threads, Python's included
// (the bindings release the GIL for every call), and allocates a context only when more
// threads arrive at once than ever before.
//
// Writers are serialized among themselves. Only the services' own methods may change the
// metric: the CustomizableCH inside is private to the writer.
#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "cch.h"
#include "ch.h"
#include "ch_query.h"
#include "publish.h"
#include "td.h"

namespace dispatch {

// Steady-clock nanoseconds: the clock the load drivers and write reports use.
std::uint64_t steady_ns();

struct WriteReport {
  WriteTiming timing;
  CustomizationStats customization;
  std::uint64_t asked_ns = 0;    // steady_ns() when the write was asked for
  std::uint64_t visible_ns = 0;  // steady_ns() when new readers started seeing it
  std::size_t pinned_versions = 0;  // kSnapshot: superseded versions readers still hold
};

// Per-query records from a load run, one entry per answer, in no particular order.
struct LoadRecords {
  std::vector<std::uint64_t> start_ns;    // steady_ns() at the query's start
  std::vector<std::uint32_t> latency_ns;  // pin + search, saturating at 2^32 - 1
  std::vector<std::uint32_t> version;
  std::vector<std::int64_t> answer;  // distance, arrival or departure; -1 if none
  std::vector<std::uint32_t> pair;   // which (source, target) of the workload
  std::vector<std::uint8_t> thread;
};

template <typename Context>
class ContextPool {
 public:
  template <typename Make>
  std::unique_ptr<Context> take(Make&& make) {
    {
      std::lock_guard<std::mutex> guard(mutex_);
      if (!free_.empty()) {
        std::unique_ptr<Context> c = std::move(free_.back());
        free_.pop_back();
        return c;
      }
      ++created_;
    }
    return make();
  }
  void give(std::unique_ptr<Context> c) {
    std::lock_guard<std::mutex> guard(mutex_);
    free_.push_back(std::move(c));
  }
  std::size_t created() const {
    std::lock_guard<std::mutex> guard(mutex_);
    return created_;
  }

 private:
  mutable std::mutex mutex_;
  std::vector<std::unique_ptr<Context>> free_;
  std::size_t created_ = 0;
};

class RoutingService {
 public:
  RoutingService(const Graph& topology, const std::vector<NodeId>& order,
                 const std::vector<Weight>& weights, Publication mode);

  // Writers. update() re-evaluates what the changed arcs can affect (or customizes in full
  // when that is cheaper); customize() replaces every weight.
  WriteReport update(const std::vector<std::uint32_t>& arcs, const std::vector<Weight>& weights);
  WriteReport customize(const std::vector<Weight>& weights);

  // Readers. Each call answers from one version and returns its number.
  std::uint64_t distance(NodeId source, NodeId target, Weight* out);
  std::uint64_t path(NodeId source, NodeId target, Weight* distance, std::vector<NodeId>* nodes);
  // out[i] = distance(sources[i], targets[i]), on `threads` threads, one version for all.
  std::uint64_t distances(const NodeId* sources, const NodeId* targets, std::size_t count,
                          Weight* out, unsigned threads);
  // out[i * target_count + j], one version for the whole table; rows split across threads.
  std::uint64_t table(const NodeId* sources, std::size_t source_count, const NodeId* targets,
                      std::size_t target_count, Weight* out, unsigned threads);

  // Benchmark driver: `readers` threads each answer one random pair at a time, pinning a
  // version per query, until `seconds` have passed. Writes may run meanwhile from another
  // thread; that is the point.
  LoadRecords load(const NodeId* sources, const NodeId* targets, std::size_t count,
                   unsigned readers, double seconds, std::uint64_t seed);

  std::uint64_t version() const { return pub_->version(); }
  Publication mode() const { return pub_->mode(); }
  NodeId node_count() const { return node_count_; }
  std::size_t contexts() const { return pool_.created(); }
  // The writer's hierarchy and, under kSnapshot, the published copy (one hierarchy's worth;
  // pinned superseded versions come on top, see WriteReport::pinned_versions).
  std::size_t memory_bytes() const;

 private:
  using Pin = Publisher<ContractionHierarchy>::Pin;
  WriteReport write(bool full, const std::vector<std::uint32_t>& arcs,
                    const std::vector<Weight>& weights);
  std::unique_ptr<CHQuery> borrow(const Pin& pin);

  NodeId node_count_;
  CustomizableCH cch_;
  std::mutex writer_;
  std::unique_ptr<Publisher<ContractionHierarchy>> pub_;
  ContextPool<CHQuery> pool_;
};

// One published time-dependent forecast: the metric and the lower-bound hierarchy that
// guides A* on it.
struct TDVersion {
  std::shared_ptr<const TDMetric> metric;
  std::shared_ptr<const ContractionHierarchy> bounds_copy;  // kSnapshot: owns the copy
  const ContractionHierarchy* bounds = nullptr;
};

class TDService {
 public:
  // Every arc closed until the first install().
  TDService(const Graph& topology, const std::vector<NodeId>& order, Publication mode);

  // Writer: a new forecast (see TDMetric for the arguments). The metric is built and
  // checked before any reader is held up; then its lower bounds are customized.
  WriteReport install(std::vector<Time> starts, std::vector<Weight> times,
                      std::vector<std::uint8_t> closed);

  struct Route {
    Time time = kNever;  // arrival (leave-at) or departure (arrive-by); see td.h sentinels
    std::uint64_t version = 0;
    std::uint64_t settled = 0;
    std::vector<std::uint32_t> arcs;
  };
  Route leave_at(NodeId source, NodeId target, Time depart, bool astar);
  Route arrive_by(NodeId source, NodeId target, Time deadline, bool astar);
  // Earliest arrivals for many queries on `threads` threads, one version for all.
  std::uint64_t arrivals(const NodeId* sources, const NodeId* targets, const Time* departs,
                         std::size_t count, Time* out, unsigned threads, bool astar);

  // Benchmark driver, as RoutingService::load, for leave-at queries.
  LoadRecords load(const NodeId* sources, const NodeId* targets, const Time* departs,
                   std::size_t count, unsigned readers, double seconds, std::uint64_t seed,
                   bool astar);

  std::uint64_t version() const { return pub_->version(); }
  Publication mode() const { return pub_->mode(); }
  NodeId node_count() const { return topology_->node_count(); }
  std::size_t contexts() const { return pool_.created(); }
  std::size_t memory_bytes() const;

 private:
  using Pin = Publisher<TDVersion>::Pin;
  std::unique_ptr<TDRouter> borrow(const Pin& pin);

  std::shared_ptr<const TDTopology> topology_;
  CustomizableCH bounds_;
  TDVersion live_;  // kLock: the one version, changed in place
  std::mutex writer_;
  std::unique_ptr<Publisher<TDVersion>> pub_;
  ContextPool<TDRouter> pool_;
};

}  // namespace dispatch
