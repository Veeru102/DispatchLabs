#include "service.h"

#include <algorithm>
#include <chrono>
#include <random>
#include <thread>

namespace dispatch {

namespace {

using Clock = std::chrono::steady_clock;

double since(Clock::time_point t) {
  return std::chrono::duration<double>(Clock::now() - t).count();
}

// Runs body(worker) on `threads` threads (the caller's among them) and waits for all.
template <typename Body>
void parallel(unsigned threads, Body&& body) {
  std::vector<std::thread> workers;
  workers.reserve(threads > 0 ? threads - 1 : 0);
  for (unsigned w = 1; w < threads; ++w) workers.emplace_back([&body, w] { body(w); });
  body(0);
  for (std::thread& t : workers) t.join();
}

// How many threads a batch of `count` items is worth: one per 64 items at least.
unsigned threads_for(unsigned asked, std::size_t count) {
  const std::size_t useful = std::max<std::size_t>(1, count / 64);
  return static_cast<unsigned>(std::clamp<std::size_t>(asked, 1, useful));
}

struct Recorder {
  LoadRecords records;
  void add(std::uint64_t start, std::uint64_t end, std::uint64_t version, std::int64_t answer,
           std::uint32_t pair, std::uint8_t thread) {
    records.start_ns.push_back(start);
    const std::uint64_t ns = end - start;
    records.latency_ns.push_back(static_cast<std::uint32_t>(std::min<std::uint64_t>(ns, ~0u)));
    records.version.push_back(static_cast<std::uint32_t>(version));
    records.answer.push_back(answer);
    records.pair.push_back(pair);
    records.thread.push_back(thread);
  }
};

LoadRecords merge(std::vector<Recorder>& parts) {
  LoadRecords out;
  auto append = [](auto& into, auto& from) { into.insert(into.end(), from.begin(), from.end()); };
  for (Recorder& r : parts) {
    append(out.start_ns, r.records.start_ns);
    append(out.latency_ns, r.records.latency_ns);
    append(out.version, r.records.version);
    append(out.answer, r.records.answer);
    append(out.pair, r.records.pair);
    append(out.thread, r.records.thread);
  }
  return out;
}

}  // namespace

std::uint64_t steady_ns() {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch())
          .count());
}

// -- the static (customizable) service --------------------------------------------------------

RoutingService::RoutingService(const Graph& topology, const std::vector<NodeId>& order,
                               const std::vector<Weight>& weights, Publication mode)
    : node_count_(topology.node_count()), cch_(topology, order) {
  cch_.customize(weights);
  std::shared_ptr<const ContractionHierarchy> first;
  if (mode == Publication::kSnapshot) {
    first = std::make_shared<const ContractionHierarchy>(cch_.hierarchy());
  }
  pub_ = std::make_unique<Publisher<ContractionHierarchy>>(mode, &cch_.hierarchy(),
                                                           std::move(first));
}

WriteReport RoutingService::write(bool full, const std::vector<std::uint32_t>& arcs,
                                  const std::vector<Weight>& weights) {
  std::lock_guard<std::mutex> one_writer(writer_);
  WriteReport report;
  report.asked_ns = steady_ns();
  auto change = [&] {
    if (full) {
      cch_.customize(weights);
      report.customization = cch_.last();
      report.customization.full = true;
    } else {
      report.customization = cch_.update(arcs, weights);
    }
  };
  if (pub_->mode() == Publication::kLock) {
    report.timing = pub_->write_in_place(change);
  } else {
    // The working hierarchy is the writer's alone: readers only ever see published copies.
    const auto started = Clock::now();
    change();
    report.timing.apply_seconds = since(started);
    const auto copying = Clock::now();
    report.timing.version =
        pub_->publish(std::make_shared<const ContractionHierarchy>(cch_.hierarchy()));
    report.timing.publish_seconds = since(copying);
    report.pinned_versions = pub_->release_retired();
  }
  report.visible_ns = steady_ns();
  return report;
}

WriteReport RoutingService::update(const std::vector<std::uint32_t>& arcs,
                                   const std::vector<Weight>& weights) {
  return write(false, arcs, weights);
}

WriteReport RoutingService::customize(const std::vector<Weight>& weights) {
  return write(true, {}, weights);
}

std::unique_ptr<CHQuery> RoutingService::borrow(const Pin& pin) {
  std::unique_ptr<CHQuery> q = pool_.take([&] { return std::make_unique<CHQuery>(*pin); });
  q->rebind(*pin);
  return q;
}

std::uint64_t RoutingService::distance(NodeId source, NodeId target, Weight* out) {
  Pin pin = pub_->pin();
  std::unique_ptr<CHQuery> q = borrow(pin);
  *out = q->distance(source, target);
  pool_.give(std::move(q));
  return pin.version();
}

std::uint64_t RoutingService::path(NodeId source, NodeId target, Weight* distance,
                                   std::vector<NodeId>* nodes) {
  Pin pin = pub_->pin();
  std::unique_ptr<CHQuery> q = borrow(pin);
  *nodes = q->path(source, target, distance);
  pool_.give(std::move(q));
  return pin.version();
}

std::uint64_t RoutingService::distances(const NodeId* sources, const NodeId* targets,
                                        std::size_t count, Weight* out, unsigned threads) {
  Pin pin = pub_->pin();  // held here for the whole batch, whichever thread does the work
  constexpr std::size_t kBlock = 256;
  const unsigned n = threads_for(threads, count);
  parallel(n, [&](unsigned w) {
    std::unique_ptr<CHQuery> q = borrow(pin);
    for (std::size_t lo = w * kBlock; lo < count; lo += n * kBlock) {
      const std::size_t hi = std::min(count, lo + kBlock);
      for (std::size_t i = lo; i < hi; ++i) out[i] = q->distance(sources[i], targets[i]);
    }
    pool_.give(std::move(q));
  });
  return pin.version();
}

std::uint64_t RoutingService::table(const NodeId* sources, std::size_t source_count,
                                    const NodeId* targets, std::size_t target_count, Weight* out,
                                    unsigned threads) {
  Pin pin = pub_->pin();
  // Each thread takes a band of rows; every band repeats the targets' backward searches,
  // which costs |T| searches per thread and keeps the threads independent.
  const unsigned n = threads_for(threads, source_count * 64);
  parallel(n, [&](unsigned w) {
    const std::size_t lo = source_count * w / n, hi = source_count * (w + 1) / n;
    if (lo == hi) return;
    std::unique_ptr<CHQuery> q = borrow(pin);
    q->distance_table(sources + lo, hi - lo, targets, target_count, out + lo * target_count);
    pool_.give(std::move(q));
  });
  return pin.version();
}

LoadRecords RoutingService::load(const NodeId* sources, const NodeId* targets, std::size_t count,
                                 unsigned readers, double seconds, std::uint64_t seed) {
  std::vector<std::unique_ptr<CHQuery>> mine(std::max(1u, readers));
  {
    Pin pin = pub_->pin();
    for (auto& q : mine) q = borrow(pin);
  }
  // Each reader keeps its query object; it pins and rebinds per query, as a server would.
  std::vector<Recorder> parts(mine.size());
  const std::uint64_t deadline =
      steady_ns() + static_cast<std::uint64_t>(std::max(0.0, seconds) * 1e9);
  parallel(static_cast<unsigned>(mine.size()), [&](unsigned w) {
    std::mt19937_64 rng(seed * 1'000'003 + w);
    std::uniform_int_distribution<std::size_t> pick(0, count - 1);
    CHQuery& q = *mine[w];
    Recorder& rec = parts[w];
    rec.records.start_ns.reserve(1 << 16);
    while (true) {
      const std::uint64_t start = steady_ns();
      if (start >= deadline) break;
      const std::size_t i = pick(rng);
      Weight d;
      std::uint64_t version;
      {
        Pin pin = pub_->pin();
        q.rebind(*pin);
        d = q.distance(sources[i], targets[i]);
        version = pin.version();
      }
      rec.add(start, steady_ns(), version, d == kInf ? -1 : static_cast<std::int64_t>(d),
              static_cast<std::uint32_t>(i), static_cast<std::uint8_t>(w));
    }
  });
  for (auto& q : mine) pool_.give(std::move(q));
  return merge(parts);
}

std::size_t RoutingService::memory_bytes() const {
  std::size_t bytes = cch_.memory_bytes();
  if (pub_->mode() == Publication::kSnapshot) bytes += cch_.hierarchy().memory_bytes();
  return bytes;
}

// -- the time-dependent service ---------------------------------------------------------------

TDService::TDService(const Graph& topology, const std::vector<NodeId>& order, Publication mode)
    : topology_(std::make_shared<const TDTopology>(topology)), bounds_(topology, order) {
  const std::uint32_t m = topology_->arc_count();
  live_.metric = std::make_shared<const TDMetric>(
      m, std::vector<Time>{0}, std::vector<Weight>(m, 0), std::vector<std::uint8_t>(m, 1));
  bounds_.customize(live_.metric->lower_bounds());
  live_.bounds = &bounds_.hierarchy();
  std::shared_ptr<const TDVersion> first;
  if (mode == Publication::kSnapshot) {
    auto copy = std::make_shared<const ContractionHierarchy>(bounds_.hierarchy());
    first = std::make_shared<const TDVersion>(TDVersion{live_.metric, copy, copy.get()});
  }
  pub_ = std::make_unique<Publisher<TDVersion>>(mode, &live_, std::move(first));
}

WriteReport TDService::install(std::vector<Time> starts, std::vector<Weight> times,
                               std::vector<std::uint8_t> closed) {
  std::lock_guard<std::mutex> one_writer(writer_);
  WriteReport report;
  report.asked_ns = steady_ns();
  // Built and checked before anyone waits: neither mode charges readers for it.
  auto metric = std::make_shared<const TDMetric>(topology_->arc_count(), std::move(starts),
                                                 std::move(times), std::move(closed));
  const std::vector<Weight> lower = metric->lower_bounds();
  if (pub_->mode() == Publication::kLock) {
    report.timing = pub_->write_in_place([&] {
      live_.metric = metric;
      bounds_.customize(lower);
    });
  } else {
    const auto started = Clock::now();
    bounds_.customize(lower);
    report.timing.apply_seconds = since(started);
    const auto copying = Clock::now();
    auto copy = std::make_shared<const ContractionHierarchy>(bounds_.hierarchy());
    report.timing.version =
        pub_->publish(std::make_shared<const TDVersion>(TDVersion{metric, copy, copy.get()}));
    report.timing.publish_seconds = since(copying);
    report.pinned_versions = pub_->release_retired();
  }
  report.customization = bounds_.last();
  report.customization.full = true;
  report.visible_ns = steady_ns();
  return report;
}

std::unique_ptr<TDRouter> TDService::borrow(const Pin& pin) {
  std::unique_ptr<TDRouter> r = pool_.take([&] { return std::make_unique<TDRouter>(topology_); });
  r->use(*pin->metric);
  return r;
}

TDService::Route TDService::leave_at(NodeId source, NodeId target, Time depart, bool astar) {
  Pin pin = pub_->pin();
  std::unique_ptr<TDRouter> r = borrow(pin);
  Route out;
  out.time = astar ? r->astar(source, target, depart, *pin->bounds)
                   : r->dijkstra(source, target, depart);
  out.arcs = r->path_arcs(source, target);
  out.settled = r->settled();
  out.version = pin.version();
  pool_.give(std::move(r));
  return out;
}

TDService::Route TDService::arrive_by(NodeId source, NodeId target, Time deadline, bool astar) {
  Pin pin = pub_->pin();
  std::unique_ptr<TDRouter> r = borrow(pin);
  Route out;
  out.time = r->latest_departure(source, target, deadline, astar ? pin->bounds : nullptr);
  out.arcs = r->path_arcs(source, target);
  out.settled = r->settled();
  out.version = pin.version();
  pool_.give(std::move(r));
  return out;
}

std::uint64_t TDService::arrivals(const NodeId* sources, const NodeId* targets,
                                  const Time* departs, std::size_t count, Time* out,
                                  unsigned threads, bool astar) {
  Pin pin = pub_->pin();
  const unsigned n = std::clamp<unsigned>(threads, 1, static_cast<unsigned>(std::max<std::size_t>(1, count)));
  parallel(n, [&](unsigned w) {
    std::unique_ptr<TDRouter> r = borrow(pin);
    for (std::size_t i = w; i < count; i += n) {
      out[i] = astar ? r->astar(sources[i], targets[i], departs[i], *pin->bounds)
                     : r->dijkstra(sources[i], targets[i], departs[i]);
    }
    pool_.give(std::move(r));
  });
  return pin.version();
}

LoadRecords TDService::load(const NodeId* sources, const NodeId* targets, const Time* departs,
                            std::size_t count, unsigned readers, double seconds,
                            std::uint64_t seed, bool astar) {
  std::vector<std::unique_ptr<TDRouter>> mine(std::max(1u, readers));
  for (auto& r : mine) {
    r = pool_.take([&] { return std::make_unique<TDRouter>(topology_); });
  }
  std::vector<Recorder> parts(mine.size());
  const std::uint64_t deadline =
      steady_ns() + static_cast<std::uint64_t>(std::max(0.0, seconds) * 1e9);
  parallel(static_cast<unsigned>(mine.size()), [&](unsigned w) {
    std::mt19937_64 rng(seed * 1'000'003 + w);
    std::uniform_int_distribution<std::size_t> pick(0, count - 1);
    TDRouter& r = *mine[w];
    Recorder& rec = parts[w];
    rec.records.start_ns.reserve(1 << 12);
    while (true) {
      const std::uint64_t start = steady_ns();
      if (start >= deadline) break;
      const std::size_t i = pick(rng);
      Time t;
      std::uint64_t version;
      {
        Pin pin = pub_->pin();
        r.use(*pin->metric);
        t = astar ? r.astar(sources[i], targets[i], departs[i], *pin->bounds)
                  : r.dijkstra(sources[i], targets[i], departs[i]);
        version = pin.version();
      }
      rec.add(start, steady_ns(), version, t, static_cast<std::uint32_t>(i),
              static_cast<std::uint8_t>(w));
    }
  });
  for (auto& r : mine) pool_.give(std::move(r));
  return merge(parts);
}

std::size_t TDService::memory_bytes() const {
  Pin pin = pub_->pin();
  std::size_t bytes = topology_->memory_bytes() + bounds_.memory_bytes() +
                      pin->metric->memory_bytes();
  if (pub_->mode() == Publication::kSnapshot) bytes += pin->bounds->memory_bytes();
  return bytes;
}

}  // namespace dispatch
