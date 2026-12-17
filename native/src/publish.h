// Versioned publication of a value that readers query while a writer changes it.
//
// Two ways to keep readers off a half-written value, chosen per instance so they can be
// measured against each other on the same workload:
//
// - kLock: one copy, changed in place. A reader holds a shared lock for as long as it uses
//   the value; a writer takes the lock exclusively, so it waits for every reader in flight
//   and every new reader waits for it. Costs no memory; a long write stalls readers, and a
//   long read delays the write (std::shared_mutex here prefers writers, so a writer is
//   never starved, but it still waits for the reads already running).
// - kSnapshot: the writer builds the next version off to the side and publishes it with
//   one pointer swap. A reader pins the version current when it starts (a reference count)
//   and keeps it however long it runs, so readers never wait and a write never waits for
//   readers. Costs a copy per write and the memory of every version still pinned. Versions
//   no reader holds any more are freed by the writer, not by whichever reader let go last,
//   so a reader never pays for freeing a large value.
//
// Either way every answer is computed against exactly one version, and carries its number:
// versions count writes from 1, and a reader never sees them go backwards.
//
// A thread must not take a second pin while it holds one. Under kLock, with a writer
// waiting, the second shared lock waits for the writer, which waits for the first: a
// deadlock (tests/check_concurrency.cpp hangs on exactly that mutation). Batch calls pin once
// and lend the version to their worker threads instead.
#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace dispatch {

enum class Publication : std::uint8_t { kLock, kSnapshot };

struct WriteTiming {
  std::uint64_t version = 0;
  double wait_seconds = 0;     // kLock: waiting for readers to leave
  double apply_seconds = 0;    // changing the value (kSnapshot: the writer's working copy)
  double publish_seconds = 0;  // kSnapshot: copying it into a version and swapping it in
};

template <typename T>
class Publisher {
 public:
  // What a reader holds while it uses one version.
  class Pin {
   public:
    const T& operator*() const { return *value_; }
    const T* operator->() const { return value_; }
    std::uint64_t version() const { return version_; }

   private:
    friend class Publisher;
    std::shared_ptr<const T> snapshot_;
    std::shared_lock<std::shared_mutex> lock_;
    const T* value_ = nullptr;
    std::uint64_t version_ = 0;
  };

  // kLock: readers see `in_place` itself, which only write_in_place() may change.
  // kSnapshot: readers see `first` until the first publish().
  Publisher(Publication mode, const T* in_place, std::shared_ptr<const T> first)
      : mode_(mode), in_place_(in_place), current_(std::move(first)) {
    if (mode_ == Publication::kLock ? in_place_ == nullptr : current_ == nullptr) {
      throw std::invalid_argument("Publisher: nothing to publish");
    }
  }

  Publication mode() const { return mode_; }

  Pin pin() const {
    Pin p;
    if (mode_ == Publication::kLock) {
      p.lock_ = std::shared_lock<std::shared_mutex>(rw_);
      p.value_ = in_place_;
      p.version_ = version_;
    } else {
      std::lock_guard<std::mutex> guard(swap_);
      p.snapshot_ = current_;
      p.value_ = p.snapshot_.get();
      p.version_ = version_;
    }
    return p;
  }

  std::uint64_t version() const {
    if (mode_ == Publication::kLock) {
      std::shared_lock<std::shared_mutex> lock(rw_);
      return version_;
    }
    std::lock_guard<std::mutex> guard(swap_);
    return version_;
  }

  // kLock only: run `change` on the value in place with every reader excluded.
  template <typename Change>
  WriteTiming write_in_place(Change&& change) {
    if (mode_ != Publication::kLock) throw std::logic_error("write_in_place: not kLock");
    WriteTiming out;
    const auto asked = Clock::now();
    std::unique_lock<std::shared_mutex> lock(rw_);
    const auto granted = Clock::now();
    change();
    out.version = ++version_;
    out.wait_seconds = seconds(asked, granted);
    out.apply_seconds = seconds(granted, Clock::now());
    return out;
  }

  // kSnapshot only: make `next` the version new readers pin. Old versions are released
  // here, on the writer's thread, once no reader holds them.
  std::uint64_t publish(std::shared_ptr<const T> next) {
    if (mode_ != Publication::kSnapshot) throw std::logic_error("publish: not kSnapshot");
    std::shared_ptr<const T> previous;
    std::uint64_t v;
    {
      std::lock_guard<std::mutex> guard(swap_);
      previous = std::exchange(current_, std::move(next));
      v = ++version_;
    }
    retired_.push_back(std::move(previous));
    release_retired();
    return v;
  }

  // kSnapshot: frees the retired versions no reader holds any more; returns how many are
  // still pinned. Called by publish(); a writer may also call it when idle.
  std::size_t release_retired() {
    std::size_t kept = 0;
    for (auto& old : retired_) {
      if (old.use_count() > 1) retired_[kept++] = std::move(old);
    }
    retired_.resize(kept);
    return kept;
  }

 private:
  using Clock = std::chrono::steady_clock;
  static double seconds(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
  }

  const Publication mode_;
  const T* in_place_;
  mutable std::shared_mutex rw_;  // kLock
  mutable std::mutex swap_;       // kSnapshot: guards current_ and version_ for one copy
  std::shared_ptr<const T> current_;
  std::vector<std::shared_ptr<const T>> retired_;  // writer only
  std::uint64_t version_ = 1;
};

}  // namespace dispatch
