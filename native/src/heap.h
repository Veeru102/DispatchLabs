// An indexed 4-ary min-heap: every id is in the heap at most once, and its key can be
// changed in place. Dijkstra-style searches need decrease-key; the contraction order needs
// arbitrary key changes, because a node's priority can rise as well as fall.
//
// Ties are broken by nothing but heap position, so the order in which equal keys come out
// depends only on the sequence of operations: the same calls always give the same result.
#pragma once

#include <cassert>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace dispatch {

template <typename Key>
class IndexedHeap {
 public:
  explicit IndexedHeap(std::size_t id_count = 0) : pos_(id_count, kAbsent) {}

  void resize(std::size_t id_count) {
    heap_.clear();
    pos_.assign(id_count, kAbsent);
  }

  bool empty() const { return heap_.empty(); }
  std::size_t size() const { return heap_.size(); }
  bool contains(std::uint32_t id) const { return pos_[id] != kAbsent; }

  Key min_key() const {
    assert(!empty());
    return heap_[0].key;
  }
  std::uint32_t min_id() const {
    assert(!empty());
    return heap_[0].id;
  }
  Key key_of(std::uint32_t id) const { return heap_[pos_[id]].key; }

  void push(std::uint32_t id, Key key) {
    assert(!contains(id));
    pos_[id] = static_cast<std::uint32_t>(heap_.size());
    heap_.push_back({key, id});
    sift_up(heap_.size() - 1);
  }

  // Inserts id, or lowers its key if the new one is smaller. Returns whether anything changed.
  bool push_or_decrease(std::uint32_t id, Key key) {
    if (!contains(id)) {
      push(id, key);
      return true;
    }
    std::size_t i = pos_[id];
    if (!(key < heap_[i].key)) return false;
    heap_[i].key = key;
    sift_up(i);
    return true;
  }

  // Sets the key of an id already in the heap, in either direction.
  void update(std::uint32_t id, Key key) {
    std::size_t i = pos_[id];
    Key old = heap_[i].key;
    heap_[i].key = key;
    if (key < old) {
      sift_up(i);
    } else {
      sift_down(i);
    }
  }

  std::pair<std::uint32_t, Key> pop() {
    assert(!empty());
    Entry top = heap_[0];
    pos_[top.id] = kAbsent;
    Entry last = heap_.back();
    heap_.pop_back();
    if (!heap_.empty()) {
      heap_[0] = last;
      pos_[last.id] = 0;
      sift_down(0);
    }
    return {top.id, top.key};
  }

  // Empties the heap in time proportional to its size, not to the id space.
  void clear() {
    for (const Entry& e : heap_) pos_[e.id] = kAbsent;
    heap_.clear();
  }

  std::size_t memory_bytes() const {
    return heap_.capacity() * sizeof(Entry) + pos_.capacity() * sizeof(std::uint32_t);
  }

 private:
  struct Entry {
    Key key;
    std::uint32_t id;
  };
  static constexpr std::uint32_t kAbsent = std::numeric_limits<std::uint32_t>::max();
  static constexpr std::size_t kArity = 4;

  void sift_up(std::size_t i) {
    Entry moving = heap_[i];
    while (i > 0) {
      std::size_t parent = (i - 1) / kArity;
      if (!(moving.key < heap_[parent].key)) break;
      heap_[i] = heap_[parent];
      pos_[heap_[i].id] = static_cast<std::uint32_t>(i);
      i = parent;
    }
    heap_[i] = moving;
    pos_[moving.id] = static_cast<std::uint32_t>(i);
  }

  void sift_down(std::size_t i) {
    Entry moving = heap_[i];
    const std::size_t n = heap_.size();
    while (true) {
      std::size_t first = kArity * i + 1;
      if (first >= n) break;
      std::size_t last = first + kArity < n ? first + kArity : n;
      std::size_t best = first;
      for (std::size_t c = first + 1; c < last; ++c) {
        if (heap_[c].key < heap_[best].key) best = c;
      }
      if (!(heap_[best].key < moving.key)) break;
      heap_[i] = heap_[best];
      pos_[heap_[i].id] = static_cast<std::uint32_t>(i);
      i = best;
    }
    heap_[i] = moving;
    pos_[moving.id] = static_cast<std::uint32_t>(i);
  }

  std::vector<Entry> heap_;
  std::vector<std::uint32_t> pos_;
};

}  // namespace dispatch
