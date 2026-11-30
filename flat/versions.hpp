#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>

namespace flat {
using U32 = std::uint32_t;
using U64 = std::uint64_t;
using Atomic32 = std::atomic<U32>;
constexpr U32 empty = std::numeric_limits<U32>::max();
constexpr U32 max_generation = (U32{1} << 24) - 1;
struct Slot {
    Atomic32 key{empty};
    Atomic32 value{0};
};
static_assert(sizeof(Atomic32) == 4 && sizeof(Slot) == 8);
static_assert(Atomic32::is_always_lock_free && std::atomic<U64>::is_always_lock_free);

// One serialized writer; validators may read concurrently. All data touched
// by a validator is atomic or immutable. The owner checks its publication
// sequence before and after scanning a certificate.
class Versions {
    std::size_t capacity_, slots_;
    std::unique_ptr<Atomic32[]> dense_;
    std::unique_ptr<Slot[]> map_;
    std::atomic<U32> generation_{0};

    std::size_t first(U32 node) const {
        return (static_cast<std::size_t>(node * U32{2654435761})) & (slots_ - 1);
    }
    void reset() {
        U32 old = generation_.load();
        if (old == max_generation) throw std::overflow_error("Flat generation exhausted");
        generation_.store(old + 1);
        for (std::size_t i = 0; i < slots_; ++i) {
            map_[i].value.store(0, std::memory_order_relaxed);
            map_[i].key.store(empty);
        }
    }
    static void increment(Atomic32& version) {
        U32 v = version.load(std::memory_order_relaxed);
        if (v == empty) throw std::overflow_error("Flat node version exhausted");
        version.store(v + 1);
    }
public:
    Versions(std::size_t capacity, bool sparse, std::size_t slots)
        : capacity_(capacity), slots_(sparse ? slots : 0) {
        if (!capacity || capacity >= empty) throw std::invalid_argument("Flat node capacity");
        if (sparse) {
            if (!slots || (slots & (slots - 1))) throw std::invalid_argument("Flat map capacity");
            map_ = std::make_unique<Slot[]>(slots_);
        } else {
            dense_ = std::make_unique<Atomic32[]>(capacity_);
            for (std::size_t i = 0; i < capacity_; ++i) dense_[i].store(0, std::memory_order_relaxed);
        }
    }
    std::size_t capacity() const { return capacity_; }
    std::size_t dense_bytes() const { return dense_ ? capacity_ * sizeof(Atomic32) : 0; }
    std::size_t map_bytes() const { return slots_ * sizeof(Slot); }
    U32 generation() const { return generation_.load(); }
    U32 get(U32 node) const {
        if (dense_) return dense_[node].load();
        std::size_t at = first(node);
        for (std::size_t i = 0; i < slots_; ++i, at = (at + 1) & (slots_ - 1)) {
            U32 key = map_[at].key.load();
            if (key == node) return map_[at].value.load();
            if (key == empty) return 0;
        }
        return 0;
    }
    void bump(U32 node) {
        if (node >= capacity_) throw std::out_of_range("Flat write target");
        if (dense_) { increment(dense_[node]); return; }
        std::size_t at = first(node);
        for (std::size_t i = 0; i < slots_; ++i, at = (at + 1) & (slots_ - 1)) {
            U32 key = map_[at].key.load(std::memory_order_relaxed);
            if (key == node) { increment(map_[at].value); return; }
            if (key == empty) {
                map_[at].value.store(1, std::memory_order_relaxed);
                map_[at].key.store(node);
                return;
            }
        }
        reset();
        at = first(node);
        map_[at].value.store(1, std::memory_order_relaxed);
        map_[at].key.store(node);
    }
};
struct Publication {
    std::atomic<U64> sequence{0}, header{0};
    std::atomic<bool> poisoned{false};
};
inline U64 pack_header(U32 entry, int level, U32 generation) {
    if (level < 0 || level > 255 || generation > max_generation)
        throw std::overflow_error("Flat certificate header out of range");
    U32 tag = (generation << 8) | static_cast<U32>(level);
    return U64{entry} | (U64{tag} << 32);
}
}
