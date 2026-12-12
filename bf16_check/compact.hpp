#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace compact {
using Id = uint32_t;
struct Scan { Id node; uint32_t version, prune; float bound; };

inline float from_half(uint16_t h) {
    uint32_t w = uint32_t(h) << 16;
    float v;
    std::memcpy(&v, &w, 4);
    return v;
}
inline uint16_t upward_neighbor(uint16_t h) {
    if (h == 0x7f80) return h;
    if (h == 0x8000) return 1;
    return (h & 0x8000) ? uint16_t(h - 1) : uint16_t(h + 1);
}
inline uint16_t floor_half(float x) {
    if (std::isnan(x)) throw std::invalid_argument("NaN beam bound");
    if (std::isinf(x)) return x > 0 ? 0x7f80 : 0xff80;
    if (x == 0.0f) return 0;
    uint32_t w;
    std::memcpy(&w, &x, 4);
    uint16_t h = uint16_t(w >> 16);
    if ((w & 0x80000000u) && (w & 0xffffu)) ++h;
    return h;
}
inline void put_u32(std::vector<uint8_t>& buf, uint32_t v) {
    while (v >= 128) { buf.push_back((v & 127) | 128); v >>= 7; }
    buf.push_back(static_cast<uint8_t>(v));
}
inline uint32_t get_u32(const std::vector<uint8_t>& buf, size_t& pos) {
    uint32_t v = 0;
    for (int shift = 0; shift <= 28; shift += 7) {
        uint32_t b = buf.at(pos++);
        if (shift == 28 && (b & 0xf0)) throw std::runtime_error("bad varint");
        v |= (b & 127) << shift;
        if (!(b & 128)) return v;
    }
    throw std::runtime_error("bad varint");
}
// Header is the entry id, eligibility epoch, and the three length prefixes.
// Service ownership, query key and log generation are external and must be charged separately.
struct Certificate {
    Id e0 = 0;
    uint64_t epoch = 0;
    std::vector<uint8_t> r0, candidates;
    std::vector<uint16_t> thresholds;
    static constexpr size_t header_bytes() { return 4 + 8 + 3 * 4; }
    size_t bytes() const { return header_bytes() + r0.size() + candidates.size() + 2 * thresholds.size(); }
};
template<class Scans>
Certificate encode(Id e0, uint64_t epoch, const Scans& original, std::vector<Id> pushed) {
    Certificate c;
    c.e0 = e0;
    c.epoch = epoch;
    auto scans = original;
    std::sort(scans.begin(), scans.end(), [](const auto& a,const auto& b) {return a.node < b.node;});
    Id prior = 0;
    for (const auto& s : scans) {
        put_u32(c.r0, s.node - prior); prior = s.node;
        put_u32(c.r0, s.version); put_u32(c.r0, s.prune);
        c.thresholds.push_back(floor_half(s.bound));
    }
    pushed.push_back(e0);
    std::sort(pushed.begin(), pushed.end());
    pushed.erase(std::unique(pushed.begin(), pushed.end()), pushed.end());
    prior = 0;
    for (Id u : pushed) { put_u32(c.candidates, u - prior); prior = u; }
    return c;
}
enum class BoundRule { literal_floor, upper_bin };
template<class CheckRow>
bool check_rows(const Certificate& c, BoundRule rule, CheckRow check_row) {
    Id node = 0;
    size_t p = 0;
    for (uint16_t h : c.thresholds) {
        node += get_u32(c.r0, p);
        const auto version = get_u32(c.r0,p), prune = get_u32(c.r0,p);
        // True +infinity for an unfilled beam must remain rejecting. A
        // finite value rounded to -infinity is rejected conservatively too.
        float tau = from_half(h);
        if (std::isfinite(tau) && rule == BoundRule::upper_bin) tau = from_half(upward_neighbor(h));
        if (!check_row(node, version, prune, tau)) return false;
    }
    return p == c.r0.size();
}
// GetChanged must call the supplied visitor once per node with an eligibility
// change after the recording epoch. It returns false on a hit or expired log.
template<class GetChanged>
bool check_eligibility(const Certificate& c, GetChanged changed) {
    std::vector<Id> ids;
    Id id = 0;
    return changed(c.epoch, [&](Id u) {
        if (ids.empty()) {
            size_t p = 0;
            while (p < c.candidates.size()) { id += get_u32(c.candidates,p); ids.push_back(id); }
        }
        return !std::binary_search(ids.begin(), ids.end(), u);
    });
}
}
