#pragma once
#include "compact.hpp"
#include "native_common.hpp"

#ifdef OBSERVE
namespace e11 {
struct EligibilityLog {
    std::vector<Id> changes;
    std::vector<uint64_t> del_bits;
    explicit EligibilityLog(size_t cap = 0) : del_bits((cap + 63) / 64, 0ULL) {}
    void init_cap(size_t cap) { del_bits.assign((cap + 63) / 64, 0ULL); }
    size_t epoch() const { return changes.size(); }
    template<class Visitor> bool after(size_t since, Visitor visit) const {
        if (since > changes.size()) return false;
        for (size_t i = since; i < changes.size(); ++i) if (!visit(changes[i])) return false;
        return true;
    }
    void notify(AuditState& state, Id id) {
        ++state.eligibility[id];
        changes.push_back(id);
        if ((id >> 6) < del_bits.size()) del_bits[id >> 6] |= (1ULL << (id & 63));
    }
    size_t bitset_bytes() const { return del_bits.size() * sizeof(uint64_t); }
};
struct Record {
    Cert original;
    compact::Certificate packed;
    void finish(AuditState& state, const EligibilityLog& log) {
        state.trace = nullptr;
        packed = compact::encode(original.e0, log.epoch(), original.scans, original.pushed, &log.del_bits);
        state.finish(original);
    }
};
inline bool row(Index& index, const AuditState& state, const Vector& q, Id id,
                Version layer, Version prune, float bound) {
    if (prune != state.prune[id]) return false;
    if (layer == state.layer[id]) return true;
    if (!std::isfinite(bound)) return false;
    for (const auto& [version, neighbor] : state.suffix[id]) if (version > layer) {
        float d = index.fstdistfunc_(q.data(), index.getDataByInternalId(neighbor), index.dist_func_param_);
        if (!(d >= bound)) return false;
    }
    return true;
}
inline bool validate(int policy, Index& index, const AuditState& state, const EligibilityLog& log,
                     const Record& record, const Vector& q) {
    const auto& c = record.original;
    if (policy == 0) return validateBeam(index, state, c, q);
    if (index.replayEntry(q.data()) != (policy == 1 ? c.e0 : record.packed.e0)) return false;
    auto check = [&](Id node, Version version, Version prune, float tau) {
        return row(index, state, q, node, version, prune, tau);
    };
    if (policy == 1) {
        for (const auto& s : c.scans) if (!check(s.node, s.version, s.prune, s.bound)) return false;
        return matches(c.admitted_eligibility, state.eligibility);
    }
    if (policy == 2) {
        if (!compact::check_rows(record.packed, compact::BoundRule::upper_bin, check)) return false;
        return compact::check_eligibility(record.packed, [&](size_t since, auto visit) {
            return log.after(since, visit);
        });
    }
    if (policy == 3) {
        if (!compact::check_rows(record.packed, compact::BoundRule::upper_bin, check)) return false;
        return compact::check_eligibility_bitset(record.packed, log.epoch(), log.del_bits);
    }
    if (policy == 4) {
        if (!compact::check_rows_bf16(record.packed, check)) return false;
        return compact::check_eligibility_bitset(record.packed, log.epoch(), log.del_bits);
    }
    throw std::invalid_argument("unknown policy");
}
struct Size {
    size_t header = 0, r0 = 0, tau = 0, eligibility = 0;
    size_t total() const { return header + r0 + tau + eligibility; }
};
inline Size size(const Record& r, int policy) {
    if (policy >= 2) {
        const auto& c = r.packed;
        size_t elig = c.candidates.size() + (policy >= 3 ? c.cand_del_bits.size() : 0);
        return {c.header_bytes(), c.r0.size(), 2 * c.thresholds.size(), elig};
    }
    const auto& c = r.original;
    return {sizeof(c.e0), c.scans.size() * (sizeof(Scan) - sizeof(float)), c.scans.size() * sizeof(float),
            sizeof(Dependency) * (policy ? c.admitted_eligibility.size() : c.eligibility.size())};
}
inline size_t shared(const AuditState& s, const EligibilityLog& log, int p) {
    size_t bytes = s.beamSharedBytes();
    if (p == 2) bytes = bytes - s.eligibility.capacity() * sizeof(Version) + sizeof(log) + log.changes.capacity() * sizeof(Id);
    if (p >= 3) bytes = bytes - s.eligibility.capacity() * sizeof(Version) + log.bitset_bytes();
    return bytes;
}
}
#endif
