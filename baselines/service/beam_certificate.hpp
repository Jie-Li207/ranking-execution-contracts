#pragma once
#include <cstdint>
#include <vector>
#include "../compact/compact.hpp"
using NodeId = std::uint32_t;
struct ServiceScan { NodeId node; std::uint32_t version, prune; float bound; };
struct ServiceDependency { NodeId node; std::uint32_t version; };
struct BeamCertificate {
    std::uint64_t owner=0, log_epoch=0;
    NodeId e0=0;
    std::vector<float> query;
#ifdef COMPACT_B1
    std::vector<ServiceScan> scans;
    std::vector<ServiceDependency> eligibility;
#else
    compact::Certificate packed;
#endif
    size_t bytes() const {
        auto base = sizeof(*this)+query.capacity()*sizeof(float);
#ifdef COMPACT_B1
        return base + scans.capacity()*sizeof(ServiceScan) + eligibility.capacity()*sizeof(ServiceDependency);
#else
        return base + packed.r0.capacity() + 2*packed.thresholds.capacity() + packed.candidates.capacity();
#endif
    }
};
struct Trace {
    struct Discard { void push_back(NodeId) {} } all, evaluated;
    BeamCertificate& cert;
    std::vector<NodeId> pushed;
    std::vector<ServiceScan> scans;
    void entry(NodeId id) { cert.e0=id; pushed.push_back(id); }
};
