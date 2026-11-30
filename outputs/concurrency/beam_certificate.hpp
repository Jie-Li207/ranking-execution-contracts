#pragma once
#include <cstdint>
#include <vector>
using NodeId = std::uint32_t;
struct ServiceScan { NodeId node; std::uint32_t version, prune; float bound; };
struct ServiceDependency { NodeId node; std::uint32_t version; };
struct BeamCertificate {
    std::uint64_t owner=0, log_epoch=0;
    NodeId e0=0;
    std::vector<float> query;
    std::vector<ServiceScan> scans;
    std::vector<ServiceDependency> eligibility;
    size_t bytes() const {
        return sizeof(*this)+query.capacity()*sizeof(float)+scans.capacity()*sizeof(ServiceScan)
                +eligibility.capacity()*sizeof(ServiceDependency);
    }
};
struct Trace {
    struct Discard { void push_back(NodeId) {} } all; // E1 upper-layer Flat hook is unused
    BeamCertificate& cert;
    std::vector<NodeId> evaluated;
    void entry(NodeId id) { cert.e0=id; evaluated.push_back(id); }
};
