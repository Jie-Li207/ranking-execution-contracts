#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <vector>
#include <limits>
#include <stdexcept>

using Id = uint32_t;
using Version = uint32_t; // Each invocation starts from a fresh namespace, at most 4096 mutations.
struct Scan { Id node; Version version, prune; float bound; };
struct Dependency { Id node; Version version; };
struct Cert {
    Id e0=0, global=0; int level=0;
    std::vector<Id> all, evaluated; // Scratch, released after packing.
    std::vector<Dependency> flat, eligibility;
    std::vector<Scan> scans;
    void entry(Id node) { e0=node; evaluated.push_back(node); }
};
struct AuditState {
    Cert* trace=nullptr; // Per-instance, single-threaded measurement runner.
    std::vector<Version> flat, layer, prune, eligibility;
    using LogEntry=std::pair<Version,Id>;
    std::vector<std::vector<LogEntry>> suffix;
    explicit AuditState(size_t n):flat(n),layer(n),prune(n),eligibility(n),suffix(n){}
    void scan(Id node,float bound) {
        trace->all.push_back(node);
        trace->scans.push_back({node,layer[node],prune[node],bound});
    }
    void write(Id node,int level,Id next,bool rewritten,bool changed) {
        if(changed) ++flat[node];
        if(level) return;
        if(changed) ++layer[node];
        if(rewritten) { ++prune[node]; suffix[node].clear(); }
        else suffix[node].push_back({layer[node],next});
    }
    static void pack(std::vector<Id>& ids,const std::vector<Version>& versions,std::vector<Dependency>& dest) {
        std::sort(ids.begin(),ids.end());
        ids.erase(std::unique(ids.begin(),ids.end()),ids.end());
        dest.reserve(ids.size());
        for(auto id:ids) dest.push_back({id,versions[id]});
        std::vector<Id>().swap(ids);
    }
    void finish(Cert& c) {
        pack(c.all,flat,c.flat); pack(c.evaluated,eligibility,c.eligibility);
    }
    size_t beamSharedBytes() const {
        size_t bytes=(layer.capacity()+prune.capacity()+eligibility.capacity())*sizeof(Version)
            +suffix.capacity()*sizeof(suffix[0]);
        for(const auto& log:suffix) bytes+=log.capacity()*sizeof(LogEntry);
        return bytes;
    }
};
inline bool matches(const std::vector<Dependency>& deps,const std::vector<Version>& versions) {
    for(auto d:deps) if(versions[d.node]!=d.version) return false;
    return true;
}
