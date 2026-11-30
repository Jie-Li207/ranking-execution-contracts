#pragma once
#include "guards.hpp"
#include "hnswlib/hnswlib.h"
#include <fstream>
#include <sstream>
#include <iostream>
#include <iomanip>
#include <string>
#include <cstring>
#include <memory>
#include <random>

#include "metric.hpp"
using Index=hnswlib::HierarchicalNSW<float>;
using Vector=std::array<float,dim>;
struct Answer {
    std::array<uint64_t,10> ids{};
    std::array<float,10> distances{};
    bool operator==(const Answer& o) const {
        return ids==o.ids && !std::memcmp(distances.data(),o.distances.data(),sizeof(distances));
    }
};
struct Filter: hnswlib::BaseFilterFunctor {
    const std::vector<uint8_t>& attributes; int threshold;
    Filter(const std::vector<uint8_t>& a,int t):attributes(a),threshold(t){}
    bool operator()(hnswlib::labeltype id) override {return attributes.at(id)<threshold;}
};
Answer search(Index& index,const Vector& q,Filter* filter) {
    auto heap=index.searchKnn(q.data(),10,filter);
    if(heap.size()!=10) throw std::runtime_error("insufficient results");
    Answer a;
    for(int i=9;i>=0;--i) {
        a.ids[i]=heap.top().second; a.distances[i]=heap.top().first; heap.pop();
    }
    return a;
}
// Byte stream is native little-endian on x86_64; no padding is serialized.
struct Oracle {
    std::fstream stream;
    explicit Oracle(const char* path,bool reading):stream(path,std::ios::binary|(reading?std::ios::in:std::ios::out)) {
        if(!stream) throw std::runtime_error(path);
    }
    void check(const Answer& answer) {
#ifdef OBSERVE
        Answer expected;
        stream.read((char*)expected.ids.data(),sizeof(expected.ids));
        stream.read((char*)expected.distances.data(),sizeof(expected.distances));
        if(!stream || !(answer==expected)) throw std::runtime_error("instrumentation vs upstream mismatch");
#else
        stream.write((const char*)answer.ids.data(),sizeof(answer.ids));
        stream.write((const char*)answer.distances.data(),sizeof(answer.distances));
        if(!stream) throw std::runtime_error("oracle write failed");
#endif
    }
};
#ifdef OBSERVE
bool validateFlat(Index& index,const AuditState& a,const Cert& c) {
    return c.global==index.enterpoint_node_ && c.level==index.maxlevel_ && matches(c.flat,a.flat);
}
bool validateTiered(Index& index,const AuditState& a,const Cert& c,const Vector& q) {
    if(index.replayEntry(q.data())!=c.e0) return false;
    for(auto s:c.scans) if(s.version!=a.layer[s.node]) return false;
    return true;
}
bool validateBeam(Index& index,const AuditState& a,const Cert& c,const Vector& q) {
    if(index.replayEntry(q.data())!=c.e0) return false;
    for(auto s:c.scans) if(s.prune!=a.prune[s.node]) return false;
    for(auto s:c.scans) {
        if(a.layer[s.node]==s.version) continue;
        if(!std::isfinite(s.bound)) return false;
        for(auto edit:a.suffix[s.node]) if(edit.first>s.version) {
            auto distance=index.fstdistfunc_(q.data(),index.getDataByInternalId(edit.second),index.dist_func_param_);
            if(!(distance>=s.bound)) return false;
        }
    }
    return matches(c.eligibility,a.eligibility);
}
std::array<bool,3> validate(Index& index,const AuditState& a,const Cert& c,const Vector& q,bool allow_flat_tier) {
    return {allow_flat_tier && validateFlat(index,a,c),
            allow_flat_tier && validateTiered(index,a,c,q), validateBeam(index,a,c,q)};
}
#endif
template<class T> std::vector<T> read(const std::string& path,size_t count,size_t offset=0) {
    std::ifstream f(path,std::ios::binary); std::vector<T> arr(count);
    f.seekg(offset);
    if(!f.read((char*)arr.data(),count*sizeof(T))) throw std::runtime_error(path+" truncated");
    return arr;
}
