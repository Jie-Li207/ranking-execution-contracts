#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "beam_certificate.hpp"
struct AuditState {
    inline static thread_local Trace* trace=nullptr;
    struct Edit {NodeId node; std::uint32_t version; NodeId neighbor;};
    std::vector<std::uint32_t> layer, prune, eligibility;
    std::vector<Edit> edits;
    std::uint64_t log_epoch=0;
    explicit AuditState(size_t slots):layer(slots),prune(slots),eligibility(slots) {
        // A fixed pool avoids concurrent allocations and caps retained log space.
        edits.reserve(slots >= 1000000 ? 65536 : 8192);
    }
    static void increment(std::uint32_t& counter) {
        if (counter==UINT32_MAX) throw std::overflow_error("version exhausted");
        ++counter;
    }
    void scan(NodeId id,float bound) {
        trace->cert.scans.push_back({id,layer[id],prune[id],bound});
    }
    auto first(NodeId id) const {
        return std::lower_bound(edits.begin(),edits.end(),id,[](Edit x,NodeId y){return x.node<y;});
    }
    auto after(NodeId id) const {
        return std::upper_bound(edits.begin(),edits.end(),id,[](NodeId x,Edit y){return x<y.node;});
    }
    void write(NodeId id,int level,NodeId next,bool rewrite,bool changed) {
        if(level) return;
        if(changed) increment(layer[id]);
        if(rewrite) {
            increment(prune[id]); edits.erase(first(id),after(id));
        } else {
            if(edits.size()==edits.capacity()) {
                ++log_epoch;
                edits.clear(); // all older certificates conservatively expire
            }
            edits.insert(after(id),{id,layer[id],next});
        }
    }
    size_t payload() const {
        return (layer.capacity()+prune.capacity()+eligibility.capacity())*sizeof(std::uint32_t)
                +edits.capacity()*sizeof(Edit);
    }
};
#include "hnswlib/hnswlib.h"

// All raw index/heap/log fields are protected either by a reader pin or by
// writer exclusion. A writer first closes admission and then drains active pins.
class BeamIndex {
    std::unique_ptr<hnswlib::SpaceInterface<float>> space;
    using Graph = hnswlib::HierarchicalNSW<float>;
    std::unique_ptr<Graph> graph;
    AuditState audit;
    std::atomic<std::uint64_t> seq{0}, readers{0};
    std::atomic<bool> poisoned{false};
    std::mutex writers;
    inline static std::atomic<std::uint64_t> next_owner{1};
    const std::uint64_t owner=next_owner.fetch_add(1);
    size_t dimension;
    class Pin {
        BeamIndex& idx;
        bool active=false;
    public:
        explicit Pin(BeamIndex& i):idx(i){}
        bool take() {
            if(idx.poisoned.load()) throw std::runtime_error("index needs recovery");
            auto s=idx.seq.load();
            if(s&1) return false;
            idx.readers.fetch_add(1);
            if(s==idx.seq.load()) {active=true;return true;}
            idx.readers.fetch_sub(1);
            return false;
        }
        ~Pin(){if(active)idx.readers.fetch_sub(1);}
    };
    template<class Fn> void write(Fn fn) {
        std::lock_guard guard(writers);
        if(poisoned.load()) throw std::runtime_error("index needs recovery");
        seq.fetch_add(1);
        while(readers.load()) std::this_thread::yield();
        try {fn();} catch(...) {poisoned.store(true);throw;}
        seq.fetch_add(1);
    }
public:
    BeamIndex(const std::string& path,size_t dim,const std::string& metric,size_t slots,size_t ef)
        :audit(slots),dimension(dim) {
        if(metric=="ip") space=std::make_unique<hnswlib::InnerProductSpace>(dim);
        else if(metric=="l2") space=std::make_unique<hnswlib::L2Space>(dim);
        else throw std::invalid_argument("unsupported metric");
        graph=std::make_unique<Graph>(space.get(),path,false,slots);
        if(graph->cur_element_count.load()>slots || graph->num_deleted_.load()!=0)
            throw std::invalid_argument("unsupported base snapshot");
        // This service calls touch_eligibility on a contiguous external label range.
        for(size_t i=0;i<graph->cur_element_count.load();++i)
            if(graph->getExternalLabel(i)!=i) throw std::invalid_argument("nonsequential base labels");
        graph->setEf(ef); graph->audit=&audit;
    }
    size_t dim() const {return dimension;}
    size_t version_bytes() const {return sizeof(*this)+audit.payload();}
    std::uint64_t log_resets() {Pin p(*this);while(!p.take())std::this_thread::yield();return audit.log_epoch;}
    void record(const float* q,size_t k,std::uint64_t* ids,float* ds,BeamCertificate& cert) {
        Pin pin(*this); while(!pin.take()) std::this_thread::yield();
        cert.owner=owner; cert.log_epoch=audit.log_epoch; cert.query.assign(q,q+dimension);
        Trace t{ {},cert,{} };
        struct TraceGuard { ~TraceGuard(){AuditState::trace=nullptr;} } reset;
        if(AuditState::trace) throw std::logic_error("nested recording");
        AuditState::trace=&t;
        auto heap=graph->searchKnn(q,k);
        if(heap.size()!=k) throw std::runtime_error("insufficient results");
        for(size_t j=k;j>0;--j) {ids[j-1]=heap.top().second;ds[j-1]=heap.top().first;heap.pop();}
        cert.eligibility.reserve(t.evaluated.size());
        // Each neighbor is marked visited before the native distance evaluation.
        for(auto id:t.evaluated) cert.eligibility.push_back({id,audit.eligibility[id]});
    }
    bool validate(const float* q,const BeamCertificate& c) {
        if(c.owner!=owner || c.query.size()!=dimension ||
           std::memcmp(q,c.query.data(),dimension*sizeof(float))) return false;
        Pin pin(*this);
        if(!pin.take()) return false;
        if(c.log_epoch!=audit.log_epoch || graph->replayEntry(q)!=c.e0) return false;
        for(auto s:c.scans) if(audit.prune[s.node]!=s.prune) return false;
        for(auto s:c.scans) {
            if(audit.layer[s.node]==s.version) continue;
            if(!std::isfinite(s.bound)) return false;
            for(auto it=audit.first(s.node);it!=audit.edits.end() && it->node==s.node;++it)
                if(it->version>s.version) {
                    float d=graph->fstdistfunc_(q,graph->getDataByInternalId(it->neighbor),graph->dist_func_param_);
                    if(!(d>=s.bound)) return false;
                }
        }
        for(auto d:c.eligibility) if(audit.eligibility[d.node]!=d.version) return false;
        return true;
    }
    void append(const float* data,const std::uint64_t* labels,size_t n) {
        write([&]{
            auto base=graph->cur_element_count.load();
            if(n>audit.layer.size()-base) throw std::invalid_argument("capacity exceeded");
            for(size_t i=0;i<n;++i)
                if(labels[i]!=base+i) throw std::invalid_argument("expected consecutive fresh labels");
            for(size_t i=0;i<n;++i) graph->addPoint(data+i*dimension,labels[i]);
        });
    }
    void touch_eligibility(size_t first,size_t n) {
        write([&]{
            auto count=graph->cur_element_count.load();
            if(first>count || n>count-first) throw std::invalid_argument("invalid eligibility range");
            for(size_t i=first;i<first+n;++i) AuditState::increment(audit.eligibility[i]);
        });
    }
};
