#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include "beam_certificate.hpp"

#ifdef TKDE_TSAN_HOOK
void tkde_after_snapshot_load();
#endif

// All payload words observed by validators use sequentially consistent atomics.
// Keys are internal node ids plus one; zero encodes an unoccupied slot.
struct AuditState {
    inline static thread_local Trace* trace=nullptr;
    struct Slot {
        std::atomic<uint32_t> key{0},layer{0},prune{0},eligibility{0},head{0};
    };
    struct Log {std::atomic<uint32_t> version{0},neighbor{0},next{0};};
    const uint32_t capacity,log_capacity;
    std::unique_ptr<Slot[]> map;
    std::unique_ptr<Log[]> logs;
    uint32_t used=0,log_used=0;
    std::atomic<uint64_t> generation{0};
    void* owner=nullptr;
    void (*upper_changed)(void*,NodeId,int)=nullptr;
    explicit AuditState(size_t n):capacity(n>=1000000?65536:32768),log_capacity(n>=1000000?32768:8192),
        map(new Slot[capacity]),logs(new Log[log_capacity]){}
    uint32_t bucket(NodeId id) const {
        uint32_t x=id; x^=x>>16; x*=0x85ebca6bu; x^=x>>13;
        return x&(capacity-1);
    }
    const Slot* lookup(NodeId id) const {
        auto off=bucket(id);
        for(uint32_t i=0;i<capacity;++i) {
            const Slot& item=map[(off+i)&(capacity-1)];
            auto key=item.key.load();
            if(key==id+1) return &item;
            if(key==0) break;
        }
        return nullptr;
    }
    void reset() {
        if(generation.load()==UINT64_MAX) throw std::overflow_error("log generation exhausted");
        ++generation;
        for(uint32_t i=0;i<capacity;++i) map[i].key.store(0);
        used=log_used=0;
    }
    Slot& claim(NodeId id) {
        if(used*4>=capacity*3) reset();
        auto off=bucket(id);
        for(uint32_t i=0;i<capacity;++i) {
            Slot& item=map[(off+i)&(capacity-1)];
            if(item.key.load()==id+1) return item;
            if(item.key.load()==0) {
                item.layer=0;item.prune=0;item.eligibility=0;item.head=0;
                item.key.store(id+1); ++used; return item;
            }
        }
        throw std::logic_error("sparse map exhausted");
    }
    static void increment(std::atomic<uint32_t>& v) {
        if(v.load()==UINT32_MAX) throw std::overflow_error("version exhausted");
        ++v;
    }
    void scan(NodeId id,float bound) {
        const Slot* s=lookup(id);
        trace->scans.push_back({id,s?s->layer.load():0,s?s->prune.load():0,bound});
    }
    void write(NodeId id,int level,NodeId next,bool rewrite,bool changed) {
        if(level) {if(changed) upper_changed(owner,id,level);return;}
        if(!rewrite && log_used==log_capacity) reset();
        auto& item=claim(id);
        if(changed) increment(item.layer);
        if(rewrite) {increment(item.prune);item.head=0;return;}
        auto& log=logs[log_used];
        log.version=item.layer.load();
        log.neighbor=next;
        log.next=item.head.load();
        item.head=++log_used;
    }
    size_t bytes() const {return capacity*sizeof(Slot)+log_capacity*sizeof(Log);}
};
#include "hnswlib/hnswlib.h"

class BeamIndex {
    using Graph=hnswlib::HierarchicalNSW<float>;
    struct Row {
        // Keys are set exactly once, before published_rows includes this position.
        uint64_t key=0;
        std::atomic<uint32_t> degree{0},neighbors[16]{};
    };
    std::unique_ptr<hnswlib::SpaceInterface<float>> space;
    std::unique_ptr<Graph> graph;
    AuditState audit;
    const size_t dimension,slots;
    size_t row_capacity=0;
    std::unique_ptr<Row[]> upper;
    std::atomic<size_t> published_rows{0},published_nodes{0};
    std::atomic<uint32_t> entry{0},max_level{0};
    std::atomic<uint64_t> seq{0};
    std::atomic<bool> poisoned{false};
#ifndef COMPACT_B1
    // One immutable eligibility range per committed service writer. Readers touch
    // only slots below the published count. Slots are never rewritten.
    struct Range {uint32_t first, count;};
    static constexpr size_t history_capacity=15;
    Range eligibility_history[history_capacity]{};
    std::atomic<size_t> eligibility_count{0};
#endif
    // Protect only native recording/search against insertion. validate never touches this gate.
    std::shared_mutex native_gate;
    inline static std::atomic<uint64_t> owner_counter{0};
    const uint64_t owner=++owner_counter;
    static uint64_t key(NodeId id,int level) {return (uint64_t(id)<<32)|uint32_t(level);}
    Row* find_row(NodeId id,int level,size_t count) const {
        const auto wanted=key(id,level);
        size_t lo=0,hi=count;
        while(lo<hi) {
            auto mid=lo+(hi-lo)/2;
            if(upper[mid].key<wanted) lo=mid+1; else hi=mid;
        }
        return lo<count && upper[lo].key==wanted ? &upper[lo] : nullptr;
    }
    void copy_row(Row& row,NodeId id,int level) {
        auto* data=graph->get_linklist(id,level);
        auto degree=graph->getListCount(data);
        if(degree>16) throw std::logic_error("unexpected upper degree");
        auto* ids=reinterpret_cast<NodeId*>(data+1);
        for(size_t i=0;i<degree;++i) row.neighbors[i].store(ids[i]);
        row.degree=degree;
    }
    void add_rows(NodeId id,size_t& count) {
        for(int level=1;level<=graph->element_levels_[id];++level) {
            if(count>=row_capacity) throw std::length_error("upper shadow capacity exceeded");
            auto& row=upper[count++];
            row.key=key(id,level);copy_row(row,id,level);
        }
    }
    static void update_existing(void* context,NodeId id,int level) {
        auto& idx=*static_cast<BeamIndex*>(context);
        auto* row=idx.find_row(id,level,idx.published_rows.load());
        if(!row) throw std::logic_error("missing upper row");
        idx.copy_row(*row,id,level);
    }
    template<class F> void write(F action) {
        std::unique_lock lock(native_gate);
        if(poisoned.load() || seq.load()>=UINT64_MAX-1) throw std::runtime_error("index unavailable");
        ++seq;
        try {action();} catch(...) {poisoned=true;throw;}
        ++seq;
    }
    float distance(const float* q,NodeId id) const {
        // Native contiguous vector payload and address/stride stay fixed. Writers only
        // initialize previously unpublished ids; they never edit an old vector.
        return graph->fstdistfunc_(q,graph->getDataByInternalId(id),graph->dist_func_param_);
    }
    bool same_entry(const float* q,NodeId expected,size_t count,uint64_t stamp) const {
        auto id=entry.load();
        if(id>=count) return false;
        const size_t nr=published_rows.load();
        auto best=distance(q,id);
        for(unsigned level=max_level.load();level>0;--level) {
            for(size_t hop=0;;++hop) {
                if(hop>=count || seq.load()!=stamp) return false;
                auto* row=find_row(id,level,nr);
                if(!row) return false;
                auto prev=id;
                for(unsigned j=0,degree=row->degree.load();j<degree;++j) {
                    auto nid=row->neighbors[j].load();
                    if(nid>=count) return false;
                    auto d=distance(q,nid);
                    if(d<best) {best=d;id=nid;}
                }
                if(id==prev) break;
            }
        }
        return id==expected;
    }
public:
    BeamIndex(const std::string& path,size_t dim,const std::string& metric,size_t slots,size_t ef)
        :audit(slots),dimension(dim),slots(slots) {
        if(metric=="ip") space=std::make_unique<hnswlib::InnerProductSpace>(dim);
        else if(metric=="l2") space=std::make_unique<hnswlib::L2Space>(dim);
        else throw std::invalid_argument("unsupported metric");
        graph=std::make_unique<Graph>(space.get(),path,false,slots);
        size_t n=graph->cur_element_count.load();
        if(n==0 || n>slots || slots>=UINT32_MAX || graph->num_deleted_.load() || graph->maxM_!=16)
            throw std::invalid_argument("requires nonempty sequential M=16 base and append-only native vectors");
        row_capacity=2*(slots-n)+64;
        for(size_t i=0;i<n;++i) {
            if(graph->getExternalLabel(i)!=i) throw std::invalid_argument("nonsequential labels");
            row_capacity+=graph->element_levels_[i];
        }
        upper.reset(new Row[row_capacity]);
        size_t count=0;
        for(size_t i=0;i<n;++i) add_rows(i,count);
        published_rows=count;published_nodes=n;entry=graph->enterpoint_node_;max_level=graph->maxlevel_;
        audit.owner=this;audit.upper_changed=&update_existing;
        graph->audit=&audit;graph->setEf(ef);
    }
    size_t dim() const {return dimension;}
    size_t version_bytes() const {return sizeof(*this)+row_capacity*sizeof(Row)+audit.bytes();}
    uint64_t log_resets() const {return audit.generation.load();}
    void record(const float* q,size_t k,uint64_t* ids,float* distances,BeamCertificate& cert) {
        std::shared_lock lock(native_gate);
        if(poisoned.load()) throw std::runtime_error("index unavailable");
        cert=BeamCertificate{};
        cert.owner=owner; cert.query.assign(q,q+dimension);cert.log_epoch=log_resets();
        Trace t{{},{},cert,{},{}};
        if(AuditState::trace) throw std::logic_error("nested recording");
        struct Reset {~Reset(){AuditState::trace=nullptr;}} reset;
        AuditState::trace=&t;
        auto heap=graph->searchKnn(q,k);
        if(heap.size()!=k) throw std::runtime_error("incomplete search");
        for(auto j=k;j>0;--j) {ids[j-1]=heap.top().second;distances[j-1]=heap.top().first;heap.pop();}
#ifdef COMPACT_B1
        cert.scans=std::move(t.scans);
        std::sort(t.pushed.begin(),t.pushed.end());
        t.pushed.erase(std::unique(t.pushed.begin(),t.pushed.end()),t.pushed.end());
        cert.eligibility.reserve(t.pushed.size());
        for(auto id:t.pushed) {
            auto* slot=audit.lookup(id);
            cert.eligibility.push_back({id,slot?slot->eligibility.load():0});
        }
#else
        cert.packed=compact::encode(cert.e0,eligibility_count.load(),t.scans,std::move(t.pushed));
#endif
    }
    bool validate(const float* q,const BeamCertificate& cert) const {
        const auto stamp=seq.load();
        if(stamp&1 || poisoned.load() || cert.owner!=owner || cert.log_epoch!=log_resets() ||
           cert.query.size()!=dimension || std::memcmp(q,cert.query.data(),dimension*sizeof(float))) return false;
#ifdef TKDE_TSAN_HOOK
        tkde_after_snapshot_load();
#endif
        const size_t count=published_nodes.load();
        if(!same_entry(q,cert.e0,count,stamp)) return false;
        auto check_row = [&](NodeId id,uint32_t version,uint32_t prune,float bound) {
            auto* s=audit.lookup(id);
            if((s?s->prune.load():0)!=prune) return false;
            if((s?s->layer.load():0)==version) return true;
            if(!s || !std::isfinite(bound)) return false;
            uint32_t link=s->head.load();
            for(uint32_t hops=0;link;++hops) {
                if(link>audit.log_capacity || hops>=audit.log_capacity || seq.load()!=stamp) return false;
                const auto& log=audit.logs[link-1];
                if(log.version.load()<=version) break;
                auto neighbor=log.neighbor.load();
                if(neighbor>=count || !(distance(q,neighbor)>=bound)) return false;
                link=log.next.load();
            }
            return true;
        };
#ifdef COMPACT_B1
        for(const auto& s:cert.scans)
            if(!check_row(s.node,s.version,s.prune,s.bound)) return false;
        for(auto dep:cert.eligibility) {
            auto* s=audit.lookup(dep.node);
            if((s?s->eligibility.load():0)!=dep.version) return false;
        }
#else
        if(!compact::check_rows(cert.packed,compact::BoundRule::upper_bin,check_row)) return false;
        const bool ok=compact::check_eligibility(cert.packed,[&](uint64_t start,auto visit) {
            const size_t end=eligibility_count.load();
            if(start>end) return false;
            for(size_t i=start;i<end;++i) {
                auto range=eligibility_history[i];
                for(uint32_t j=0;j<range.count;++j) if(!visit(range.first+j)) return false;
            }
            return true;
        });
        if(!ok) return false;
#endif
        return seq.load()==stamp;
    }
    void append(const float* data,const uint64_t* ids,size_t n) {
        write([&]{
            size_t base=published_nodes.load();
            if(n>slots-base) throw std::length_error("capacity exceeded");
            for(size_t i=0;i<n;++i) if(ids[i]!=base+i) throw std::invalid_argument("nonsequential append");
            for(size_t i=0;i<n;++i) {
                graph->addPoint(data+i*dimension,ids[i]);
                auto rows=published_rows.load();
                add_rows(base+i,rows);
                published_rows=rows;
            }
            published_nodes=base+n;entry=graph->enterpoint_node_;max_level=graph->maxlevel_;
        });
    }
    void touch_eligibility(size_t first,size_t n) {
        write([&]{
            size_t count=published_nodes.load();
            if(first>count || n>count-first) throw std::out_of_range("eligibility range");
#ifdef COMPACT_B1
            for(size_t i=0;i<n;++i) AuditState::increment(audit.claim(first+i).eligibility);
#else
            const size_t next=eligibility_count.load();
            if(next==history_capacity) throw std::length_error("eligibility transaction history exhausted");
            eligibility_history[next]={uint32_t(first),uint32_t(n)};
            eligibility_count=next+1;
#endif
        });
    }
};
