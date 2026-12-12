#include "probes.hpp"
#include "native_common.hpp"
#include <filesystem>
#include <stdexcept>
namespace fs = std::filesystem;
using std::string;

struct Gate {
    uint32_t n;
    fs::path out;
    std::ofstream rows;
    Gate(uint32_t scale,fs::path dir,const string& mode):n(scale),out(dir),rows(dir/(mode+"_gate.csv")) {
        rows << "scale,seed,check,condition,events,violations\n";
    }
    void row(const string& check,const string& condition,uint64_t total,uint64_t failed=0) {
        rows << n << ",20261030," << check << ',' << condition << ',' << total << ',' << failed << std::endl;
    }
    [[noreturn]] void fail(const string& check,const string& condition,const string& detail) {
        row(check,condition,1,1);
        std::ofstream(out/"VIOLATION.txt",std::ios_base::app) << check << " " << condition << " " << detail << '\n';
        throw std::runtime_error("E15 conformance violation: "+detail);
    }
};
void expectSnapshot(Index& index,uint32_t n) {
    if(index.cur_element_count!=n || index.M_!=16 || index.ef_construction_!=200 || index.num_deleted_!=0)
        throw std::runtime_error("snapshot shape/parameters unexpected");
    index.setEf(128);
}
using Counter=std::array<uint64_t,OP_COUNT>;
string seq(const std::vector<uint32_t>& a) {
    string s;
    for(auto x:a) { if(!s.empty()) s+=' '; s+=std::to_string(x); }
    return s;
}
template<class T> string ordered(const T& a,bool distances=false) {
    std::ostringstream s;
    for(size_t j=0;j<a.size();++j) {
        if(j) s << ' ';
        if(distances) s << std::hex << std::setw(8) << std::setfill('0') << bits(a[j]);
        else s << a[j];
    }
    return s.str();
}
uint64_t fingerprint(const std::vector<Event>& events) {
    uint64_t hash=14695981039346656037ULL;
    for(const auto& e:events) for(uint32_t word:e) {hash ^= word; hash *= 1099511628211ULL;}
    return hash;
}

// P1 executes twice in the same instrumented state; the reference is a separately compiled executable.
void p1(const fs::path& data,Gate& g,const string& condition) {
    Metric space(dim);
    Index idx(&space,(data/(std::to_string(g.n)+"_20261030.index")).string(),false,g.n);
    expectSnapshot(idx,g.n);
    auto queries=read<Vector>((data/"confirm.raw").string(),2048);
    auto attrs=read<uint8_t>((data/"attr.raw").string(),g.n);
    Filter filter(attrs,5);
    Filter* active=condition=="attr_lt_5" ? &filter : nullptr;
    if(condition=="delete_1pct") {
        auto ids=read<uint32_t>((data/("del"+std::to_string(g.n)+".raw")).string(),g.n/100);
        for(auto id:ids) idx.markDelete(id);
    }
    fs::path oraclePath=g.out/("native_"+condition+".bin");
#ifdef OBSERVE
    Oracle oracle(oraclePath.c_str(),true);
    Conformance probe;
    idx.conform=&probe;
    std::ofstream raw(g.out/("trace_"+condition+".csv"));
    raw << "confirm_idx,query_id,e0,total_events,trace1_hash64,trace2_hash64,matched_raw_events,oracle_equal";
    for(auto name:opNames) raw << ',' << name << "_events";
    raw << ",r0_reads,upper_reads,ordered_ids,distance_bits\n";
    std::ifstream sourceIds(data/"confirm_ids.txt");
    Counter totals{};
    uint64_t r0total=0,upperTotal=0;
    for(size_t i=0;i<queries.size();++i) {
        uint32_t qid; sourceIds>>qid;
        std::vector<Event> a,b;
        probe.events=&a; auto first=search(idx,queries[i],active);
        probe.events=&b; auto second=search(idx,queries[i],active);
        probe.events=nullptr;
        if(i==0) {
            for(auto replay:{std::make_pair(1,&a),std::make_pair(2,&b)}) {
                std::ofstream sample(g.out/("first_trace_"+condition+"_"+std::to_string(replay.first)+".u32"),std::ios::binary);
                sample.write(reinterpret_cast<const char*>(replay.second->data()),replay.second->size()*sizeof(Event));
                if(!sample) throw std::runtime_error("failed to record trace sample");
            }
        }
        if(a!=b || !(first==second)) {
            size_t k=0;
            while(k<a.size() && k<b.size() && a[k]==b[k]) ++k;
            std::ofstream detail(g.out/"trace_mismatch.txt");
            for(const auto* v:{&a,&b}) {
                detail << v->size() << " events; first differing position " << k << '\n';
                if(k<v->size()) for(auto word:v->at(k)) detail<<word<<' ';
                detail<<'\n';
            }
            g.fail("P1_replay",condition,"query id "+std::to_string(qid));
        }
        try { oracle.check(first); }
        catch(const std::runtime_error& e) { g.fail("P1_native_oracle",condition,"query id "+std::to_string(qid)+" "+e.what()); }
        Counter count{};
        uint32_t e0=UINT32_MAX; uint64_t r0=0,upper=0;
        for(auto e:a) { ++count[e[0]]; if(e[0]==ENTRY) e0=e[2]; if(e[0]==READ) ++(e[1]?upper:r0); }
        if(count[ENTRY]!=1 || !r0 || !count[CAND_PUSH] || !count[CAND_POP] || count[OUTPUT_PUSH]!=10)
            throw std::runtime_error("uncovered expected trace events");
        r0total+=r0; upperTotal+=upper;
        raw<<i<<','<<qid<<','<<e0<<','<<a.size()<<','<<std::hex<<fingerprint(a)<<','<<fingerprint(b)<<std::dec<<",1,1";
        for(size_t j=0;j<OP_COUNT;++j){raw<<','<<count[j];totals[j]+=count[j];}
        raw<<','<<r0<<','<<upper<<','<<ordered(first.ids)<<','<<ordered(first.distances,true)<<'\n';
    }
    if(oracle.stream.peek()!=std::char_traits<char>::eof()) throw std::runtime_error("trailing oracle data");
    for(size_t j=0;j<OP_COUNT;++j) g.row("P1_"+string(opNames[j]),condition,totals[j]);
    g.row("P1_R0_order",condition,r0total);
    g.row("P1_upper_reads",condition,upperTotal);
    g.row("P1_trace_pairs",condition,queries.size());
    g.row("P1_ordered_results",condition,queries.size());
    g.row("P1_native_oracle",condition,queries.size());
#else
    Oracle oracle(oraclePath.c_str(),false);
    for(const auto& q:queries) oracle.check(search(idx,q,active));
#endif
}

#ifdef OBSERVE
std::vector<uint32_t> adjacency(Index& idx,uint32_t node,int level) {
    auto p=idx.get_linklist_at_level(node,level);
    return {p+1,p+1+idx.getListCount(p)};
}
struct Shadow {
    std::vector<size_t> offsets;
    std::vector<std::vector<uint32_t>> lists;
    void add(Index& idx,uint32_t node) {
        offsets.push_back(lists.size());
        for(int l=0;l<=idx.element_levels_[node];++l) lists.push_back(adjacency(idx,node,l));
    }
    std::vector<uint32_t>& at(uint32_t node,int level) {return lists.at(offsets.at(node)+level);}
    void reconcile(Index& idx,Gate& g,uint32_t step) {
        for(uint32_t v=0;v<idx.cur_element_count;++v) for(int l=0;l<=idx.element_levels_[v];++l) {
            auto p=idx.get_linklist_at_level(v,l);
            const auto& prior=at(v,l);
            if(idx.getListCount(p)!=prior.size() || !std::equal(prior.begin(),prior.end(),p+1))
                g.fail("P3_uncaptured_write","append_10000","step "+std::to_string(step)+" node "+std::to_string(v)+" level "+std::to_string(l));
        }
    }
};
void insertions(const fs::path& data,const fs::path& base,Gate& g) {
    Metric space(dim);
    Index idx(&space,(data/(std::to_string(g.n)+"_20261030.index")).string(),false,g.n+10000);
    expectSnapshot(idx,g.n);
    auto extra=read<Vector>(base.string(),10000,8+size_t(g.n)*sizeof(Vector));
    Conformance probe;
    AuditState state(g.n+10000);
    idx.conform=&probe; idx.audit=&state;
    Shadow shadow;
    shadow.offsets.reserve(g.n+10000); shadow.lists.reserve((g.n+10000)*1.1);
    for(uint32_t v=0;v<g.n;++v) shadow.add(idx,v);
    std::ofstream raw(g.out/"insertion_writes.csv");
    raw<<"inserted_id,old_vertex,level,classification,prune_before,prune_after,native_l0_prune_before,native_l0_prune_after,before,after\n";
    std::array<uint64_t,3> group{};
    uint64_t reviewed=0;
    for(uint32_t j=0;j<extra.size();++j) {
        uint32_t inserted=g.n+j;
        probe.touched.clear();
        idx.addPoint(extra[j].data(),inserted);
        for(const auto& [key,pre]:probe.touched) {
            auto [v,l]=key;
            if(v>=inserted || pre.list!=shadow.at(v,l)) g.fail("P3_uncaptured_write","append_10000","invalid before image at "+std::to_string(v));
            auto post=adjacency(idx,v,l); auto version=probe.prune.at(key);
            uint32_t native=state.prune.at(v);
            if(l==0 && version-pre.version!=native-pre.layer0version)
                g.fail("P3_prune_counter","append_10000","native/observed disagreement at "+std::to_string(v));
            string classification;
            if(pre.list==post) {classification="unchanged";++group[2];}
            else if(version==pre.version+1) {classification="B";++group[1];}
            else if(version==pre.version && pre.list.size()<post.size()
                 && std::equal(pre.list.begin(),pre.list.end(),post.begin())
                 && std::all_of(post.begin()+pre.list.size(),post.end(),[&](auto id){return id==inserted;}))
                {classification="A";++group[0];}
            else classification="violation";
            raw<<inserted<<','<<v<<','<<l<<','<<classification<<','<<pre.version<<','<<version<<',';
            if(!l) raw<<pre.layer0version;
            raw<<','; if(!l) raw<<native;
            raw<<','<<seq(pre.list)<<','<<seq(post)<<'\n';
            if(classification=="violation") g.fail("P3_adjacency","append_10000","inserted "+std::to_string(inserted)+" node "+std::to_string(v));
            shadow.at(v,l)=std::move(post);
        }
        shadow.add(idx,inserted);
        if((j+1)%1000==0) { shadow.reconcile(idx,g,j+1); reviewed+=shadow.lists.size(); raw.flush(); }
    }
    g.row("P3_a_prefix","append_10000",group[0]);
    g.row("P3_b_prune_rewrite","append_10000",group[1]);
    g.row("P3_unchanged_writes","append_10000",group[2]);
    g.row("P3_changed_old_lists","append_10000",group[0]+group[1]);
    g.row("P3_reconciled_shadow_lists","append_10000",reviewed);
    g.row("P3_insertions","append_10000",extra.size());
}
void markdelete(const fs::path& data,Gate& g) {
    Metric space(dim);
    Index idx(&space,(data/(std::to_string(g.n)+"_20261030.index")).string(),false,g.n);
    expectSnapshot(idx,g.n);
    auto ids=read<uint32_t>((data/("del"+std::to_string(g.n)+".raw")).string(),g.n/100);
    // Raw allocation including count/header, unused neighbor capacity, and all upper layers.
    std::vector<uint8_t> image;
    std::vector<size_t> starts;
    for(uint32_t v=0;v<g.n;++v) {
        starts.push_back(image.size());
        for(int l=0;l<=idx.element_levels_[v];++l) {
            auto p=reinterpret_cast<uint8_t*>(idx.get_linklist_at_level(v,l));
            auto len=4+4*(l?idx.maxM_:idx.maxM0_);
            image.insert(image.end(),p,p+len);
        }
    }
    std::ofstream raw(g.out/"mark_delete.csv");
    raw<<"external_id,internal_id,level0_header_before,level0_header_after,expected_xor_mask,unchanged_neighbor_capacity_bytes\n";
    size_t totalLists=0,neighborBytes=0;
    for(auto id:ids) {
        auto v=idx.label_lookup_.at(id);
        auto offset=starts.at(v); auto h0=*idx.get_linklist0(v);
        idx.markDelete(id);
        auto h1=*idx.get_linklist0(v);
        if((h1^h0)!=(uint32_t(Index::DELETE_MARK)<<16)) g.fail("P3_delete_header","delete_1pct",std::to_string(id));
        image.at(offset+2)|=Index::DELETE_MARK;
        uint32_t checked=0;
        for(int l=0;l<=idx.element_levels_[v];++l) {
            auto len=4+4*(l?idx.maxM_:idx.maxM0_);
            if(std::memcmp(image.data()+offset,idx.get_linklist_at_level(v,l),len))
                g.fail("P3_delete_local_bytes","delete_1pct",std::to_string(id));
            offset+=len; checked+=len-4;
        }
        raw<<id<<','<<v<<','<<h0<<','<<h1<<','<<(uint32_t(Index::DELETE_MARK)<<16)<<','<<checked<<'\n';
    }
    size_t offset=0;
    for(uint32_t v=0;v<g.n;++v) for(int l=0;l<=idx.element_levels_[v];++l) {
        auto len=4+4*(l?idx.maxM_:idx.maxM0_);
        if(std::memcmp(image.data()+offset,idx.get_linklist_at_level(v,l),len)) g.fail("P3_delete_global_bytes","delete_1pct",std::to_string(v));
        ++totalLists; neighborBytes+=len-4; offset+=len;
    }
    g.row("P3_delete_all_lists","delete_1pct",totalLists);
    g.row("P3_delete_neighbor_bytes","delete_1pct",neighborBytes);
    g.row("P3_delete_header_flag_only","delete_1pct",ids.size());
}
#endif
int main(int argc,char** argv) {
    if(argc!=6) return 2;
    fs::path data=argv[1], base=argv[2], out=argv[3]; auto n=std::stoul(argv[4]); string mode=argv[5];
    fs::create_directories(out);
    Gate gate(n,out,mode);
    try {
        if(mode=="native" || mode=="trace") {
            for(const string c:{"plain","delete_1pct","attr_lt_5"}) p1(data,gate,c);
        }
#ifdef OBSERVE
        else if(mode=="insert") insertions(data,base,gate);
        else if(mode=="delete") markdelete(data,gate);
#endif
        else return 2;
    } catch(const std::exception& e) { std::cerr<<e.what()<<std::endl; return 1; }
    return 0;
}
