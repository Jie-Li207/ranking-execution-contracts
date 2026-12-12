#include "native_common.hpp"
#include <chrono>
#include <cstdlib>

struct Case {std::string mutation; int amount; int threshold;};
std::vector<Case> cases={{"append",16,10},{"append",256,10},{"append",1024,10},{"append",4096,10},
    {"soft_delete_permille",1,10},{"soft_delete_permille",10,10},{"filter_append1024_pct",50,5},{"filter_append1024_pct",20,2}};
struct Counters {
    std::array<int,3> admitted{};
    std::array<std::vector<size_t>,3> bytes;
};
double median(std::vector<size_t>& v) {
    std::sort(v.begin(),v.end());
    return (v[(v.size()-1)/2]+v[v.size()/2])*0.5;
}
int main(int argc,char** argv) {
    if(argc!=9) {std::cerr<<"index base.fbin queries.raw attr.raw delete.u32 scale seed oracle\n"; return 2;}
    const int n=std::stoi(argv[6]);
    const size_t capacity=n+4096;
    const int seed=std::stoi(argv[7]);
    auto queries=read<Vector>(argv[3],2048);
    auto extra=read<Vector>(argv[2],4096,8+uint64_t(n)*sizeof(Vector));
    auto attributes=read<uint8_t>(argv[4],capacity);
    auto deleted=read<Id>(argv[5],n/100);
    Metric space(dim);
#ifdef OBSERVE
    Oracle oracle(argv[8],true);
    std::ofstream masks(std::string(argv[8])+".decisions",std::ios::binary);
    if(!masks) throw std::runtime_error("cannot open decision stream");
    std::cout<<"scale,engine,seed,policy,mutation,amount,admitted,total,coverage_pct,false_adm,val_us_median,cert_bytes_median,shared_bytes\n";
#else
    Oracle oracle(argv[8],false);
#endif
    for(auto test:cases) {
        Index index(&space,argv[1],false,capacity);
        index.setEf(128);
        bool del=test.mutation=="soft_delete_permille";
        bool unfiltered=test.mutation=="append";
        Filter filter(attributes,test.threshold);
        // An allow-all functor selects the deletion-aware path even on the pristine index.
        Filter* predicate=unfiltered?nullptr:&filter;
        std::vector<Answer> base;
#ifdef OBSERVE
        AuditState state(capacity); index.audit=&state;
        std::vector<Cert> certs(queries.size());
#endif
        for(size_t i=0;i<queries.size();++i) {
#ifdef OBSERVE
            auto& c=certs[i]; c.global=index.enterpoint_node_; c.level=index.maxlevel_; state.trace=&c;
#endif
            base.push_back(search(index,queries[i],predicate)); oracle.check(base.back());
#ifdef OBSERVE
            state.trace=nullptr; state.finish(c);
            if(c.e0!=index.replayEntry(queries[i].data())) throw std::runtime_error("e0 replay mismatch");
#endif
        }
        if(del) for(int j=0;j<n*test.amount/1000;++j) {
            index.markDelete(deleted.at(j));
#ifdef OBSERVE
            ++state.eligibility[deleted.at(j)];
#endif
        }
        else {
            int add=unfiltered?test.amount:1024;
            for(int j=0;j<add;++j) index.addPoint(extra[j].data(),n+j);
        }
        Counters totals;
        for(size_t i=0;i<queries.size();++i) {
            auto fresh=search(index,queries[i],predicate); oracle.check(fresh);
#ifdef OBSERVE
            auto& c=certs[i];
            auto valid=validate(index,state,c,queries[i],unfiltered);
            // One byte per query. Bits 0/1/2 are Flat/Tiered/Beam respectively.
            masks.put(char(valid[0] | (valid[1]<<1) | (valid[2]<<2)));
            if(!masks) throw std::runtime_error("decision stream write failed");
            for(int p=0;p<3;++p) {
                if(valid[p] && !(fresh==base[i])) throw std::runtime_error("false admission");
                totals.admitted[p]+=valid[p];
            }
            // Logical packed payload excluding the cached answer and container allocator overhead.
            totals.bytes[0].push_back(sizeof(c.global)+sizeof(c.level)+c.flat.size()*sizeof(Dependency));
            totals.bytes[1].push_back(sizeof(c.e0)+c.scans.size()*(sizeof(Id)+sizeof(Version)));
            totals.bytes[2].push_back(sizeof(c.e0)+c.scans.size()*sizeof(Scan)+c.eligibility.size()*sizeof(Dependency));
#endif
        }
#ifdef OBSERVE
        // Timings are opt-in. Enable only on the machine recorded in the run provenance.
        std::array<std::string,3> timing{};
        if(std::getenv("TKDE_MEASURE_VALIDATION")) {
            for(int p=unfiltered?0:2;p<3;++p) {
                auto run=[&](size_t i) {
                    if(p==0) return validateFlat(index,state,certs[i]);
                    if(p==1) return validateTiered(index,state,certs[i],queries[i]);
                    return validateBeam(index,state,certs[i],queries[i]);
                };
                int warm=0, measured=0;
                for(size_t i=0;i<queries.size();++i) warm+=run(i);
                std::vector<size_t> ns;
                ns.reserve(queries.size());
                for(size_t i=0;i<queries.size();++i) {
                    auto start=std::chrono::steady_clock::now();
                    measured+=run(i);
                    ns.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now()-start).count());
                }
                if(warm!=totals.admitted[p]||measured!=warm) throw std::runtime_error("timed guard changed");
                timing[p]=std::to_string(median(ns)/1000.);
            }
        }
        const char* names[]={"Flat","Tiered","Beam-guarded"};
        size_t shared[]={state.flat.capacity()*sizeof(Version),state.layer.capacity()*sizeof(Version),state.beamSharedBytes()};
        for(int p=unfiltered?0:2;p<3;++p)
            std::cout<<n<<",hnswlib,"<<seed<<","<<names[p]<<","<<test.mutation<<","<<test.amount<<","<<totals.admitted[p]<<","<<queries.size()<<","<<std::setprecision(12)<<100.*totals.admitted[p]/queries.size()<<",0,"<<timing[p]<<","<<median(totals.bytes[p])<<","<<shared[p]<<std::endl;
#endif
    }
#ifdef OBSERVE
    if(oracle.stream.peek()!=EOF) throw std::runtime_error("trailing oracle rows");
#endif
}
