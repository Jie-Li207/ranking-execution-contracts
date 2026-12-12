#include "validation.hpp"
#include <filesystem>
#include <chrono>
#include <numeric>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
using namespace std;
namespace fs=std::filesystem;

int main(int argc,char** argv) {
    if (argc!=13 && argc!=14) throw invalid_argument("INDEX BASE QUERIES ATTR DELETES N SEED MUTATION AMOUNT QUERIES_N SCHEDULES OUT [E13_SELECTED_VARIANT]");
    const fs::path out=argv[12];
    fs::create_directories(out);
    size_t n=stoul(argv[6]), seed=stoul(argv[7]), amount=stoul(argv[9]), nq=stoul(argv[10]);
    const bool e13=argc==14;
    const string selected=e13?argv[13]:"";
    if ((e13 && selected!="B1" && selected!="B2R") || (!e13 && n>=10000000))
        throw invalid_argument("E13 requires its frozen E11 variant");
    int schedules=stoi(argv[11]);
    string mutation=argv[8];
    const bool del=mutation=="soft_delete_permille", filtered=mutation=="filter_append1024_pct";
    if (!del&&!filtered&&mutation!="append") throw invalid_argument("unknown mutation");
    if (!nq || schedules<=0) throw invalid_argument("empty measurement");
    size_t extra_size=filtered?1024:(del?0:amount);
    const size_t capacity=n+max(size_t(n>=10000000?16384:4096),extra_size);
    auto queries=read<Vector>(argv[3],nq);
    auto attrs=read<uint8_t>(argv[4],capacity);
    Metric space(dim);
    Index index(&space,argv[1],false,capacity);
    index.setEf(128);
    Filter filter(attrs,filtered?amount/10:10);
    auto* predicate=(del||filtered)?&filter:nullptr;
    vector<Answer> cached;
    string oracle_path=(out/"oracle.bin").string();
#ifdef OBSERVE
    Oracle oracle(oracle_path.c_str(),true);
    AuditState state(capacity);
    index.audit=&state;
    e11::EligibilityLog log;
    vector<e11::Record> records(nq);
#else
    Oracle oracle(oracle_path.c_str(),false);
#endif
    for (size_t i=0;i<nq;++i) {
#ifdef OBSERVE
        auto& c=records[i].original;
        c.global=index.enterpoint_node_; c.level=index.maxlevel_; state.trace=&c;
#endif
        cached.push_back(search(index,queries[i],predicate));
        oracle.check(cached.back());
#ifdef OBSERVE
        records[i].finish(state,log);
        if (index.replayEntry(queries[i].data())!=c.e0) throw logic_error("entry mismatch");
#endif
    }
    if (del) {
        auto ids=read<Id>(argv[5],n*amount/1000);
        for (Id u:ids) {
            index.markDelete(u);
#ifdef OBSERVE
            // Search recordings use internal IDs; the seeded sample is in external-label space.
            log.notify(state,e13?index.label_lookup_.at(u):u);
#endif
        }
    } else if (e13) {
        int fd=open(argv[2],O_RDONLY);
        struct stat st{};
        if (fd<0 || fstat(fd,&st) || uint64_t(st.st_size)<8+(n+extra_size)*sizeof(Vector))
            throw runtime_error("missing/truncated vector file");
        void* mapped=mmap(nullptr,st.st_size,PROT_READ,MAP_PRIVATE,fd,0);
        close(fd);
        if (mapped==MAP_FAILED) throw runtime_error("could not mmap 10M vectors");
        auto vectors=static_cast<const char*>(mapped)+8+n*sizeof(Vector);
        for (size_t j=0;j<extra_size;++j) index.addPoint(vectors+j*sizeof(Vector),n+j);
        if (munmap(mapped,st.st_size)) throw runtime_error("failed to unmap vectors");
    } else {
        auto extra=read<Vector>(argv[2],extra_size,8+uint64_t(n)*sizeof(Vector));
        for (size_t j=0;j<extra_size;++j) index.addPoint(extra[j].data(),n+j);
    }
#ifdef OBSERVE
    ofstream rows(out/"queries.csv");
    rows<<"query_ordinal,variant,admit,answer_equal,header_bytes,r0_bytes,tau_bytes,eligibility_bytes,cert_bytes,shared_bytes\n";
    const array<string,5> names{"B0","B1","B2R","Flat","Tiered"};
    const int count=e13 && !del && !filtered ? 5:3;
    array<size_t,5> shared{};
    vector<array<bool,5>> expected(nq);
    for (int p=0;p<3;++p) shared[p]=e11::shared(state,log,p);
    shared[3]=state.flat.capacity()*sizeof(Version); shared[4]=state.layer.capacity()*sizeof(Version);
    auto validate=[&](int p, size_t i) {
        if (p==3) return validateFlat(index,state,records[i].original);
        if (p==4) return validateTiered(index,state,records[i].original,queries[i]);
        return e11::validate(p,index,state,log,records[i],queries[i]);
    };
#endif
    for (size_t i=0;i<nq;++i) {
        auto fresh=search(index,queries[i],predicate);
        oracle.check(fresh);
#ifdef OBSERVE
        const bool equal=cached[i]==fresh;
        for (int p=0;p<count;++p) {
            const auto& c=records[i].original;
            auto d=(p==3)?e11::Size{sizeof(c.global)+sizeof(c.level),c.flat.size()*sizeof(Dependency),0,0}:
                   (p==4)?e11::Size{sizeof(c.e0),c.scans.size()*(sizeof(Id)+sizeof(Version)),0,0}:e11::size(records[i],p);
            auto admit=validate(p,i); expected[i][p]=admit;
            rows<<i<<','<<names[p]<<','<<admit<<','<<equal<<','<<d.header<<','<<d.r0<<','<<d.tau<<','<<d.eligibility<<','<<d.total()<<','<<shared[p]<<'\n';
            if (admit&&!equal) { rows.flush(); throw logic_error("false admission at "+to_string(i)+" "+names[p]); }
        }
        if ((expected[i][0]||expected[i][2])&&!expected[i][1]) {rows.flush(); throw logic_error("implication failed at "+to_string(i));}
#endif
    }
#ifdef OBSERVE
    if (oracle.stream.peek()!=EOF) throw logic_error("trailing oracle rows");
    rows.close();
    vector<size_t> order(nq);
    iota(order.begin(),order.end(),0);
    vector<int> measured;
    for (int p=0;p<count;++p) {
        if (e13 && (p==1 || p==2) && names[p]!=selected) continue;
        measured.push_back(p);
    }
    // The extra E11 variant remains an untimed implication check in E13.
    for (int p:measured) for (auto i:order) {
        if (expected[i][p]!=validate(p,i)) throw logic_error("warmup");
    }
    ofstream times(out/"timings.csv");
    times<<"schedule,seed,policy_order,query_ordinal,variant,ns\n";
    for (int s=1;s<=schedules;++s) {
        mt19937 rng(20261030+s);
        vector<int> policies=measured;
        shuffle(policies.begin(),policies.end(),rng);
        iota(order.begin(),order.end(),0);shuffle(order.begin(),order.end(),rng);
        for (size_t po=0;po<policies.size();++po) {
            auto p=policies[po];
            vector<int64_t> ns(nq);
            for (auto i:order) {
                auto start=chrono::steady_clock::now();
                bool admit=validate(p,i);
                ns[i]=chrono::duration_cast<chrono::nanoseconds>(chrono::steady_clock::now()-start).count();
                if (admit!=expected[i][p]) throw logic_error("timed decision changed");
            }
            for (auto i:order) times<<s<<','<<20261030+s<<','<<po<<','<<i<<','<<names[p]<<','<<ns[i]<<'\n';
        }
    }
    if (!times||!rows) throw runtime_error("output write failure");
#endif
}
