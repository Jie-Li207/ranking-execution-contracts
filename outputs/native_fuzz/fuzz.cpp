#include "../native/native_common.hpp"
#include <filesystem>
#include <numeric>

// Run identical seeded mutations against two independent builds. Only the first build
// uses upstream headers and writes oracle rows; only the second can access certificates.
constexpr Id BASE_SIZE=100000;
constexpr Id EXTRA=4096;
constexpr unsigned EPOCHS=256;
constexpr unsigned RNG_SEED=397162;
constexpr std::array<int,3> thresholds{10,5,2};
struct Record {
    Answer cached;
#ifdef OBSERVE
    Cert cert;
#endif
};
int main(int argc,char** argv) {
    if(argc!=4) {
        std::cerr<<"usage: fuzz DATA_DIR ORACLE_FILE OUTPUT_DIR\n";
        return 2;
    }
    namespace fs=std::filesystem;
    const fs::path data(argv[1]),output(argv[3]);
    std::string snapshot=(data/"100000_20261030.index").string();
    hnswlib::InnerProductSpace space(200);
    Index index(&space,snapshot,false,BASE_SIZE+EXTRA);
    index.setEf(128);
    const auto queries=read<Vector>((data/"dev.raw").string(),256);
    const auto extra=read<Vector>((data/"base104096.fbin").string(),EXTRA,8+uint64_t(BASE_SIZE)*sizeof(Vector));
    auto attrs=read<uint8_t>((data/"attr.raw").string(),BASE_SIZE+EXTRA);
    std::vector<bool> deleted(BASE_SIZE+EXTRA,false);
    Id size=BASE_SIZE;
    std::mt19937 rng(RNG_SEED);
    auto draw=[&](unsigned n){return std::uniform_int_distribution<unsigned>(0,n-1)(rng);};
    std::array<std::vector<Record>,3> records;
    for(auto& r:records) r.resize(queries.size());
#ifdef OBSERVE
    AuditState state(BASE_SIZE+EXTRA);
    index.audit=&state;
    Oracle oracle(argv[2],true);
    unsigned total=0;
    std::ofstream counts(output/"epochs.csv"),mutations(output/"mutations.csv");
    counts<<"epoch,attr_lt,recaptured,queries,admitted,rejected,changed,changed_and_rejected,false_admissions,repeat_checks\n";
    mutations<<"epoch,operation,target_id,old_attribute,new_attribute\n";
#else
    Oracle oracle(argv[2],false);
#endif
    for(unsigned epoch=0;epoch<EPOCHS;++epoch) {
        const bool recapture=epoch%4==0;
        if(recapture) {
            for(unsigned k=0;k<thresholds.size();++k) {
                Filter predicate(attrs,thresholds[k]);
                for(unsigned i=0;i<queries.size();++i) {
                    auto& r=records[k][i];
#ifdef OBSERVE
                    r.cert=Cert{};
                    r.cert.global=index.enterpoint_node_;
                    r.cert.level=index.maxlevel_;
                    state.trace=&r.cert;
#endif
                    r.cached=search(index,queries[i],&predicate);
                    oracle.check(r.cached);
#ifdef OBSERVE
                    state.trace=nullptr;
                    state.finish(r.cert);
                    if(r.cert.e0!=index.replayEntry(queries[i].data()))
                        throw std::runtime_error("Phase 1 mismatch on capture");
#endif
                }
            }
        }
        for(unsigned j=0,ops=1+draw(4);j<ops;++j) {
            auto op=draw(3);
            if(op==0) {
                if(size>=BASE_SIZE+EXTRA) throw std::runtime_error("append pool exhausted");
                index.addPoint(extra[size-BASE_SIZE].data(),size);
#ifdef OBSERVE
                mutations<<epoch<<",append,"<<size<<",,"<<int(attrs[size])<<'\n';
#endif
                ++size;
            } else {
                // A quarter of targets come from previous answers to exercise near-result changes.
                Id id;
                if(draw(4)==0) {
                    const auto& group=records[draw(records.size())];
                    id=Id(group[draw(queries.size())].cached.ids[draw(10)]);
                } else id=draw(size);
                if(op==1) {
                    while(deleted[id]) id=draw(size);
                    index.markDelete(id);
                    deleted[id]=true;
#ifdef OBSERVE
                    ++state.eligibility[id];
                    mutations<<epoch<<",markDelete,"<<id<<",,\n";
#endif
                } else {
                    const auto old=attrs[id];
                    attrs[id]=(old+1+draw(9))%10;
#ifdef OBSERVE
                    ++state.eligibility[id];
                    mutations<<epoch<<",attribute,"<<id<<','<<int(old)<<','<<int(attrs[id])<<'\n';
#endif
                }
            }
        }
        for(unsigned k=0;k<thresholds.size();++k) {
            Filter predicate(attrs,thresholds[k]);
#ifdef OBSERVE
            unsigned admitted=0,changed=0,false_admissions=0,repeats=0,changed_and_rejected=0;
#endif
            for(unsigned i=0;i<queries.size();++i) {
                auto& r=records[k][i];
                const auto fresh=search(index,queries[i],&predicate);
                oracle.check(fresh);
                if((i+epoch)%32==0) {
                    auto repeat=search(index,queries[i],&predicate);
                    if(!(repeat==fresh)) throw std::runtime_error("nonrepeatable native answer");
                    oracle.check(repeat);
#ifdef OBSERVE
                    ++repeats;
#endif
                }
#ifdef OBSERVE
                const bool valid=validate(index,state,r.cert,queries[i],false)[2];
                const bool differs=!(fresh==r.cached);
                admitted+=valid;
                changed+=differs;
                changed_and_rejected+=differs && !valid;
                false_admissions+=differs && valid;
                if(false_admissions) throw std::runtime_error("false admission at epoch "+std::to_string(epoch));
#endif
            }
#ifdef OBSERVE
            total+=admitted;
            counts<<epoch<<','<<thresholds[k]<<','<<recapture<<','<<queries.size()<<','
                  <<admitted<<','<<(queries.size()-admitted)<<','<<changed<<','<<changed_and_rejected
                  <<','<<false_admissions<<','<<repeats<<'\n';
#endif
        }
        if(epoch%32==31) std::cerr<<"epoch "<<(epoch+1)<<'/'<<EPOCHS<<"\n";
    }
#ifdef OBSERVE
    if(oracle.stream.peek()!=EOF || total<100000) throw std::runtime_error("incomplete verification");
    if(!counts || !mutations) throw std::runtime_error("failed writing fuzz logs");
    std::cout<<"Beam admissions verified against the upstream oracle: "<<total<<'\n';
#endif
}
