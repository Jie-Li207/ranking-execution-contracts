#include "native_common.hpp"
#include "compact.hpp"
#include <numeric>

// A development regression fixture, not a benchmark query or benchmark result.
// All edges are built/updated by hnswlib. No graph or header editing occurs.
constexpr unsigned nbase = 1024;
Vector point(std::mt19937& rng, bool added) {
    Vector x{};
    float norm = 0;
    for (size_t d = 1; d < x.size(); ++d) {
        const auto r = int(rng() & 0xffff) - 32768;
        x[d] = float(r) / 32768.0f;
        norm += x[d] * x[d];
    }
    x[0] = added ? .12485f : .12467f + float(rng() & 255) * 1.0e-7f;
    float s = std::sqrt((1.0f - x[0]*x[0]) / norm);
    for (size_t d=1; d<x.size(); ++d) x[d] *= s;
    return x;
}
void answer(const char* label, const Answer& a) {
    for (int i=0; i<10; ++i) {
        uint32_t bits;
        std::memcpy(&bits,&a.distances[i],4);
        std::cout<<label<<','<<i<<','<<a.ids[i]<<','<<std::setprecision(12)<<a.distances[i]<<','<<bits<<'\n';
    }
}
int main(int argc,char** argv) {
    if (argc!=4) throw std::invalid_argument("usage: BINARY BASE_PATH build|search|native SEED");
    Metric space(dim);
    std::string mode=argv[2];
    if (mode=="build") {
        Index g(&space,nbase+1,16,200,20261030);
        std::mt19937 gen(20261030);
        for (Id i=0;i<nbase;++i) { auto x=point(gen,false); g.addPoint(x.data(),i); }
        g.saveIndex(argv[1]);
        return 0;
    }
    const int trial=std::stoi(argv[3]);
    for (int seed=trial; seed<(mode=="search"?1024:trial+1); ++seed) {
        Index g(&space,argv[1],false,nbase+1);
        g.setEf(128);
        Vector q{}; q[0]=1;
        std::mt19937 rng(seed);
        auto extra=point(rng,true);
#ifdef OBSERVE
        AuditState a(nbase+1);
        Cert c;
        g.audit=&a; a.trace=&c;
#endif
        auto before=search(g,q,nullptr);
#ifdef OBSERVE
        a.trace=nullptr; a.finish(c);
        std::vector<Id> pushed;
        for (auto d:c.admitted_eligibility) pushed.push_back(d.node);
        auto packed=compact::encode(c.e0,0,c.scans,pushed);
#endif
        g.addPoint(extra.data(),nbase);
        auto after=search(g,q,nullptr);
#ifdef OBSERVE
        if (c.e0!=g.replayEntry(q.data())) continue;
        auto row=[&](Id id, Version version, Version prune,float bound) {
            if (a.prune[id]!=prune) return false;
            if (a.layer[id]==version) return true;
            if (!std::isfinite(bound)) return false;
            for (auto edit:a.suffix[id]) if (edit.first>version) {
                float d=g.fstdistfunc_(q.data(),g.getDataByInternalId(edit.second),g.dist_func_param_);
                if (!(d>=bound)) return false;
            }
            return true;
        };
        auto b0=validateBeam(g,a,c,q);
        bool b1=std::all_of(c.scans.begin(),c.scans.end(),[&](auto s){return row(s.node,s.version,s.prune,s.bound);})
                && matches(c.admitted_eligibility,a.eligibility);
        bool b2=compact::check_rows(packed,compact::BoundRule::literal_floor,row);
        bool b2r=compact::check_rows(packed,compact::BoundRule::upper_bin,row);
        if (!b2 || b1 || (before==after)) continue;
        std::cerr<<"seed="<<seed<<" e0="<<c.e0<<" fresh_e0="<<g.replayEntry(q.data())<<" scanned="<<c.scans.size()<<" A="<<pushed.size()
                 <<" old_eval="<<c.eligibility.size()<<" B0="<<b0<<" B1="<<b1<<" B2="<<b2<<" B2R="<<b2r<<" answer_equal="<<(before==after)<<'\n';
        for (auto s:c.scans) if (a.layer[s.node]!=s.version) {
            std::cerr<<std::setprecision(12)<<"changed_read source="<<s.node<<" prune_was="<<s.prune<<" prune_now="<<a.prune[s.node]
                     <<" tau="<<s.bound<<" floor="<<compact::from_half(compact::floor_half(s.bound))<<" append_distance="
                     <<g.fstdistfunc_(q.data(),g.getDataByInternalId(nbase),g.dist_func_param_)<<'\n';
        }
#endif
        std::cout<<"state,rank,id,distance,distance_bits\n";
        answer("before",before); answer("after",after);
        return 0;
    }
    return 1;
}
