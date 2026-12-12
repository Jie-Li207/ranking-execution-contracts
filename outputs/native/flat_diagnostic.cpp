#include "native_common.hpp"
#include <map>
int main(int argc,char** argv) {
    if(argc!=4)return 2;
    auto q=read<Vector>(argv[2],2048); auto add=read<Vector>(argv[3],16,8+100000ULL*sizeof(Vector));
    Metric metric(dim);
    Index index(&metric,argv[1],false,104096);
    index.setEf(128);
    AuditState state(104096);index.audit=&state;
    std::vector<Cert> certs(2048);
    for(size_t i=0;i<q.size();++i) {
        state.trace=&certs[i]; search(index,q[i],nullptr);
        state.trace=nullptr; state.finish(certs[i]);
    }
    for(size_t i=0;i<add.size();++i)index.addPoint(add[i].data(),100000+i);
    std::map<Id,int> counts;
    for(const auto& cert:certs) for(auto d:cert.flat) if(state.flat[d.node]!=d.version)++counts[d.node];
    std::vector<std::pair<int,Id>> sorted;
    for(auto [id,count]:counts)sorted.emplace_back(count,id);
    std::sort(sorted.rbegin(),sorted.rend());
    std::cout<<"node,certificates_reading_changed_node,level,all_version,layer0_version\n";
    for(size_t i=0;i<std::min(size_t(20),sorted.size());++i) {
        auto [count,id]=sorted[i];
        std::cout<<id<<","<<count<<","<<index.element_levels_[id]<<","<<state.flat[id]<<","<<state.layer[id]<<"\n";
    }
}
