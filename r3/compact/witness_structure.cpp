// Independent read-back of the saved fixture's actual upstream adjacency arrays.
#define main development_fixture_main
#include "witness.cpp"
#undef main
#include <map>

using Pair = std::pair<Id,int>;
std::map<Pair,std::vector<Id>> old_lists(Index& index) {
    std::map<Pair,std::vector<Id>> result;
    for (Id i=0;i<nbase;++i) for (int level=0;level<=index.element_levels_[i];++level) {
        auto* row=level?index.get_linklist(i,level):index.get_linklist0(i);
        const auto count=index.getListCount(row);
        auto* ids=reinterpret_cast<Id*>(row+1);
        result[{i,level}]=std::vector<Id>(ids,ids+count);
    }
    return result;
}
int main(int argc,char** argv) {
    if (argc!=3) throw std::invalid_argument("snapshot, fixture append seed");
    Metric space(dim); Index index(&space,argv[1],false,nbase+1); index.setEf(128);
    auto before=old_lists(index);
    Vector q{};q[0]=1;
    auto old=search(index,q,nullptr);
    if (!(old==search(index,q,nullptr))) throw std::runtime_error("repeat mismatch before");
    std::mt19937 rng(std::stoul(argv[2]));auto x=point(rng,true);
    index.addPoint(x.data(),nbase);
    auto after=old_lists(index);
    auto fresh=search(index,q,nullptr);
    if (!(fresh==search(index,q,nullptr))) throw std::runtime_error("repeat mismatch after");
    std::cout<<"old_vertex,level,old_len,new_len,old_prefix,tail_only_new_id,prior_full,old_ids,new_ids\n";
    auto ids=[](const std::vector<Id>& v) {
        for (auto u:v) std::cout<<u<<' ';
    };
    for (const auto& [key,prev]:before) {
        const auto& next=after.at(key);
        if (prev==next) continue;
        const bool prefix=prev.size()<=next.size() && std::equal(prev.begin(),prev.end(),next.begin());
        const bool tail=prefix&&std::all_of(next.begin()+prev.size(),next.end(),[](auto u){return u==nbase;});
        const bool prior_full=prev.size()==(key.second?index.maxM_:index.maxM0_);
        if (!tail&&!prior_full) throw std::runtime_error("non-tail change below capacity");
        std::cout<<key.first<<','<<key.second<<','<<prev.size()<<','<<next.size()<<','<<prefix<<','<<tail<<','<<prior_full<<',';
        ids(prev);std::cout<<',';ids(next);std::cout<<'\n';
    }
}
