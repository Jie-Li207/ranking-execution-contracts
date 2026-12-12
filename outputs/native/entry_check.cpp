#include "metric.hpp"
#include <fstream>
#include <iostream>
#include <vector>
int main(int argc,char** argv) {
    if(argc!=5) return 2;
    const size_t n=std::stoul(argv[3]); unsigned count=std::stoul(argv[4]);
    Metric space(dim); hnswlib::HierarchicalNSW<float> index(&space,argv[1],false,n+4096);
    std::ifstream f(argv[2],std::ios::binary); f.seekg(8+n*dim*sizeof(float));
    std::vector<float> vec(dim);
    auto ep=index.enterpoint_node_;auto level=index.maxlevel_;
    for(size_t j=0;j<count;++j){
        if(!f.read((char*)vec.data(),dim*sizeof(float)))return 3;
        index.addPoint(vec.data(),n+j);
    }
    std::cout<<argv[1]<<","<<count<<","<<ep<<","<<level<<","<<index.enterpoint_node_<<","<<index.maxlevel_<<"\n";
}
