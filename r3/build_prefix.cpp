// Single-threaded upstream HNSW build in source order, with resumable graph and RNG state.
#include <hnswlib/hnswlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>

namespace fs=std::filesystem;
using Index=hnswlib::HierarchicalNSW<float>;
int main(int argc,char** argv) {
    if(argc!=6) throw std::runtime_error("BASE INDEX ROWS STRIDE STOP_AFTER; use STOP_AFTER=0 for completion");
    fs::path output=argv[2];
    const size_t n=std::stoull(argv[3]), stride=std::stoull(argv[4]), stop=std::stoull(argv[5]);
    const size_t cap=n+16384, dimension=200;
    const unsigned seed=20261030;
    if (!stride || !n || fs::exists(output)) throw std::runtime_error("invalid build or final output already exists");
    fs::create_directories(output.parent_path());
    int fd=open(argv[1],O_RDONLY);
    struct stat statbuf{};
    if(fd<0 || fstat(fd,&statbuf) || uint64_t(statbuf.st_size)<8+n*dimension*sizeof(float))
        throw std::runtime_error("invalid input prefix");
    const size_t mapped=8+n*dimension*sizeof(float);
    void* region=mmap(nullptr,mapped,PROT_READ,MAP_SHARED,fd,0);
    if(region==MAP_FAILED) throw std::runtime_error("mmap");
    auto *header=static_cast<const uint32_t*>(region);
    if(header[0]<n || header[1]!=dimension) throw std::runtime_error("bad fbin header");
    madvise(region,mapped,MADV_SEQUENTIAL);
    const auto* vectors=reinterpret_cast<const float*>(header+2);
    hnswlib::InnerProductSpace space(dimension);
    std::unique_ptr<Index> idx;
    // Only a state file atomically published after its graph is complete can resume a run.
    fs::path state=output.string()+".state", last;
    size_t first=0;
    if(fs::exists(state)) {
        std::ifstream input(state);
        size_t count, expected_n;
        if(!(input>>expected_n>>count) || expected_n!=n || count>=n) throw std::runtime_error("invalid state");
        last=output.string()+".checkpoint."+std::to_string(count);
        idx=std::make_unique<Index>(&space,last.string(),false,cap);
        if(idx->cur_element_count!=count || !(input>>std::ws>>idx->level_generator_>>std::ws>>idx->update_probability_generator_))
            throw std::runtime_error("invalid RNG or snapshot");
        first=count;
    } else {
        idx=std::make_unique<Index>(&space,cap,16,200,seed);
    }
    std::cout<<"resume "<<first<<" / "<<n<<std::endl;
    const auto start=std::chrono::steady_clock::now();
    for(size_t i=first; i<n; ++i) {
        idx->addPoint(vectors+i*dimension,i);
        const size_t count=i+1;
        if(count%100000==0 || count==n) {
            const double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            std::cout<<"rows "<<count<<" elapsed_since_resume_s "<<elapsed<<std::endl;
        }
        // Limit duplicate snapshot storage on this host to roughly 60% of the final size.
        if(count<n && count%stride==0 && count<=3*n/5) {
            fs::path snapshot=output.string()+".checkpoint."+std::to_string(count);
            idx->saveIndex(snapshot.string());
            if(fs::file_size(snapshot)!=idx->indexFileSize()) throw std::runtime_error("short snapshot");
            fs::path tmp=state.string()+".tmp";
            {
                std::ofstream s(tmp);
                s<<n<<" "<<count<<"\n"<<idx->level_generator_<<"\n"<<idx->update_probability_generator_<<"\n";
                s.close();
                if(!s) throw std::runtime_error("incomplete RNG state");
            }
            fs::rename(tmp,state);
            if(!last.empty()) fs::remove(last);
            last=snapshot;
            if(stop && count>=stop) return 0;
        }
    }
    fs::path partial=output.string()+".partial";
    idx->saveIndex(partial.string());
    if(fs::file_size(partial)!=idx->indexFileSize()) throw std::runtime_error("short final index");
    fs::rename(partial,output);
    if(!last.empty()) {fs::remove(state);fs::remove(last);}
    munmap(region,mapped);close(fd);
}
