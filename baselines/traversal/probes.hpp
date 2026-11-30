#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <map>
#include <utility>
#include <vector>

enum Op : uint32_t {ENTRY,READ,NEIGHBOR,DIST,CAND_PUSH,CAND_POP,RESULT_PUSH,RESULT_POP,OUTPUT_PUSH,OUTPUT_POP,OP_COUNT};
const char* const opNames[]={"e0","read","neighbor","distance","candidate_push","candidate_pop","result_push","result_pop","output_push","output_pop"};
using Event=std::array<uint32_t,4>;
using Key=std::pair<uint32_t,int>;
uint32_t bits(float f) { uint32_t b; std::memcpy(&b,&f,sizeof b); return b; }
struct Before { std::vector<uint32_t> list; uint32_t version,layer0version; };
struct Conformance {
    std::vector<Event>* events=nullptr;
    std::map<Key,Before> touched;
    std::map<Key,uint32_t> prune;
    void record(Op op,int level,uint32_t id,float f) {
        if(events) events->push_back({op,uint32_t(level),id,bits(f)});
    }
    void before(uint32_t id,int level,const uint32_t* data,size_t n,uint32_t layer0version) {
        Key key{id,level};
        touched.emplace(key,Before{{data,data+n},prune[key],layer0version});
    }
    void rewrite(uint32_t id,int level) { ++prune[{id,level}]; }
};
