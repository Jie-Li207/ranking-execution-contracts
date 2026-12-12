#include "compact.hpp"
#include <fstream>
#include <iostream>
#include <random>

int main() {
    size_t finite16=0, around=0, sampled=0;
    auto check=[](float x) {
        if (!std::isfinite(x)) return;
        auto h=compact::floor_half(x);
        auto lo=compact::from_half(h);
        auto hi=compact::from_half(compact::upward_neighbor(h));
        if (!(lo<=x && x<hi)) throw std::logic_error("wrong floor or upper neighbor");
    };
    for (unsigned b=0;b<65536;++b) {
        float x=compact::from_half(b);
        if (!std::isfinite(x)) continue;
        if (compact::floor_half(x)!=b) throw std::logic_error("half round trip");
        ++finite16;
        for (float v:{std::nextafter(x,-INFINITY),x,std::nextafter(x,INFINITY)}) {check(v);++around;}
    }
    std::mt19937 rng(20261030);
    for (unsigned i=0;i<1000000;++i) {
        uint32_t b=rng();float x;std::memcpy(&x,&b,4);
        if (!std::isfinite(x)) continue;
        check(x);++sampled;
    }
    if (compact::floor_half(INFINITY)!=0x7c00 || compact::floor_half(-INFINITY)!=0xfc00)
        throw std::logic_error("infinity encoding");
    std::cout<<"check,cases,violations\nbinary16_finite_round_trips,"<<finite16<<",0\nfloat32_neighbors,"<<around
             <<",0\nuniform_finite_float32,"<<sampled<<",0\ninfinity_sentinels,2,0\n";
}
