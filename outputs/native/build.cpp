#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include "metric.hpp"

// One build thread; public addPoint generates the original library's random levels.
int main(int argc, char** argv) {
    if (argc != 5) return 2;
    const size_t rows = std::stoul(argv[2]);
    std::ifstream input(argv[1], std::ios::binary);
    uint32_t header[2];
    if (!input.read(reinterpret_cast<char*>(header), 8) || header[0] < rows || header[1] != dim) return 3;
    Metric space(dim);
    hnswlib::HierarchicalNSW<float> index(&space, rows+2000, 16, 200, std::stoul(argv[3]));
    std::vector<float> vector(dim);
    for (size_t i=0; i<rows; ++i) {
        if (!input.read(reinterpret_cast<char*>(vector.data()), sizeof(float)*dim)) return 4;
        index.addPoint(vector.data(), i);
        if ((i+1)%100000 == 0) std::cerr << i+1 << std::endl;
    }
    index.saveIndex(argv[4]);
}
