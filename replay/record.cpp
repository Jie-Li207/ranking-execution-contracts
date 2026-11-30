// Capture the baseline E15 event ABI. The separately compiled upstream build writes the oracle.
#include "probes.hpp"
#include "native_common.hpp"
#include <filesystem>
#include <iostream>
namespace fs = std::filesystem;

int main(int argc, char** argv) try {
    if (argc != 7 && argc != 8) throw std::runtime_error(
        "record INDEX QUERY_RAW ATTR_RAW DELETE_RAW CONDITION OUT [--emit-all]");
    const bool all = argc == 8 && std::string(argv[7]) == "--emit-all";
    if (argc == 8 && !all) throw std::runtime_error("unknown output flag");
    const std::string condition = argv[5];
    if (condition != "plain" && condition != "delete_1pct" && condition != "attr_lt_5")
        throw std::runtime_error("unknown condition");
    const fs::path out(argv[6]);
    fs::create_directories(out);
    constexpr size_t n = 100000;
    Metric metric(dim);
    Index index(&metric, argv[1], false, n);
    if (index.cur_element_count != n || index.M_ != 16 || index.ef_construction_ != 200 || index.num_deleted_ != 0)
        throw std::runtime_error("unexpected snapshot");
    index.setEf(128);
    if (condition == "delete_1pct")
        for (auto id : read<uint32_t>(argv[4], n/100)) index.markDelete(id);
    auto attrs = read<uint8_t>(argv[3], n);
    Filter filter(attrs, 5);
    auto* active = condition == "attr_lt_5" ? &filter : nullptr;
    const auto bytes = fs::file_size(argv[2]);
    if (!bytes || bytes % sizeof(Vector)) throw std::runtime_error("invalid query file");
    auto queries = read<Vector>(argv[2], bytes/sizeof(Vector));
    std::string oracle_path = (out / (condition + ".oracle")).string();
#ifdef OBSERVE
    Oracle oracle(oracle_path.c_str(), true);
    Conformance probes;
    index.conform = &probes;
    std::ofstream trace(out / (condition + ".events"), std::ios::binary);
    for (size_t i = 0; i < queries.size(); ++i) {
        std::vector<Event> first, second;
        probes.events = &first;
        auto answer = search(index, queries[i], active);
        probes.events = &second;
        auto again = search(index, queries[i], active);
        probes.events = nullptr;
        if (first != second || !(answer == again))
            throw std::runtime_error("repeated native trace differs at query " + std::to_string(i));
        oracle.check(answer);
        if (i == 0 || all) {
            uint32_t count = first.size();
            if (count != first.size()) throw std::runtime_error("event count overflow");
            trace.write(reinterpret_cast<const char*>(&count), sizeof(count));
            trace.write(reinterpret_cast<const char*>(first.data()), count*sizeof(Event));
            if (!trace) throw std::runtime_error("trace write failed");
        }
    }
    if (oracle.stream.peek() != EOF) throw std::runtime_error("extra native oracle bytes");
#else
    Oracle oracle(oracle_path.c_str(), false);
    for (auto& query : queries) oracle.check(search(index, query, active));
    if (!oracle.stream) throw std::runtime_error("oracle write failed");
#endif
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
