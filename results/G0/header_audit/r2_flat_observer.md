# Header diff audit

- original: `original/hnswalg.h` SHA-256 `0fb2c1b1d3aae1ea959b536f96844f3f3ae6a2f32ce063f2c31f93d84a7e5c32` (1412 lines)
- instrumented: `r2_flat_observer/hnswalg.h` SHA-256 `f5cd2b9b394052b8a9a7a6efd4421be060a65e776d5f0ed79896dd1e037a9827` (1423 lines)
- hunks: 5; lines removed: 0; lines added: 11
- removed lines that do NOT reappear among added lines: **0** (pure code motion plus insertions)
- added lines that reappear from removed lines (moved): 0
- added lines that are new (hooks), for human review: 10

## New (hook) lines in the instrumented copy

- L23: `std::vector<uint64_t> observed_versions_;`
- L24: `static std::vector<tableint>*& observed_reads() {`
- L25: `static thread_local std::vector<tableint>* p = nullptr;`
- L26: `return p;`
- L27: `}`
- L493: `if (observed_reads()) observed_reads()->push_back(internal_id);`
- L504: `if (observed_reads()) observed_reads()->push_back(internal_id);`
- L594: `std::vector<tableint> observed_before;`
- L595: `if (!observed_versions_.empty()) observed_before.assign(data, data + sz_link_list_other);`
- L636: `if (!observed_versions_.empty() && (getListCount(ll_other) != observed_before.size() || !std::equal(observed_before.begin(), observed_before.end(), data))) ++observed_versions_[selectedNeighbors[idx]];`

## Hunks

- insert: original L22-21 (0 lines) -> instrumented L22-27 (6 lines)
- insert: original L487-486 (0 lines) -> instrumented L493-493 (1 lines)
- insert: original L497-496 (0 lines) -> instrumented L504-504 (1 lines)
- insert: original L586-585 (0 lines) -> instrumented L594-595 (2 lines)
- insert: original L626-625 (0 lines) -> instrumented L636-636 (1 lines)
