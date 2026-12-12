# Header diff audit

- original: `original/hnswalg.h` SHA-256 `0fb2c1b1d3aae1ea959b536f96844f3f3ae6a2f32ce063f2c31f93d84a7e5c32` (1412 lines)
- instrumented: `r4_flat/hnswalg.h` SHA-256 `60b63fdcd5b0c1838b229a681df3d6f122c9ef2988371deed78668daffd2c74a` (1421 lines)
- hunks: 5; lines removed: 0; lines added: 9
- removed lines that do NOT reappear among added lines: **0** (pure code motion plus insertions)
- added lines that reappear from removed lines (moved): 0
- added lines that are new (hooks), for human review: 9

## New (hook) lines in the instrumented copy

- L24: `flat::Versions* flat_versions_ = nullptr;`
- L25: `static inline thread_local std::vector<tableint>* flat_reads_ = nullptr;`
- L489: `if (flat_reads_) flat_reads_->push_back(internal_id);`
- L500: `if (flat_reads_) flat_reads_->push_back(internal_id);`
- L590: `std::vector<tableint> previous;`
- L591: `if (flat_versions_) previous.assign(data, data + sz_link_list_other);`
- L632: `if (flat_versions_ && (previous.size() != getListCount(ll_other) ||`
- L633: `!std::equal(previous.begin(), previous.end(), data)))`
- L634: `flat_versions_->bump(selectedNeighbors[idx]);`

## Hunks

- insert: original L24-23 (0 lines) -> instrumented L24-25 (2 lines)
- insert: original L487-486 (0 lines) -> instrumented L489-489 (1 lines)
- insert: original L497-496 (0 lines) -> instrumented L500-500 (1 lines)
- insert: original L586-585 (0 lines) -> instrumented L590-591 (2 lines)
- insert: original L626-625 (0 lines) -> instrumented L632-634 (3 lines)
