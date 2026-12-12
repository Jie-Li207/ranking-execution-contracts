# Header diff audit

- original: `original/hnswalg.h` SHA-256 `0fb2c1b1d3aae1ea959b536f96844f3f3ae6a2f32ce063f2c31f93d84a7e5c32` (1412 lines)
- instrumented: `r2_coverage_adapter/hnswalg.h` SHA-256 `d75d3f241a2093ffce637bd5bd0c01f565df20d1bba007158db4f9d1bc3dd12f` (1429 lines)
- hunks: 9; lines removed: 5; lines added: 22
- removed lines that do NOT reappear among added lines: **0** (pure code motion plus insertions)
- added lines that reappear from removed lines (moved): 4
- added lines that are new (hooks), for human review: 16

## New (hook) lines in the instrumented copy

- L24: `AuditState* audit = nullptr;`
- L325: `if (audit && audit->trace) audit->trace->entry(ep_id);`
- L364: `if (audit && audit->trace) audit->scan(current_node_id, top_candidates.size() < ef ? std::numeric_limits<float>::infinity() : lowerBound);`
- L391: `if (audit && audit->trace) audit->trace->evaluated.push_back(candidate_id);`
- L590: `std::vector<tableint> previous;`
- L591: `if (audit && sz_link_list_other >= Mcurmax) previous.assign(data,data+sz_link_list_other);`
- L631: `}`
- L632: `if (audit) {`
- L633: `bool rewrite = sz_link_list_other >= Mcurmax;`
- L634: `bool changed = !rewrite || previous.size() != getListCount(ll_other) || !std::equal(previous.begin(),previous.end(),data);`
- L635: `audit->write(selectedNeighbors[idx], level, cur_c, rewrite, changed);`
- L1281: `tableint replayEntry(const void *query_data) const {`
- L1291: `if (audit && audit->trace) audit->trace->all.push_back(currObj);`
- L1313: `return currObj;`
- L1314: `}`
- L1321: `tableint currObj = replayEntry(query_data);`

## Hunks

- insert: original L24-23 (0 lines) -> instrumented L24-24 (1 lines)
- insert: original L324-323 (0 lines) -> instrumented L325-325 (1 lines)
- insert: original L362-361 (0 lines) -> instrumented L364-364 (1 lines)
- insert: original L388-387 (0 lines) -> instrumented L391-391 (1 lines)
- insert: original L586-585 (0 lines) -> instrumented L590-591 (2 lines)
- insert: original L625-624 (0 lines) -> instrumented L631-635 (5 lines)
- replace: original L1270-1274 (5 lines) -> instrumented L1281-1281 (1 lines)
- insert: original L1284-1283 (0 lines) -> instrumented L1291-1291 (1 lines)
- insert: original L1305-1304 (0 lines) -> instrumented L1313-1321 (9 lines)
