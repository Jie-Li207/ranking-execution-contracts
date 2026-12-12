# Header diff audit

- original: `original/hnswalg.h` SHA-256 `0fb2c1b1d3aae1ea959b536f96844f3f3ae6a2f32ce063f2c31f93d84a7e5c32` (1412 lines)
- instrumented: `r4_guard_compact/hnswalg.h` SHA-256 `f89dab189c9a63477fbf44135a774eaca3839ab88f511e5186e210e9f6d215a0` (1430 lines)
- hunks: 10; lines removed: 5; lines added: 23
- removed lines that do NOT reappear among added lines: **0** (pure code motion plus insertions)
- added lines that reappear from removed lines (moved): 4
- added lines that are new (hooks), for human review: 17

## New (hook) lines in the instrumented copy

- L24: `AuditState* audit = nullptr;`
- L325: `if (audit && audit->trace) audit->trace->entry(ep_id);`
- L364: `if (audit && audit->trace) audit->scan(current_node_id, top_candidates.size() < ef ? std::numeric_limits<float>::infinity() : lowerBound);`
- L391: `if (audit && audit->trace) audit->trace->evaluated.push_back(candidate_id);`
- L404: `if (audit && audit->trace) audit->trace->pushed.push_back(candidate_id);`
- L591: `std::vector<tableint> previous;`
- L592: `if (audit && sz_link_list_other >= Mcurmax) previous.assign(data,data+sz_link_list_other);`
- L632: `}`
- L633: `if (audit) {`
- L634: `bool rewrite = sz_link_list_other >= Mcurmax;`
- L635: `bool changed = !rewrite || previous.size() != getListCount(ll_other) || !std::equal(previous.begin(),previous.end(),data);`
- L636: `audit->write(selectedNeighbors[idx], level, cur_c, rewrite, changed);`
- L1282: `tableint replayEntry(const void *query_data) const {`
- L1292: `if (audit && audit->trace) audit->trace->all.push_back(currObj);`
- L1314: `return currObj;`
- L1315: `}`
- L1322: `tableint currObj = replayEntry(query_data);`

## Hunks

- insert: original L24-23 (0 lines) -> instrumented L24-24 (1 lines)
- insert: original L324-323 (0 lines) -> instrumented L325-325 (1 lines)
- insert: original L362-361 (0 lines) -> instrumented L364-364 (1 lines)
- insert: original L388-387 (0 lines) -> instrumented L391-391 (1 lines)
- insert: original L400-399 (0 lines) -> instrumented L404-404 (1 lines)
- insert: original L586-585 (0 lines) -> instrumented L591-592 (2 lines)
- insert: original L625-624 (0 lines) -> instrumented L632-636 (5 lines)
- replace: original L1270-1274 (5 lines) -> instrumented L1282-1282 (1 lines)
- insert: original L1284-1283 (0 lines) -> instrumented L1292-1292 (1 lines)
- insert: original L1305-1304 (0 lines) -> instrumented L1314-1322 (9 lines)
