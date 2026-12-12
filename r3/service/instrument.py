"""Generate recording hooks in a copy of the seven pinned, unmodified headers."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

original, dest = map(Path, sys.argv[1:])
manifest = {
'hnswlib.h':'54403db81f55fd28246114c5c9f683e663a2a55ad64903b56578c73e6db5ad2c',
'hnswalg.h':'0fb2c1b1d3aae1ea959b536f96844f3f3ae6a2f32ce063f2c31f93d84a7e5c32',
'space_l2.h':'c599d024657896412250b4fde1a95e39f8bc55cccd263f36c8948fa35779edf1',
'space_ip.h':'6a89b5275527fe3592a9b02ea4fc50293fdc68cbd9f7c1ec13683581e1ebbaf7',
'bruteforce.h':'da1f179e99d8e5a4c39b5db0c681bccf3c63e797aaa4982620519f8e001cb2c6',
'visited_list_pool.h':'8e5bab8d12b5ef26e3b603b656b8a1acba6738498d1d98f44c9fdb1cb0e25110',
'stop_condition.h':'930da73eead77dff0c8c9f3281c5d12250051c90ef98fcfbab8f5f307bdae8d9'}
dest.mkdir(parents=True,exist_ok=True)
for name, expected in manifest.items():
    src = original/name
    if hashlib.sha256(src.read_bytes()).hexdigest() != expected: raise ValueError(name)
    shutil.copyfile(src,dest/name)
path = dest/'hnswalg.h'
data = path.read_text()
def edit(old,new):
    global data
    if data.count(old) != 1: raise ValueError(old)
    data = data.replace(old,new)
# Use the upstream phase-1 loop itself in both search and replay.
start = data.index('        tableint currObj = enterpoint_node_;', data.index('    searchKnn(const void'))
end = data.index('        std::priority_queue',start)
loop = data[start:end]
data = data[:start] + '        tableint currObj = replayEntry(query_data);\n' + data[end:]
anchor = '    std::priority_queue<std::pair<dist_t, labeltype >>\n    searchKnn('
edit(anchor,'    tableint replayEntry(const void *query_data) const {\n'+loop+'        return currObj;\n    }\n\n'+anchor)
edit('    size_t max_elements_{0};','    size_t max_elements_{0};\n    AuditState* audit = nullptr;')
edit('        dist_t lowerBound;\n        if (bare_bone_search', '        if (audit && audit->trace) audit->trace->entry(ep_id);\n        dist_t lowerBound;\n        if (bare_bone_search')
edit('            tableint current_node_id = current_node_pair.second;','            tableint current_node_id = current_node_pair.second;\n            if (audit && audit->trace) audit->scan(current_node_id, top_candidates.size() < ef ? std::numeric_limits<float>::infinity() : lowerBound);')
edit('                    char *currObj1 = (getDataByInternalId(candidate_id));','                    if (audit && audit->trace) audit->trace->evaluated.push_back(candidate_id);\n                    char *currObj1 = (getDataByInternalId(candidate_id));')
prefix = '    tableint replayEntry(const void *query_data) const {\n'
edit(prefix+loop, prefix+loop.replace('                data =', '                if (audit && audit->trace) audit->trace->all.push_back(currObj);\n                data ='))
edit('            if (!is_cur_c_present) {\n                if', '''            if (!is_cur_c_present) {
                std::vector<tableint> previous;
                if (audit && sz_link_list_other >= Mcurmax) previous.assign(data,data+sz_link_list_other);
                if''')
anchor='                }\n            }\n        }\n\n        return next_closest_entry_point;'
edit(anchor,'''                }
                if (audit) {
                    bool rewrite = sz_link_list_other >= Mcurmax;
                    bool changed = !rewrite || previous.size() != getListCount(ll_other) || !std::equal(previous.begin(),previous.end(),data);
                    audit->write(selectedNeighbors[idx], level, cur_c, rewrite, changed);
                }
            }
        }

        return next_closest_entry_point;''')
push = 'candidate_set.emplace(-dist, candidate_id);'
edit(push, push + '\n                        if (audit && audit->trace) audit->trace->pushed.push_back(candidate_id);')
path.write_text(data)
