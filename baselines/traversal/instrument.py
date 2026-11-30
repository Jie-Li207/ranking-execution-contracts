"""Add read-only probes to the native adapter. Each exact source anchor is checked."""
import subprocess
import sys
from pathlib import Path

original, dest = map(Path, sys.argv[1:])
adapter = Path(__file__).resolve().parents[2]/"outputs/native/instrument.py"
subprocess.run([sys.executable, str(adapter), str(original), str(dest)], check=True)
header = dest/"hnswalg.h"
source = header.read_text()
def changed(s, old, new, count=1):
    if s.count(old) != count:
        raise ValueError((old,s.count(old),count))
    return s.replace(old,new)
def probe(stmt):
    return "if (conform) conform->" + stmt + ";"
def after(s, anchor, stmt):
    return changed(s,anchor, anchor+"\n            "+probe(stmt))

source = after(source, "if (!is_cur_c_present) {",
               "before(selectedNeighbors[idx],level,data,sz_link_list_other, audit ? audit->prune[selectedNeighbors[idx]] : 0)")
source = after(source, "setListCount(ll_other, indx);","rewrite(selectedNeighbors[idx],level)")
source = changed(source, "AuditState* audit = nullptr;", "AuditState* audit = nullptr;\n    Conformance* conform = nullptr;")

start = source.index("    searchBaseLayerST(")
end = source.index("        return top_candidates;",start)
s = source[start:end]
s = changed(s,"        dist_t lowerBound;", "        "+probe("record(ENTRY,0,ep_id,0)")+"\n        dist_t lowerBound;")
for statement, op, v, value in [
    ("dist_t dist = fstdistfunc_(data_point, ep_data, dist_func_param_);", "DIST", "ep_id", "dist"),
    ("dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);", "DIST", "candidate_id", "dist"),
    ("int *data = (int *) get_linklist0(current_node_id);","READ","current_node_id","0"),
    ("int candidate_id = *(data + j);","NEIGHBOR","candidate_id","0"),
    ("top_candidates.emplace(dist, ep_id);","RESULT_PUSH","ep_id","dist"),
    ("top_candidates.emplace(dist, candidate_id);","RESULT_PUSH","candidate_id","dist"),
    ("candidate_set.emplace(-dist, ep_id);","CAND_PUSH","ep_id","-dist"),
    ("candidate_set.emplace(-lowerBound, ep_id);","CAND_PUSH","ep_id","-lowerBound"),
    ("candidate_set.emplace(-dist, candidate_id);","CAND_PUSH","candidate_id","-dist"),
]:
    s = after(s, statement, f"record({op},0,{v},{value})")
for queue,op in [("candidate_set","CAND_POP"),("top_candidates","RESULT_POP")]:
    statement = queue+".pop();"
    s = changed(s,statement, probe(f"record({op},0,{queue}.top().second,{queue}.top().first)")+"\n            "+statement)
source = source[:start] + s + source[end:]

start = source.index("    tableint replayEntry(")
end = source.index("    searchStopConditionClosest(", start)
s = source[start:end]
s = after(s, "dist_t curdist = fstdistfunc_(query_data, getDataByInternalId(enterpoint_node_), dist_func_param_);",
          "record(DIST,maxlevel_+1,enterpoint_node_,curdist)")
s = after(s,"data = (unsigned int *) get_linklist(currObj, level);","record(READ,level,currObj,0)")
s = after(s,"dist_t d = fstdistfunc_(query_data, getDataByInternalId(cand), dist_func_param_);","record(DIST,level,cand,d)")
s = changed(s, "            top_candidates.pop();", "            "+probe("record(OUTPUT_POP,0,top_candidates.top().second,top_candidates.top().first)")+"\n            top_candidates.pop();",2)
s = after(s,"result.push(std::pair<dist_t, labeltype>(rez.first, getExternalLabel(rez.second)));",
          "record(OUTPUT_PUSH,0,getExternalLabel(rez.second),rez.first)")
source = source[:start]+s+source[end:]
header.write_text(source)
