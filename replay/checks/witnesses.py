"""Check each modeled stop using the pending candidate and result heaps in the real event stream."""
import argparse
import csv
import hashlib
import shlex
import struct
import sys
from pathlib import Path

import numpy as np


def heap_at_stop(trace,push,pop):
    ins=trace[trace[:,0]==push]
    outs=trace[trace[:,0]==pop,2]
    # HNSW marks each bottom vertex once. Admit/reject/removal never inserts the same ID again.
    if len(np.unique(ins[:,2]))!=len(ins) or len(np.unique(outs))!=len(outs) or not np.all(np.isin(outs,ins[:,2])):
        raise ValueError("invalid recorded heap updates")
    return ins[~np.isin(ins[:,2],outs)]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("results",type=Path)
    a=p.parse_args()
    with (a.results/"literal_stop_witnesses.csv").open(encoding="utf-8-sig") as f:rows=list(csv.DictReader(f))
    with (a.results/"query_checks.csv").open(encoding="utf-8-sig") as f:checks=list(csv.DictReader(f))
    previous={}
    summary=[]
    for condition in ("plain","delete_1pct","attr_lt_5"):
        cases={int(r["query_ordinal"]):r for r in rows if r["condition"]==condition}
        queries=[q for q in checks if q["condition"]==condition]
        confirmed=0
        with (a.raw/(condition+".events")).open("rb") as f:
            for q in queries:
                i=int(q["query_ordinal"]);qid=int(q["query_id"])
                n=struct.unpack("<I",f.read(4))[0]
                events=np.frombuffer(f.read(16*n),dtype="<u4").reshape(n,4)
                entry=events[events[:,0]==0,2]
                assert len(entry)==1
                path=events[(events[:,0]==1)&(events[:,1]>0),:3].tobytes()+entry.tobytes()
                assert previous.setdefault(qid,path)==path
                if i not in cases:continue
                w=cases[i]
                offset=int(w["event_offset"])
                prefix=events[:offset]
                assert int(w["query_id"])==qid and int(events[offset,0])==int(w["observed_op"]) in (8,9)
                assert w["expected_op"]=="CAND_POP" and not np.any(events[offset:,0]<8)
                pending=heap_at_stop(prefix,4,5);beam=heap_at_stop(prefix,6,7)
                assert len(pending)>0 and len(beam)==128
                d=-pending[:,3].copy().view("<f4")
                bound=beam[:,3].copy().view("<f4").max()
                nearest=d.min();members=set(map(int,pending[d==nearest,2]))
                assert float(nearest)==float(w["closest_pending"])>float(w["beam_bound"])==float(bound)
                assert members==set(map(int,w["pending_extremum_ids"].split()))
                confirmed+=1
            if f.read(1):raise ValueError("trailing trace")
        assert len(queries)==2048 and confirmed==len(cases)
        summary.append(dict(condition=condition,queries=len(queries),literal_witnesses_checked=confirmed,
                            incorrect_terminal_predicates=0,unexpected_post_stop_events=0,p4_mismatches=0))
    with (a.results/"native_witness_audit.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=summary[0]);w.writeheader();w.writerows(summary)
    with (a.results/"cmd.txt").open("a",encoding="utf8") as f:
        f.write(shlex.join([sys.executable,"-B",*sys.argv])+"\n")
    print(summary)


if __name__=="__main__":main()
