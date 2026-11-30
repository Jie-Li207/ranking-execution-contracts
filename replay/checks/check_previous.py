"""Cross-check the archived E15 native answers and first raw traces against E20."""
import argparse
import csv
import hashlib
import shlex
import struct
import sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument("previous",type=Path)
    p.add_argument("raw",type=Path)
    p.add_argument("results",type=Path)
    a=p.parse_args()
    rows=[]
    for condition in ("plain","delete_1pct","attr_lt_5"):
        old_answer=(a.previous/("native_"+condition+".bin")).read_bytes()
        new_answer=(a.raw/(condition+".oracle")).read_bytes()
        previous_trace=(a.previous/("first_trace_"+condition+"_1.u32")).read_bytes()
        with (a.raw/(condition+".events")).open("rb") as f:
            events=struct.unpack("<I",f.read(4))[0]
            new_trace=f.read(events*16)
        if len(old_answer)!=2048*120 or old_answer!=new_answer or previous_trace!=new_trace:
            raise RuntimeError("Archived E15 ordered answers or first trace differed: "+condition)
        rows.append(dict(condition=condition,native_queries=len(old_answer)//120,ordered_answer_sha256=hashlib.sha256(new_answer).hexdigest(),
                         first_trace_events=events,first_trace_sha256=hashlib.sha256(new_trace).hexdigest()))
    with (a.results/"baseline_native_comparison.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with (a.results/"cmd.txt").open("a",encoding="utf8") as f:
        f.write(shlex.join([sys.executable,"-B",*sys.argv])+"\n")


if __name__=="__main__":main()
