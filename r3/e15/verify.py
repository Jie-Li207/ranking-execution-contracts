"""Independently re-derive summaries and compare ordered answer bytes with native output."""
import collections
import csv
import gzip
import hashlib
import json
import struct
import sys
from pathlib import Path

out=Path(sys.argv[1])
with (out/"conformance.csv").open() as f:
    rows=list(csv.DictReader(f))
assert rows and all(int(r["violations"])==0 for r in rows)
counts={(int(r["scale"]),r["condition"],r["check"]):int(r["events"]) for r in rows}
assert len(counts)==len(rows)
ops=["e0","read","neighbor","distance","candidate_push","candidate_pop","result_push","result_pop","output_push","output_pop"]
summary={}
for n in [100000,1000000]:
    cell=out/"raw"/str(n)
    for condition in ("plain","delete_1pct","attr_lt_5"):
        ref=(cell/f"native_{condition}.bin").read_bytes()
        assert len(ref)==2048*120
        with (cell/f"trace_{condition}.csv").open() as f:
            traces=list(csv.DictReader(f))
        assert len(traces)==2048 and len({r["query_id"] for r in traces})==2048
        for k,r in enumerate(traces):
            assert int(r["confirm_idx"])==k
            assert r["trace1_hash64"]==r["trace2_hash64"]
            assert r["matched_raw_events"]==r["oracle_equal"]=="1"
            assert int(r["total_events"])==sum(int(r[op+"_events"]) for op in ops)
            first=struct.pack("<10Q",*map(int,r["ordered_ids"].split()))
            second=struct.pack("<10I",*[int(d,16) for d in r["distance_bits"].split()])
            assert first+second==ref[120*k:120*(k+1)]
        for op in ops:
            assert sum(int(r[op+"_events"]) for r in traces)==counts[n,condition,"P1_"+op]
        assert sum(int(r["r0_reads"]) for r in traces)==counts[n,condition,"P1_R0_order"]
        # Sample is a direct serialization of the same full event vector compared for every query.
        sample=(cell/f"first_trace_{condition}_1.u32").read_bytes()
        assert sample==(cell/f"first_trace_{condition}_2.u32").read_bytes()
        assert len(sample)==int(traces[0]["total_events"])*16
        h=14695981039346656037
        for (word,) in struct.iter_unpack("<I",sample):
            h=((h^word)*1099511628211)&((1<<64)-1)
        assert f"{h:x}"==traces[0]["trace1_hash64"]
    c=collections.Counter(); levels=collections.Counter()
    before_versions={}; inserted=set()
    with gzip.open(cell/"insertion_writes.csv.gz","rt",newline="") as f:
        for r in csv.DictReader(f):
            ins,v,l=int(r["inserted_id"]),int(r["old_vertex"]),int(r["level"])
            assert n<=ins<n+10000 and 0<=v<ins and l>=0
            pre=r["before"].split(); post=r["after"].split()
            prev=int(r["prune_before"]); nxt=int(r["prune_after"])
            assert prev==before_versions.get((v,l),0)
            assert nxt-prev in (0,1)
            if l==0:
                assert int(r["native_l0_prune_before"])==prev and int(r["native_l0_prune_after"])==nxt
            before_versions[v,l]=nxt
            if pre==post: kind="unchanged"
            elif nxt==prev+1: kind="B"
            else:
                assert len(pre)<len(post) and post[:len(pre)]==pre and all(x==str(ins) for x in post[len(pre):])
                kind="A"
            assert r["classification"]==kind
            c[kind]+=1; levels[l,kind]+=1; inserted.add(ins)
    assert len(inserted)==10000
    for key,kind in [("P3_a_prefix","A"),("P3_b_prune_rewrite","B"),("P3_unchanged_writes","unchanged")]:
        assert counts[n,"append_10000",key]==c[kind]
    with (cell/"mark_delete.csv").open() as f:
        deletion=list(csv.DictReader(f))
    assert len({r["external_id"] for r in deletion})==n//100
    for r in deletion:
        assert int(r["level0_header_before"])^int(r["level0_header_after"])==int(r["expected_xor_mask"])==65536
    summary[str(n)]={"write_counts":dict(c),"by_level":[{"level":l,"kind":k,"events":num} for (l,k),num in sorted(levels.items())],
                     "confirmation_query_state_pairs":3*2048,"native_ordered_results_checked":3*2048,
                     "soft_deletions":len(deletion),"raw_traces_per_condition_for_first_query":2}
print(json.dumps(summary,indent=2))
