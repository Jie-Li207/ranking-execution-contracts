"""Compare actual service adapters to the untouched native search and Flat masks."""
import argparse
import hashlib
import json
import os
import shlex
import sys
from pathlib import Path

import numpy as np
from policies import FLAT32, GUARDS, make_engine

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "baselines/service"))
from protocol import fbin, load_native
from storage import atomic_json, file_hash


def check(root, variant, policy, phase, qid, answer, native):
    ids, bits = answer[0], answer[1].view(np.uint32)
    if not np.array_equal(ids, native[0]) or not np.array_equal(bits, native[1].view(np.uint32)):
        atomic_json(root/"verification_failed.json",dict(policy=policy, capacity=variant,phase=phase,
            query_id=int(qid),ids=ids.tolist(),bits=bits.tolist(),native_ids=native[0].tolist(),
            native_bits=native[1].view(np.uint32).tolist()))
        raise RuntimeError("Native parity failure")


def run(a):
    import hnswlib, hnsw_observer, tkde_flat, tkde_snapshot, tkde_compact_service, contract_guard_beam, contract_guard_compact
    out = a.out
    out.mkdir(parents=True,exist_ok=True)
    if (out/"verification_failed.json").exists():
        raise RuntimeError("Earlier parity failure")
    order=sorted(range(100000),key=lambda i:hashlib.sha256(str(i).encode()).digest())
    qids=np.array(order[:256] if a.mode=="development" else order[256:2304])
    queries=np.array(fbin(a.queries,100000)[qids])
    extra=fbin(a.gallery,a.n+16)[a.n:a.n+16]
    labels=np.arange(a.n,a.n+16,dtype=np.uint64)
    mods=[hnswlib,hnsw_observer,tkde_flat,tkde_snapshot,tkde_compact_service,contract_guard_beam,contract_guard_compact]
    provenance=dict(inputs={str(p):file_hash(p) for p in (a.queries,a.gallery,a.snapshot)},
        binaries={str(m.__file__):file_hash(m.__file__) for m in mods},mode=a.mode,scale=a.n,
        command=shlex.join([sys.executable,*sys.argv]),git=a.commit,
        original_and_instrumented_headers=json.loads(a.header_provenance.read_text()),
        flat_build=json.loads(a.flat_provenance.read_text()))
    atomic_json(out/"provenance.json",provenance)
    (out/"cmd.txt").write_text(provenance["command"]+"\nGit "+a.commit+"\n")
    capacity=a.n+2000
    native=load_native(a.snapshot,capacity)
    before=native.knn_query(queries,k=10,num_threads=1)
    native.add_items(extra,labels,num_threads=1)
    after=native.knn_query(queries,k=10,num_threads=1)
    del native
    arrays=dict(query_ids=qids,before_ids=before[0],before_bits=before[1].view(np.uint32),
                after_ids=after[0],after_bits=after[1].view(np.uint32))
    rows=[]
    assignments=[("flat8","na")]+[(p,"sized") for p in sorted(FLAT32)]
    assignments += [(p,c) for p in sorted(GUARDS) for c in ("sized","default")]
    for policy,allocation in assignments:
        idx,_=make_engine(a.snapshot,200,"ip",capacity,a.n,16,policy,allocation)
        flat=policy=="flat8" or policy in FLAT32
        entries=[]
        for i,q in enumerate(queries):
            result=idx.query(q,10,True) if flat else idx.record(q,10)
            check(out,allocation,policy,"before",qids[i],result,(before[0][i],before[1][i]))
            entries.append(result)
        idx.append(extra,labels)
        if policy in {"compact","beam"}:
            idx.touch_eligibility(7919%(a.n-256),256)
        accepted=[]
        for i,(q,entry) in enumerate(zip(queries,entries)):
            valid=idx.valid(*entry[2:]) if flat else idx.validate(q,entry[2])
            accepted.append(valid)
            reference=(after[0][i],after[1][i])
            if valid:
                check(out,allocation,policy,"admitted",qids[i],entry,reference)
            fresh=idx.query(q,10,True) if flat else idx.record(q,10)
            check(out,allocation,policy,"fresh_after_append",qids[i],fresh,reference)
        key=policy+"_"+allocation
        arrays[key]=np.array(accepted)
        if policy in FLAT32 and not np.array_equal(arrays[key],arrays["flat8_na"]):
            i=int(np.flatnonzero(arrays[key]!=arrays["flat8_na"])[0])
            atomic_json(out/"verification_failed.json",dict(phase="flat_acceptance_equivalence",
                policy=policy,qid=int(qids[i]),flat8=bool(arrays["flat8_na"][i]),actual=bool(arrays[key][i])))
            raise ValueError("Flat certificate decisions differ")
        rows.append(dict(policy=policy,guard_capacity=allocation,touch=policy in {"compact","beam"},
                         queries=len(qids),before_compared=len(qids),after_admitted=sum(accepted),
                         fresh_after_compared=len(qids),mismatches=0,resets=idx.log_resets() if policy!="flat8" else 0))
        del entries,idx
    from summarize import write
    write(out/"parity.csv",rows)
    np.savez_compressed(out/"parity.npz",**arrays)
    atomic_json(out/"verified.json",dict(mode=a.mode,scale=a.n,queries=len(qids),commit=a.commit,
        hashes={p:file_hash(out/p) for p in ("parity.csv","parity.npz","provenance.json","cmd.txt")}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("gallery","queries","snapshot","out","header-provenance","flat-provenance"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--mode",choices=("development","confirmation"),required=True)
    p.add_argument("--n",type=int,required=True)
    p.add_argument("--commit",required=True)
    run(p.parse_args())
