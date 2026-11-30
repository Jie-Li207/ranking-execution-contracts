"""Run registered experiment service grids, verify each request, and stop on any failed gate."""
import argparse
import csv
import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
from policies import GUARDS, capacity
ROOT=Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT/"baselines/service"))
from protocol import configs, fbin, partitions, trace_for
from storage import atomic_json, file_hash, lock_run
from service import verify_cpus
from matched_runner import run
import verify as native_verify

FLATS=["flat8","flat32g","flat32o","flatSg","flatSo"]
POLICIES=["none","global",*FLATS,"beam","compact","compactNT"]
native_verify.EXACT=tuple(POLICIES)


def grid(experiment):
    def pairs(policies, guard_caps):
        return [(p,c) for p in policies for c in
                (guard_caps if p in GUARDS else (("sized",) if p in ("flatSo","flatSg") else ("na",)))]
    if experiment=="E16":
        return [(u,m,pairs(["none","global",*FLATS,*(["beam"] if m==16 else []),"compact","compactNT"],
                           ("default","sized"))) for u,m in ((16,16),(16,64),(64,64),(256,64))]
    if experiment=="E18":
        return [(u,64,pairs(["global","flatSo","compact","compactNT"],("default","sized"))) for u in (64,256)]
    if experiment=="E17":
        return [(u,128,pairs(["none","global","flat32o","flatSo","compact","compactNT"],("sized",))) for u in (1024,4096)]
    return [(u,m,pairs(["none","global","flat8","flat32o","flatSo","compact","compactNT"],("sized",)))
            for u,m in ((16,128),(64,128),(16,64))]


def validated_inputs(paths, audit):
    with audit.open(encoding="utf-8-sig",newline="") as f:
        records=list(csv.DictReader(f))
    valid={r["expected_sha256"] for r in records if r["status"]=="matched"}
    expected={r["path"]:r["expected_sha256"] for r in records if r["status"]=="matched"}
    hashes={}
    for path in paths:
        digest=file_hash(path)
        if str(path) in expected:
            if expected[str(path)]!=digest: raise ValueError("Snapshot/input changed: "+str(path))
        elif digest not in valid:
            raise ValueError("Input has no matching historical seal: "+str(path))
        hashes[str(path)]=digest
    return hashes


def check_masks(raw, per_policy, cell, seed):
    policies=("flat8","flat32g","flatSg")
    if not all(p in per_policy for p in policies): return
    ordered=[per_policy[p] for p in policies]
    if any(r["status"]!="verified" or r["evictions"] for r in ordered): return
    masks=[]
    for r in ordered:
        with np.load(raw/(r["label"]+".npz")) as f:
            masks.append(f["cache_hit"])
    for j in (1,2):
        diff=np.flatnonzero(masks[j]!=masks[0])
        if len(diff) or ordered[j]["admitted_after_update"]!=ordered[0]["admitted_after_update"]:
            atomic_json(raw/"verification_failed.json",dict(phase="H8_equal_no_eviction",
                cell=cell,seed=seed,policies=policies,first_mismatching_steps=diff[:64].tolist(),
                admitted_after_update=[r["admitted_after_update"] for r in ordered],
                files=[r["label"]+".npz" for r in ordered]))
            raise RuntimeError("H8 blocking Flat equivalence failure")


def experiment(a):
    import hnswlib,hnsw_observer,tkde_flat,contract_guard_beam,contract_guard_compact
    import importlib.metadata as md
    if md.version("hnswlib")!="0.8.0" or np.__version__!="1.26.4": raise ValueError("Wrong toolchain")
    if a.mode=="wsl20" and "microsoft" not in os.uname().release.lower(): raise ValueError("Expected WSL2")
    if a.schedules!=20 and not (a.experiment=="E19" and 5<=a.schedules<=20):
        raise ValueError("Incomplete planned schedules")
    a.scale=10000000 if a.experiment=="E19" else 1000000
    a.dataset="t2i"
    a.requests=4096
    a.cpus=[0,1,2]
    a.measurement_class="wsl_paired_"+str(a.schedules) if a.mode=="wsl20" else "physical_linux_paired"
    verify_cpus(a.cpus)
    raw=a.out/"raw"
    raw.mkdir(exist_ok=True,parents=True)
    a.scratch.mkdir(exist_ok=True,parents=True)
    a.oracle_dir.mkdir(exist_ok=True,parents=True)
    run_lock=lock_run(a.out/".run.lock")
    machine_lock=lock_run(a.scratch/"baseline-matched-service.lock")
    failures=list((ROOT/"results").rglob("verification_failed.json"))
    if failures: raise RuntimeError("An unresolved verification failure exists: "+str(failures[0]))
    inputs=validated_inputs((a.snapshot,a.gallery,a.queries,a.db_template),a.input_audit)
    gate=json.loads(a.gate.read_text())
    if gate["mode"]!="confirmation" or gate["queries"]!=2048: raise ValueError("Missing confirmation parity")
    for name,h in gate["hashes"].items():
        if file_hash(a.gate.parent/name)!=h: raise ValueError("Changed gate evidence")
    gate_prov=json.loads((a.gate.parent/"provenance.json").read_text())
    binaries={str(m.__file__):file_hash(m.__file__) for m in (hnswlib,hnsw_observer,tkde_flat,contract_guard_beam,contract_guard_compact)}
    for path,digest in binaries.items():
        if digest not in gate_prov["binaries"].values(): raise ValueError("Binary not covered by parity: "+path)
    official=fbin(a.queries,100000)
    dev,ids=partitions(official)
    a.official_ids=ids
    a.warm_queries=np.array(official[dev[:32]])
    queries=np.array(official[ids])
    a.gallery=fbin(a.gallery,a.scale+15*max(u for u,m,p in grid(a.experiment)))
    extra=a.gallery[a.scale:]
    anchor=configs(ROOT,"E10",1000000)[0][0]
    orders={}
    cells=[]
    for u,m,pairs in grid(a.experiment):
        cfg=dict(anchor,name=f"u{u}_m{m}",update=u,bytes=m*2**20)
        cells.append(cfg)
        for s in range(20261031,20261031+a.schedules):
            order=list(pairs)
            np.random.default_rng(s).shuffle(order)
            orders[f"{cfg['name']}_{s}"]=[list(pair) for pair in order]
    revisions={p.name:file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    cmd=shlex.join([sys.executable,*sys.argv])
    git=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()
    prov=dict(inputs=inputs,binaries=binaries,sources=revisions,policy_order=orders,
        capacities={cfg["name"]:{c:dict(zip(("map_slots","log_entries"),capacity(a.scale,cfg["update"],c)))
                    for c in ("default","sized")} for cfg in cells},core_mask=a.cpus,scale=a.scale,
        touch_eligibility={p:p in ("beam","compact") for p in POLICIES},gate_sha256=file_hash(a.gate),
        headers=gate_prov["original_and_instrumented_headers"],flat_build=gate_prov["flat_build"],
        command=cmd,git_commit=git,mode=a.mode,schedules=a.schedules,requests=a.requests)
    if (a.out/"provenance.json").exists():
        old=json.loads((a.out/"provenance.json").read_text())
        if any(old.get(k)!=v for k,v in prov.items() if k not in ("git_commit","command")):
            raise ValueError("Resume provenance changed")
    else:
        atomic_json(a.out/"provenance.json",prov)
        (a.out/"cmd.txt").write_text(cmd+"\nGit "+git+"\n")
        np.save(a.out/"query_ids.npy",ids)
    receipts={}
    for u in sorted({cfg["update"] for cfg in cells}):
        key=":".join([*inputs.values(),binaries[str(hnswlib.__file__)],str(u),file_hash(Path(native_verify.__file__))])
        ref=a.oracle_dir/("oracle_"+hashlib.sha256(key.encode()).hexdigest()+".npz")
        oracle=native_verify.build_oracle(ref,a.snapshot,a.scale,u,queries,extra,a.requests)
        reference_hash=file_hash(ref)
        for cfg in (c for c in cells if c["update"]==u):
            for s in range(20261031,20261031+a.schedules):
                expected=trace_for(s,cfg,a.requests,len(queries))
                completed={}
                for p,c in orders[f"{cfg['name']}_{s}"]:
                    a.guard_capacity=c
                    a.touch_eligibility=p in ("beam","compact")
                    row=run(a,cfg,s,p,queries,extra,a.snapshot,"ip",200,raw)
                    if row.get("status")!="N/A":
                        row.update(native_verify.verify(raw,row,oracle,None,expected),status="verified")
                    row.update(touch=a.touch_eligibility,guard_capacity=c,oracle_sha256=reference_hash)
                    receipt=raw/(row["label"]+".verified.json")
                    if receipt.exists() and json.loads(receipt.read_text())!=row: raise ValueError("Changed receipt")
                    atomic_json(receipt,row)
                    receipts[receipt.name]=file_hash(receipt)
                    completed[p]=row
                    if p in ("flat8","flat32g","flatSg"): check_masks(raw,completed,cfg["name"],s)
                    if a.experiment=="E17" and p in GUARDS and row.get("guard_resets",0):
                        raise RuntimeError("E17 sized reset: preserve this cell and double capacities before rerun")
        del oracle
    atomic_json(a.out/"completed.json",dict(schedules=a.schedules,requests_per_trial=a.requests,receipts=receipts))
    run_lock.close()
    machine_lock.close()


if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("--experiment",choices=("E16","E18","E17","E19"),required=True)
    q.add_argument("--mode",choices=("wsl20","server"),default="wsl20")
    q.add_argument("--schedules",type=int,default=20)
    q.add_argument("--touch-eligibility",choices=("policy",),default="policy",
                   help="Use frozen switches: beam/compact on; compactNT/Flat off.")
    for arg in ("snapshot","gallery","queries","db-template","input-audit","scratch","oracle-dir","out","gate"):
        q.add_argument("--"+arg,type=Path,required=True)
    experiment(q.parse_args())
