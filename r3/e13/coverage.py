"""E13a paired native/oracle execution on a single frozen 10M snapshot."""
import argparse
import collections
import csv
import gzip
import hashlib
import json
import os
import shlex
import shutil
import statistics
import struct
import subprocess
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
SESSION=REPO
PRIOR=SESSION/"work/data"
BUILD=SESSION/"work/r3_build/e13"
ROOT=SESSION/"outputs/RankingContracts_R3/results"
DISK=Path(os.environ.get("R3_STORAGE", SESSION/"work/large")).resolve()
SCALE=10000000
SEED=20261030
CASES=[("append",a) for a in (16,256,1024,4096,16384)]+[
    ("soft_delete_permille",1),("soft_delete_permille",10),("filter_append1024_pct",50),("filter_append1024_pct",20)]
sys.path.insert(0,str(HERE.parent/"compact"))
from run_grid import digest,write_csv,qtile

def ensure_prior_complete():
    with (ROOT/"E14/paired.csv").open() as f:
        rows=list(csv.DictReader(f))
    expected={(u,b,alpha,p) for u in (16,64) for b in (16,64) for alpha in (.8,1.,1.2)
              for p in ("none","global","footprint","beam_optimistic","compact_beam_optimistic")}
    assert {(int(r["append_per_txn"]),int(r["budget_mib"]),float(r["alpha"]),r["policy"]) for r in rows}==expected
    assert len(rows)==len(expected)
    for r in rows:
        if r.get("status")=="N/A": assert r["reason"]
        else:
            assert int(r["schedules"])==20 and float(r["id_drift_pct"])==float(r["join_err_pct"])==0
    with (ROOT/"E15/conformance.csv").open() as f:
        gate=list(csv.DictReader(f))
    assert len(gate)==108 and not any(int(r["violations"]) for r in gate)

def dump(path,contents):
    tmp=path.with_name("."+path.name+".partial")
    tmp.write_text(json.dumps(contents,indent=2)+"\n"); tmp.replace(path)
def signal_failure(cell,reason):
    (cell/"BLOCKING_FAILURE.txt").write_text(reason+"\n")
    raise RuntimeError(reason)
def dataset_receipt(index,base,attr,delete,confirm):
    files=[index,base,attr,delete,confirm,PRIOR/"confirm_ids.txt",BUILD/"coverage_oracle",BUILD/"coverage_observer"]
    with base.open("rb") as f:
        rows,dim=struct.unpack("<II",f.read(8))
    assert rows>=10016384 and dim==200 and base.stat().st_size==8+10016384*800
    assert attr.stat().st_size==10016384 and delete.stat().st_size==400000 and confirm.stat().st_size==2048*800
    return {str(p):digest(p) for p in files}
def tables(cell,mutation,amount,selected,*,nq=2048,schedule_count=20,scale=SCALE,archived=False):
    def read_stream(name,mode):
        return gzip.open(cell/(name+".gz"),mode) if archived else (cell/name).open(mode)
    with read_stream("queries.csv","rt") as f:
        q=list(csv.DictReader(f))
    durations=collections.defaultdict(list)
    visited={}
    with read_stream("timings.csv","rt") as f:
        for r in csv.DictReader(f):
            s=int(r["schedule"]); i=int(r["query_ordinal"]); key=r["variant"],s
            if key not in visited: visited[key]=bytearray(nq)
            if not 0<=i<nq or visited[key][i] or int(r["seed"])!=SEED+s:
                raise ValueError("Invalid validator timing schedule or duplicate query ordinal")
            visited[key][i]=1
            durations[key].append(int(r["ns"]))
    expected={"B0","B1","B2R"}|({"Flat","Tiered"} if mutation=="append" else set())
    assert len(q)==nq*len(expected) and {r["variant"] for r in q}==expected
    measured={"B0",selected}|({"Flat","Tiered"} if mutation=="append" else set())
    assert set(durations)=={(v,s) for v in measured for s in range(1,schedule_count+1)}
    with read_stream("oracle.bin","rb") as f:
        assert len(f.read(nq*2*120+1))==nq*2*120
    result=[]; timing=[]; scope=[]
    for v in ["Flat","Tiered","B0",selected]:
        key=dict(scale=scale,engine="hnswlib",seed=SEED,variant=v,mutation=mutation,amount=amount)
        vals=[r for r in q if r["variant"]==v]
        if not vals:
            assert v in ("Flat","Tiered") and mutation!="append"
            scope.append(dict(**key,reason="R2 Flat and Tiered contracts apply only to append with the unfiltered native path"))
            result.append(dict(**key,admitted="N/A",total="N/A",coverage_pct="N/A",false_adm="N/A",val_us_median="N/A",
                               cert_bytes_median="N/A",cert_bytes_p95="N/A",shared_bytes="N/A"))
            continue
        assert sorted(int(r["query_ordinal"]) for r in vals)==list(range(nq))
        false=sum(r["admit"]=="1" and r["answer_equal"]!="1" for r in vals)
        if false: signal_failure(cell,f"{v}: {false} native-oracle false admissions")
        admitted=sum(int(r["admit"]) for r in vals)
        sizes=[int(r["cert_bytes"]) for r in vals]; shared={int(r["shared_bytes"]) for r in vals}
        assert len(shared)==1
        trials=[]
        for s in range(1,schedule_count+1):
            ns=durations[v,s]; assert len(ns)==nq
            med=statistics.median(ns)/1000
            trials.append(med)
            timing.append(dict(**key,schedule=s,schedule_seed=SEED+s,total=nq,val_us_median=med))
        result.append(dict(**key,admitted=admitted,total=nq,coverage_pct=100*admitted/nq,false_adm=false,
                           val_us_median=statistics.median(trials),cert_bytes_median=statistics.median(sizes),
                           cert_bytes_p95=qtile(sizes,.95),shared_bytes=shared.pop()))
    return dict(coverage=result,scope=scope,timings=timing)

def recall(cell,gt,dest):
    import numpy as np
    with np.load(gt,allow_pickle=False) as arch:
        expected=arch["top10"]; ids=arch["query_ids"]
    assert expected.shape==(1,2048,10)
    assert list(map(int,ids))==list(map(int,(PRIOR/"confirm_ids.txt").read_text().split()))
    rows=[]
    with gzip.open(cell/"oracle.bin.gz","rb") as f:
        for i,(qid,gold) in enumerate(zip(ids,expected[0])):
            buf=f.read(120); labels=struct.unpack_from("<10Q",buf)
            assert len(set(labels))==len(set(map(int,gold)))==10
            correct=len(set(labels)&set(map(int,gold)))
            rows.append(dict(query_ordinal=i,query_id=int(qid),overlap_at_10=correct,
                             native_labels=" ".join(map(str,labels)),exact_labels=" ".join(map(str,gold))))
    write_csv(dest/"recall_per_query.csv",rows)
    overlap=sum(r["overlap_at_10"] for r in rows)
    write_csv(dest/"recall.csv",[dict(scale=SCALE,seed=SEED,queries=2048,k=10,ef=128,total_overlap=overlap,
                                     total_labels=len(rows)*10,recall_at_10=overlap/(len(rows)*10))])

def compare_pristine_answers(raw,dest):
    baselines={}
    rows=[]
    nbytes=2048*120
    for mutation,amount in CASES:
        cell=raw/f"{mutation}_{amount}"
        with gzip.open(cell/"oracle.bin.gz","rb") as f:
            before=f.read(nbytes); after=f.read(nbytes)
            if len(before)!=nbytes or len(after)!=nbytes or f.read(1): raise ValueError(f"Incomplete native stream in {cell}")
        predicate=(f"attr_lt_{amount//10}" if mutation=="filter_append1024_pct" else
                   "allow_all_functor" if mutation=="soft_delete_permille" else "unfiltered")
        if before!=baselines.setdefault(predicate,before):
            signal_failure(cell,f"Native pre-update answer bits differ across cells with the same predicate: {predicate}")
        rows.append(dict(mutation=mutation,amount=amount,base_predicate=predicate,preupdate_queries=2048,updated_queries=2048,
                         native_base_answers_sha256=hashlib.sha256(before).hexdigest(),
                         native_updated_answers_sha256=hashlib.sha256(after).hexdigest()))
    write_csv(dest/"native_reference_checks.csv",rows)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--index",type=Path,default=DISK/"index/t2i_10000000_20261030.index")
    parser.add_argument("--base",type=Path,default=DISK/"input/t2i_10016384.fbin")
    parser.add_argument("--gt",type=Path,default=SESSION/"work/r3_exact/confirm_10000000.npz")
    parser.add_argument("--inputs",type=Path,default=DISK/"input")
    parser.add_argument("--selected",required=True,choices=["B1","B2R"])
    parser.add_argument("--expected-index-sha256")
    parser.add_argument("--cpus",default="2")
    args=parser.parse_args()
    ensure_prior_complete()
    out=ROOT/"E13"; out.mkdir(exist_ok=True,parents=True)
    raw=out/"coverage_raw"; raw.mkdir(exist_ok=True)
    if list(raw.glob("*/BLOCKING_FAILURE.txt")): raise RuntimeError("Review existing E13a failure before resuming")
    attrs=args.inputs/"attr_10016384.raw"; deletes=args.inputs/"del10000000.raw"; confirm=PRIOR/"confirm.raw"
    inputs=dataset_receipt(args.index,args.base,attrs,deletes,confirm)
    build_receipt=out/"build/snapshot.json"
    build=json.loads(build_receipt.read_text(encoding="utf-8-sig"))
    assert (build["rows"],build["M"],build["efConstruction"],build["seed"])==(SCALE,16,200,SEED)
    assert inputs[str(args.index)]==build["snapshot_sha256"] and inputs[str(args.base)]==build["fbin_sha256"]
    assert build["threads"]==1 and build["capacity"]==10_016_384 and build["label_identity_count"]==SCALE
    fixtures=json.loads((out/"input_preparation.json").read_text(encoding="utf-8-sig"))
    assert inputs[str(attrs)]==fixtures["attributes"]["sha256"] and inputs[str(deletes)]==fixtures["deletion"]["sha256"]
    original=json.loads((ROOT/"E15/input_sha256.json").read_text())
    for p in [confirm,PRIOR/"confirm_ids.txt"]:
        matches=[value for path,value in original.items() if Path(path).name==p.name]
        assert matches==[inputs[str(p)]]
    inputs[str(build_receipt)]=digest(build_receipt)
    if args.expected_index_sha256: assert inputs[str(args.index)]==args.expected_index_sha256
    inputs[str(args.gt)]=digest(args.gt)
    gold_receipt=out/"build/ground_truth.json"
    gt=json.loads(gold_receipt.read_text(encoding="utf-8-sig"))
    assert (gt["npz_sha256"],gt["snapshot_sha256"],gt["fbin_sha256"],gt["query_ids_sha256"])==(
        inputs[str(args.gt)],build["snapshot_sha256"],build["fbin_sha256"],inputs[str(PRIOR/"confirm_ids.txt")])
    inputs[str(gold_receipt)]=digest(gold_receipt)
    if not shutil.disk_usage(raw).free>256*2**20: raise OSError("Insufficient disk for E13a per-cell evidence")
    commit=subprocess.check_output(["git","-C",REPO,"rev-parse","HEAD"],text=True).strip()
    meta=dict(commit=commit,selected_variant=args.selected,inputs_and_binaries=inputs,cpu_mask=args.cpus,
              exact_ground_truth=str(args.gt),cases=CASES,schedules=20,confirmation_queries=2048,
              source_hashes={str(p):digest(p) for p in [HERE/"coverage.py",HERE/"build.sh",HERE.parent/"compact/coverage.cpp",HERE.parent/"compact/validation.hpp",HERE.parent/"compact/compact.hpp"]})
    binding=hashlib.sha256(json.dumps([inputs,args.selected,meta["source_hashes"],args.cpus],sort_keys=True).encode()).hexdigest()
    meta_file=out/"coverage_provenance.json"
    if meta_file.exists():
        first=json.loads(meta_file.read_text())
        if any(first.get(k)!=json.loads(json.dumps(v)) for k,v in meta.items() if k!="commit"):
            raise ValueError("E13a inputs, code or frozen configuration differ from original invocation")
    else:
        dump(meta_file,meta)
    allrows=[]; scopes=[]; schedules=[]
    with (out/"coverage_cmd.txt").open("a",buffering=1) as cmds:
        cmds.write(shlex.join([sys.executable,*sys.argv])+"\nGit "+commit+"\n")
        for mut,amt in CASES:
            cell=raw/f"{mut}_{amt}"; cell.mkdir(exist_ok=True); receipt=cell/"complete.json"
            if receipt.exists():
                rec=json.loads(receipt.read_text())
                assert rec["binding"]==binding and all(digest(cell/k)==v for k,v in rec["files"].items())
                rebuilt=tables(cell,mut,amt,args.selected,archived=True)
                if any(rec[k]!=v for k,v in rebuilt.items()): raise ValueError("10M cell summary differs from sealed raw records")
            else:
                with (cell/"native.log").open("a") as logger:
                    for binary in ("coverage_oracle","coverage_observer"):
                        cmd=["taskset","-c",args.cpus,str(BUILD/binary),*map(str,[args.index,args.base,confirm,attrs,deletes,SCALE,SEED,mut,amt,2048,20,cell,args.selected])]
                        cmds.write(shlex.join(cmd)+"\n")
                        print(mut,amt,binary,flush=True)
                        run=subprocess.run(cmd,stdout=logger,stderr=logger)
                        if run.returncode:
                            logger.flush()
                            log=(cell/"native.log").read_text(errors="replace")
                            if any(x in log for x in ("false admission","instrumentation vs upstream mismatch","implication failed")):
                                signal_failure(cell,f"{binary}: correctness gate failed; see native.log")
                            raise RuntimeError(f"{binary} exit {run.returncode}; examine {cell/'native.log'} before proceeding")
                rec=tables(cell,mut,amt,args.selected)
                for p in [cell/"queries.csv",cell/"timings.csv",cell/"oracle.bin"]:
                    with p.open("rb") as src,gzip.open(str(p)+".gz","wb",compresslevel=4) as dst:
                        shutil.copyfileobj(src,dst)
                    p.unlink()
                rec.update(binding=binding,files={p.name:digest(p) for p in cell.glob("*.gz")})
                dump(receipt,rec)
            allrows.extend(rec["coverage"]); scopes.extend(rec["scope"]); schedules.extend(rec["timings"])
    assert len(allrows)==36 and len(scopes)==8
    compare_pristine_answers(raw,out)
    if digest(args.index)!=build["snapshot_sha256"]: raise ValueError("10M snapshot changed during the coverage run")
    write_csv(out/"coverage.csv",allrows); write_csv(out/"contract_scope.csv",scopes); write_csv(out/"coverage_schedules.csv",schedules)
    recall(raw/"append_16",args.gt,out)

if __name__=="__main__": main()
