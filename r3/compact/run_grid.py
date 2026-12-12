"""Run pinned native E11 cells from WSL. A cell is complete only after output QA."""
import argparse
import csv
import gzip
import hashlib
import json
import os
import random
import shlex
import shutil
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SESSION = REPO
BUILD = SESSION / "work/r3_build/compact"
DEST = SESSION / "outputs/RankingContracts_R3/results/E11"
PRIOR = SESSION / "work"
CASES = [("append", n) for n in (16,256,1024,4096)] + [
    ("soft_delete_permille",1), ("soft_delete_permille",10),
    ("filter_append1024_pct",50), ("filter_append1024_pct",20)]


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block=f.read(2**22)
            if not block: return h.hexdigest()
            h.update(block)


def write_csv(path, rows):
    tmp=path.with_suffix(".new")
    with tmp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def qtile(values, q):
    a=sorted(values); x=(len(a)-1)*q; j=int(x)
    return a[j]+(x-j)*(a[min(len(a)-1,j+1)]-a[j])


def compress(source):
    with source.open("rb") as f, gzip.open(str(source)+".gz","wb",compresslevel=3) as target:
        shutil.copyfileobj(f,target)
    source.unlink()


def collate():
    data=[]
    for marker in sorted((DEST/"raw").glob("*/complete.json")):
        data.append(json.loads(marker.read_text()))
    if not data: return
    for name in ("coverage","decisions_consistency","size_breakdown","timing_schedules"):
        write_csv(DEST/(name+".csv"), [row for info in data for row in info[name]])


def run_cell(dataset,n,seed,mutation,amount):
    cell=DEST/"raw"/f"{dataset}_{n}_{seed}_{mutation}_{amount}"
    if (cell/"complete.json").exists(): return
    cell.mkdir(parents=True,exist_ok=True)
    input_dir=PRIOR/("sift" if dataset=="SIFT" else "data")
    query=input_dir/"confirm.raw"
    index=input_dir/f"{n}_{seed}.index"
    base=input_dir/"base.fbin"
    attr=input_dir/"attr.raw"
    delete=input_dir/f"del{n}.raw"
    suffix="_sift" if dataset=="SIFT" else ""
    cmds=[]
    commit=subprocess.check_output(["git","-C",REPO,"rev-parse","HEAD"],text=True).strip()
    for mode in ("oracle","observer"):
        exe=BUILD/("coverage_"+mode+suffix)
        cmds.append(["taskset","-c","2",str(exe),str(index),str(base),str(query),str(attr),str(delete),
                     str(n),str(seed),mutation,str(amount),"2048","20",str(cell)])
    (cell/"cmd.txt").write_text("commit "+commit+"\n"+"\n".join(shlex.join(c) for c in cmds)+"\n")
    for cmd in cmds:
        with (cell/"native.log").open("a") as log:
            subprocess.run(cmd,check=True,stdout=log,stderr=log)
    # Independent verification that we used the same original 2,048 base/fresh pairs.
    archived=input_dir/f"{n}_{seed}.oracle"
    with archived.open("rb") as f:
        count=2*2048*120
        f.seek(CASES.index((mutation,amount))*count)
        if f.read(count)!=(cell/"oracle.bin").read_bytes(): raise ValueError("different R2 oracle")
    with (cell/"queries.csv").open() as f: queries=list(csv.DictReader(f))
    times=defaultdict(list)
    with (cell/"timings.csv").open() as f:
        for r in csv.DictReader(f):times[r["variant"],int(r["schedule"])].append(int(r["ns"]))
    keys=dict(scale=n, engine="hnswlib" if dataset=="T2I" else "hnswlib-SIFT", seed=seed)
    records=defaultdict(list)
    masks=defaultdict(dict)
    for row in queries:
        records[row["variant"]].append(row)
        masks[int(row["query_ordinal"])][row["variant"]]=int(row["admit"])
    info=defaultdict(list)
    for variant,rows in records.items():
        common=dict(**keys,variant=variant,mutation=mutation,amount=amount)
        admitted=sum(int(r["admit"]) for r in rows)
        false=sum(r["admit"]=="1" and r["answer_equal"]=="0" for r in rows)
        sched=[]
        for s in range(1,21):
            ns=times[variant,s]; assert len(ns)==2048
            sched.append(statistics.median(ns)/1000)
            info["timing_schedules"].append(dict(**common,schedule=s,schedule_seed=20261030+s,
                    query_count=len(ns),val_us_median=sched[-1]))
        sizes=[int(r["cert_bytes"]) for r in rows]; shared={int(r["shared_bytes"]) for r in rows}
        assert len(rows)==2048 and false==0 and len(shared)==1
        info["coverage"].append(dict(**common,admitted=admitted,total=len(rows),coverage_pct=100*admitted/len(rows),
                false_adm=false,val_us_median=statistics.median(sched),cert_bytes_median=statistics.median(sizes),
                cert_bytes_p95=qtile(sizes,.95),shared_bytes=shared.pop()))
        br={}
        for name in ("header_bytes","r0_bytes","tau_bytes","eligibility_bytes","cert_bytes"):
            a=[int(r[name]) for r in rows];br[name+"_median"]=statistics.median(a); br[name+"_p95"]=qtile(a,.95)
        info["size_breakdown"].append(dict(**common,**br))
    assert len(masks)==2048
    for small in ("B0","B2R"):
        k=sum(r[small] and not r["B1"] for r in masks.values()); assert k==0
        info["decisions_consistency"].append(dict(**keys,mutation=mutation,amount=amount,implication=small+"=>B1",
               tested=len(masks),antecedent_admitted=sum(r[small] for r in masks.values()),violations=k))
    for name in ("timings.csv","queries.csv","oracle.bin"): compress(cell/name)
    for f in (index,base,query,attr,delete,archived):
        name=str(f)
        if name not in HASHES: HASHES[name]=digest(f)
    provenance=dict(commit=commit,inputs={str(f):HASHES[str(f)] for f in (index,base,query,attr,delete,archived)},
            binaries={c[3]:digest(Path(c[3])) for c in cmds},
            output_sha256={p.name:digest(p) for p in sorted(cell.glob("*.gz"))})
    (cell/"provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")
    tmp=cell/"complete.tmp";tmp.write_text(json.dumps(info,indent=2));tmp.replace(cell/"complete.json")
    collate()
    print(cell.name, "B2R bytes", records and info["coverage"][2]["cert_bytes_median"],flush=True)


HASHES={}
if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("trigger","remaining","sift","collate"), required=True)
    args=ap.parse_args()
    if args.mode=="collate": collate();sys.exit(0)
    gate=list(csv.DictReader((DEST.parent/"E15/conformance.csv").open()))
    assert len(gate)==108 and all(int(r["violations"])==0 for r in gate)
    amendment=(DEST.parent/"B2_AMENDMENT.md").read_text()
    assert "B2R" in amendment
    if args.mode=="trigger": run_cell("T2I",1000000,20261030,"append",1024)
    else:
        datasets=[("SIFT",100000)] if args.mode=="sift" else [("T2I",100000),("T2I",1000000)]
        for ds,n in datasets:
            for seed in ((20261030,20261031,20261032) if n==100000 else (20261030,)):
                for mutation,amount in CASES: run_cell(ds,n,seed,mutation,amount)
