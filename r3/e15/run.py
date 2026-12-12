"""WSL2 E15 runner. Use a fresh scratch directory. Resumes finished cells."""
import argparse
import csv
import gzip
import hashlib
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

parser=argparse.ArgumentParser()
for n in ["data","base","hnsw","scratch","out"]:
    parser.add_argument("--"+n,type=Path,required=True)
a=parser.parse_args()
data,base,hnsw,scratch,out=[getattr(a,n).resolve() for n in ["data","base","hnsw","scratch","out"]]
src=Path(__file__).resolve().parent
repo=src.parents[1]
native=repo/"outputs/native"
scratch.mkdir(parents=True,exist_ok=True)
(out/"raw").mkdir(parents=True,exist_ok=True)
if list((out/"raw").rglob("VIOLATION.txt")):
    raise SystemExit("A previous conformance violation requires review.")
cmdlog=(out/"cmd.txt").open("a",buffering=1)
cmdlog.write("cwd="+str(Path.cwd())+"\n"+shlex.join([sys.executable,*sys.argv])+"\n")
def run(cmd):
    cmd=list(map(str,cmd))
    cmdlog.write(shlex.join(cmd)+"\n")
    print(shlex.join(cmd), flush=True)
    subprocess.run(cmd,check=True)
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(4<<20),b""): h.update(b)
    return h.hexdigest()
env=["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"]
for key in env: os.environ[key]="1"
run([sys.executable,src/"prepare.py",data,base,out])
run([sys.executable,src/"instrument.py",hnsw/"hnswlib",scratch/"observed/hnswlib"])
flags=["-std=c++17","-O3","-march=native","-pthread"]
bins={}
for name,includes,macros in [("native",hnsw,[]),("trace",scratch/"observed",["-DOBSERVE"])]:
    exe=scratch/("e15_"+name)
    run(["g++",*flags,*macros,"-I"+str(includes),"-I"+str(native),src/"conformance.cpp","-o",exe])
    bins[name]=exe
sourcefiles=[*sorted(src.glob("*.py")),*sorted(src.glob("*.hpp")),*sorted(src.glob("*.cpp")),native/"instrument.py",native/"guards.hpp",native/"metric.hpp",native/"native_common.hpp"]
hashes={str(p):sha(p) for p in [*sourcefiles,*bins.values(),*sorted((hnsw/"hnswlib").glob("*.h")),*sorted((scratch/"observed/hnswlib").glob("*.h"))]}
inputs=json.loads((out/"input_sha256.json").read_text())
provenance={"sources_and_binaries_sha256":hashes,"input_sha256":inputs,"compiler":subprocess.check_output(["g++","--version"],text=True).splitlines()[0],
            "platform":platform.platform(),"compile_flags":flags,"git_commit":subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip(),
            "preregistration_commit":"16ac624da4b0fd62eea072dff128cf36d4f31140","environment":{k:os.environ[k] for k in env}}
(out/"provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")
cmdlog.write("git_commit="+provenance["git_commit"]+"\n")
binding=hashlib.sha256(json.dumps([inputs,hashes],sort_keys=True).encode()).hexdigest()
for scale in (100000,1000000):
    cell=out/"raw"/str(scale)
    cell.mkdir(exist_ok=True)
    for mode in ("native","trace","delete","insert"):
        done=cell/(mode+".done")
        if done.exists() and done.read_text().strip()==binding: continue
        runner=bins["native" if mode=="native" else "trace"]
        run([runner,data,base,cell,scale,mode])
        # Stream old/new adjacency lists to compressed evidence immediately after per-scale validation.
        if mode=="insert":
            p=cell/"insertion_writes.csv"
            with p.open("rb") as inp,gzip.open(str(p)+".gz","wb",compresslevel=6) as dst:
                shutil.copyfileobj(inp,dst)
            p.unlink()
        done.write_text(binding+"\n")
with (out/"conformance.csv").open("w",newline="") as joined:
    writer=None
    for p in sorted((out/"raw").glob("*/*_gate.csv")):
        with p.open() as f:
            reader=csv.DictReader(f)
            if writer is None:
                writer=csv.DictWriter(joined,fieldnames=reader.fieldnames)
                writer.writeheader()
            writer.writerows(reader)
print("All E15 conformance gates complete.",flush=True)
