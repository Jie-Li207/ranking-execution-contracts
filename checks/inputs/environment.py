"""Capture experiment provenance locally. All historical inputs are opened read-only."""
import argparse
import ast
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys

def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda:f.read(8 << 20),b""): h.update(c)
    return h.hexdigest()

def as_linux(p):
    p=p.resolve()
    return "/mnt/"+p.drive[0].lower()+p.as_posix()[2:]

def jsonfile(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def emit(p,obj):
    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n",encoding="utf8")

def check_split(prior,r3,oracles,dist):
    data=prior/"data"
    with (data/"queries.fbin").open("rb") as f:
        total,dim=struct.unpack("<II",f.read(8)); source=f.read()
    if (total,dim)!=(100000,200) or len(source)!=total*800: raise ValueError("Official query source dimensions")
    order=sorted(range(total),key=lambda i:hashlib.sha256(str(i).encode()).digest())
    vector=lambda i:source[800*i:800*(i+1)]
    for name,ids in [("dev",order[:256]),("confirm",order[256:2304])]:
        if ids!=list(map(int,(data/(name+"_ids.txt")).read_text().split())): raise ValueError(name+" row-ID order")
        if (data/(name+".raw")).read_bytes()!=b"".join(map(vector,ids)): raise ValueError(name+" raw-vector order")
    service=[]
    seen={hashlib.sha256(vector(i)).digest() for i in order[:2304]}
    for i in order[2304:]:
        key=hashlib.sha256(vector(i)).digest()
        if key not in seen:
            seen.add(key); service.append(i)
            if len(service)==4096: break
    manifest={}
    for line in (r3/"SHA256SUMS.txt").read_text().splitlines():
        sha,path=line.split("  ",1); manifest[path]=sha
    seals=[]
    def witness(p,expected,ref):
        actual=digest(p)
        if actual!=expected: raise ValueError("Mismatch "+str(p))
        seals.append(dict(path=str(p),bytes=p.stat().st_size,expected_sha256=expected,measured_sha256=actual,source=ref))
    for name,n in [("E10",1000000),("E12",100000),("E12",1000000),("E13",10000000),("E14",1000000)]:
        folder="service_runs" if name=="E13" else "runs"
        rel=f"results/{name}/{folder}/{n}/query_ids.npy"; p=r3/rel
        witness(p,manifest[rel],"Original baseline release SHA256SUMS.txt#"+rel)
        with p.open("rb") as f:
            if f.read(8)!=b"\x93NUMPY\x01\x00": raise ValueError("Unexpected NPY v1 header")
            length=struct.unpack("<H",f.read(2))[0]; hdr=ast.literal_eval(f.read(length).decode("ascii"))
            if hdr["shape"]!=(4096,) or hdr["fortran_order"] or hdr["descr"] not in ("<i4","<i8"): raise ValueError(hdr)
            ids=[r[0] for r in struct.iter_unpack("<"+"iq"[hdr["descr"]=="<i8"],f.read())]
        if service!=ids: raise ValueError("4096 service rows/order differ")
    lookup="results/service_references/index.csv"
    witness(r3/lookup,manifest[lookup],"Original baseline release SHA256SUMS.txt#"+lookup)
    done=set()
    for row in csv.DictReader((r3/lookup).open(encoding="utf-8-sig")):
        if row["oracle_npz"] not in done:
            done.add(row["oracle_npz"])
            witness(oracles/row["oracle_npz"],row["oracle_sha256"],"Original baseline "+lookup)
    wheels=dist/"wheels"
    for line in (wheels/"SHA256SUMS.txt").read_text().splitlines():
        sha,file=line.split("  ",1)
        if file.startswith(("pybind11-","hnswlib-","numpy-")):
            witness(wheels/file,sha,"Original baseline dependency bootstrap wheels/SHA256SUMS.txt")
    return dict(official_query_rows=total,dimension=dim,development_rows=256,confirmation_rows=2048,service_rows=4096,
                development_and_confirmation_ids_and_vector_bytes="matched independent SHA-256 ordering and original fbin",
                service_order="matched independently generated vector-deduplicated order in all five baseline service run manifests",
                supplementary_files=seals)

def main():
    ap=argparse.ArgumentParser()
    for flag in ("pack","prior-work","r3-bundle","r4","output","oracles","bootstrap"):
        ap.add_argument("--"+flag,required=True,type=Path)
    ap.add_argument("--distro",default="Ubuntu-22.04")
    a=ap.parse_args()
    out=a.output.resolve(); out.mkdir(parents=True,exist_ok=True)
    refs=a.pack.resolve()/"r3_results_ref"
    runtime=jsonfile(refs/"E10/provenance.json")["run_plans"][0]
    sqlite={}
    for exp,service in [("E12",False),("E13",True)]:
        obj=jsonfile(refs/exp/"provenance.json")
        for entry in (obj["service"] if service else obj)["run_plans"]:
            sqlite[entry["scale"]]=next(p for p in entry["inputs"] if p.endswith(".sqlite"))
    request=out/"runtime_request.json"
    emit(request,dict(native=runtime["native"],sqlite=sqlite))
    wsl=["wsl","-d",a.distro,"--"]
    commands=[]
    def run(cmd):
        commands.append(subprocess.list2cmdline(list(map(str,cmd))))
        return subprocess.check_output(list(map(str,cmd)),text=True,encoding="utf8",errors="replace").strip()
    script=Path(__file__).resolve().with_name("guest_identity.py")
    py="/var/tmp/tkde-service-py/bin/python"
    guest=json.loads(run(wsl+[py,"-I","-B",as_linux(script),as_linux(request)]))
    if (guest["numpy"],guest["pybind11"],guest["hnswlib"],guest["python"],guest["sqlite"])!=("1.26.4","2.13.6","0.8.0",runtime["python"],runtime["sqlite"]):
        raise ValueError("Python toolchain mismatch")
    sections={}
    for argv in (["uname","-a"],["lscpu"],["free","-h"],["g++","--version"],["cat","/etc/os-release"],
                 ["dpkg-query","-W","python3.10","g++-11","libsqlite3-0"],
                 ["findmnt","-n","-o","TARGET,FSTYPE,OPTIONS","-T",str(Path("/var/tmp").as_posix())],
                 ["taskset","-pc","1"]):
        sections[" ".join(argv)]=run(wsl+argv)
    if not sections["g++ --version"].startswith(runtime["compact_build"]["compiler"].splitlines()[0]):
        raise ValueError("Different compiler")
    branch=run(["git","-C",a.r4,"branch","--show-current"])
    commit=run(["git","-C",a.r4,"rev-parse","HEAD"])
    prereg=run(["git","-C",a.r4,"log","-1","--format=%H","--","results/PREREGISTRATION.md"])
    base="7b0c1f6348c6277c304cab671d3280970b734e39"
    run(["git","-C",a.r4,"merge-base","--is-ancestor",base,"HEAD"])
    wslconfig=Path.home()/".wslconfig"
    identity=dict(captured_utc=dt.datetime.now(dt.timezone.utc).isoformat(),host=platform.platform(),distro=a.distro,
                  branch=branch,commit_at_audit=commit,r3_start_commit=base,preregistration_commit=prereg,
                  wsl_profile=wslconfig.read_text(encoding="utf8"),wsl_profile_sha256=digest(wslconfig),
                  r3_core_mask=runtime["core_mask"],package_runtime=guest,toolchain_sections=sections,
                  historical_compiler_flags=runtime["compact_build"]["flags"],required_r4_flags="-std=c++17 -O3 -march=native -pthread -fvisibility=hidden -fPIC -shared")
    emit(out/"runtime.json",identity)
    split=check_split(a.prior_work.resolve(),a.r3_bundle.resolve(),a.oracles.resolve(),a.bootstrap.resolve())
    emit(out/"partitions_and_auxiliary_hashes.json",split)
    lines=["Input/toolchain audit captured "+identity["captured_utc"],"Windows host "+identity["host"],
           "Distribution "+a.distro,"experiment branch "+branch,"baseline source baseline "+base,
           "experiment commit at audit "+commit,"experiment preregistration commit "+prereg,
           "hnswlib v0.8.0; upstream commit 3f3429661187e4c24a490a0f148fc6bc89042b3d (baseline provenance). Source archive, all seven upstream headers and original native modules rehashed.",
           f"NumPy {guest['numpy']} installed git revision {guest['numpy_git']}",
           f"pybind11 {guest['pybind11']} upstream release-tag commit a2e59f0e7065404b44dfe92a28aca47ba1378dc4. Installed pip distribution omits a VCS field; original tagged wheel SHA-256 recorded in G0/inputs/partitions_and_auxiliary_hashes.json.",
           "CPython "+guest["python"]+"; Ubuntu package source identifier below. Installed CPython exposes no VCS revision.",
           "SQLite "+guest["sqlite"]+"; sqlite_source_id() "+guest["sqlite_source_id"],
           "Original native core mask "+str(runtime["core_mask"]),"experiment requested compiler flags "+identity["required_r4_flags"],
           "baseline B2R compiler flags "+identity["historical_compiler_flags"],"WSL configuration SHA-256 "+identity["wsl_profile_sha256"],identity["wsl_profile"]]
    for name,content in sections.items(): lines.extend(["","$ "+name,content])
    lines+=["","Original native identities and independently opened template signatures",json.dumps(guest,indent=2)]
    (out/"provenance_r4.txt").write_text("\n".join(lines)+"\n",encoding="utf8")
    (out/"environment_commands.txt").write_text("\n".join(commands)+"\n",encoding="utf8")
    print("Runtime identity and query ordering verified.",flush=True)

if __name__=="__main__": main()
