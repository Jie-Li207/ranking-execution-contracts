"""Run E13b after the E14 and 10M native oracle gates. Verify/finalize on restart."""
import argparse
import sys
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from coverage import DISK,HERE,REPO,ROOT,SESSION,ensure_prior_complete,digest,dump

def mounted_filesystem(path):
    resolved=path.resolve()
    device=resolved.stat().st_dev
    device_id=f"{os.major(device)}:{os.minor(device)}"
    matches=[]
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        before,after=line.split(" - ",1)
        fields=before.split()
        if fields[2]!=device_id: continue
        encoded=fields[4]
        mount=Path(re.sub(r"\\([0-7]{3})",lambda m:chr(int(m.group(1),8)),encoded))
        if resolved.is_relative_to(mount): matches.append((len(mount.parts),after.split()[0]))
    if not matches: raise ValueError(f"Cannot determine backing filesystem for {resolved}")
    return max(matches)[1]

def stage_file(source, target, expected):
    """Copy before timing, verify original and ext4 copy, and keep the snapshot immutable."""
    if target.is_file():
        if digest(target) != expected: raise ValueError(f"Staged input differs: {target}")
        return
    partial=target.with_name(target.name+".partial")
    total=hashlib.sha256()
    with source.open("rb") as src, partial.open("wb") as dst:
        for block in iter(lambda:src.read(8<<20),b""):
            total.update(block)
            dst.write(block)
        dst.flush()
        os.fsync(dst.fileno())
    if total.hexdigest()!=expected or digest(partial)!=expected:
        raise ValueError(f"Source or staged input differs from its seal: {source}")
    partial.replace(target)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--selected",choices=["B1","B2R"],required=True)
    p.add_argument("--schedules",type=int,default=20,choices=range(5,21))
    p.add_argument("--schedule-reason")
    p.add_argument("--scratch",type=Path,default=SESSION/"work/runtime/scratch")
    p.add_argument("--module-dir",type=Path)
    p.add_argument("--cpus",default="0,1,2")
    p.add_argument("--python",type=Path,default=Path(sys.executable))
    a=p.parse_args()
    if a.schedules!=20 and not a.schedule_reason:
        p.error("Record the actual time limitation for fewer than twenty schedules")
    ensure_prior_complete()
    dest=ROOT/"E13"
    meta=json.loads((dest/"coverage_provenance.json").read_text())
    assert a.selected==meta["selected_variant"]
    with (dest/"coverage.csv").open() as stream: native=list(csv.DictReader(stream))
    assert len(native)==36 and all(r["false_adm"] in ("0","N/A") for r in native) and (dest/"recall.csv").is_file()
    index=DISK/"index/t2i_10000000_20261030.index"; base=DISK/"input/t2i_10016384.fbin"
    sealed={p:meta["inputs_and_binaries"][str(p)] for p in (index,base)}
    run=dest/"service_runs/10000000"; summary=dest/"service_summary"
    module=a.module_dir or SESSION/"work/runtime/native"
    a.scratch.mkdir(parents=True,exist_ok=True)
    anchor=json.loads((ROOT/"E10/runs/1000000/provenance.json").read_text())
    anchor_db,=[Path(p) for p in anchor["inputs"] if p.endswith("/records_1000000_v1.sqlite")]
    fs_type=mounted_filesystem(a.scratch)
    if anchor_db.parent.resolve()!=a.scratch.resolve() or fs_type!="ext4":
        raise ValueError("E13b must use the original E10 ext4 SQLite scratch")
    if list(map(int,a.cpus.split(",")))!=anchor["core_mask"]: raise ValueError("E13b core placement differs from E10")
    if any(digest(Path(p))!=sha for p,sha in anchor["native"].items()): raise ValueError("Native E10 service ABI changed")
    tmp=a.scratch/"tmp"
    tmp.mkdir(parents=True,exist_ok=True)
    os.environ["TMPDIR"]=str(tmp)
    os.environ["PYTHONDONTWRITEBYTECODE"]="1"
    if shutil.disk_usage(a.scratch).free < 512*2**20:
        raise OSError("10M SQLite template, WAL and disposable working copy need more scratch space")
    if shutil.disk_usage(dest).free < 1024*2**20:
        raise OSError("Insufficient space for per-request 10M service evidence")
    script=HERE.parent/"service"
    previous=SESSION/"work"
    query_file,=[Path(p) for p in anchor["inputs"] if p.endswith("/queries.fbin")]
    if digest(query_file)!=anchor["inputs"][str(query_file)]:
        raise ValueError("Original service query file differs from E10")
    # The upstream loader seeks repeatedly through the native snapshot at startup.
    # Use the reference service's ext4 filesystem for all policies and charge no staging to a trial.
    inputs=a.scratch.parent/"e13_inputs"
    inputs.mkdir(exist_ok=True)
    if mounted_filesystem(inputs)!=fs_type: raise ValueError("E13 inputs and E10 service filesystem differ")
    for original,sha in sealed.items():
        stage_file(original,inputs/original.name,sha)
    receipt=dict(filesystem=fs_type,files=[dict(source=str(p),staged=str(inputs/p.name),sha256=s,bytes=p.stat().st_size) for p,s in sealed.items()],
                 queries=dict(path=str(query_file),sha256=anchor["inputs"][str(query_file)]),
                 staging_in_timed_region=False)
    dump(dest/"service_input_staging.json",receipt)
    cmd=["bash",script/"launch.sh",a.python,previous,module,"--artifact",REPO,"--snapshot",inputs/index.name,"--gallery",inputs/base.name,
         "--queries",query_file,"--out",run,"--scratch",a.scratch,
         "--oracle-dir",SESSION/"work/r3_service_oracles","--experiment","E13b","--scale","10000000","--mode","wsl20",
         "--schedules",str(a.schedules),"--cpus",a.cpus,"--compact",a.selected]
    subprocess.run(list(map(str,cmd)),check=True)
    measured=json.loads((run/"provenance.json").read_text())
    if measured["native"]!=anchor["native"]: raise ValueError("E10/E13b native service module identity differs")
    for p,s in sealed.items():
        if measured["inputs"][str(inputs/p.name)]!=s: raise ValueError("E13b measured input differs from E13a")
    subprocess.run([a.python,script/"summarize.py","--runs",run,"--dest",summary,"--experiment","E13b"],check=True)
    with (summary/"paired.csv").open() as f:
        paired=list(csv.DictReader(f))
    assert len(paired)==20 and all(r["status"]=="N/A" or
           (int(r["schedules"])==a.schedules and float(r["id_drift_pct"])==float(r["join_err_pct"])==0) for r in paired)
    for name in ["paired.csv","schedules.csv","distributions.csv"]:
        shutil.copyfile(summary/name,dest/name)
    dump(dest/"service_schedules.json",dict(schedules=a.schedules,reason=a.schedule_reason or "full twenty paired schedules",
                                            sqlite_scratch=str(a.scratch),sqlite_filesystem=fs_type,
                                            identical_e10_native_modules=True,identical_e10_cpu_placement=True))
    subprocess.run([a.python,HERE/"report.py"],check=True)

if __name__=="__main__": main()
