"""Windows entry point for the full E13, including an optional task-local prerequisite wait."""
import argparse
import csv
import datetime
import hashlib
import json
import msvcrt
from pathlib import Path
import os
import subprocess
import sys
import time

from coverage import HERE,REPO,ROOT,SESSION,ensure_prior_complete
sys.path.insert(0,str(HERE.parent/"reporting"))
from evidence import rows as evidence_rows
from service_report import verify_grid

PROGRESS=SESSION/"work/r3_build/e13_pipeline"
SERVICE_PY=os.environ.get("R3_WSL_PYTHON","python3")
NATIVE=os.environ.get("R3_NATIVE")
SCRATCH=os.environ.get("R3_SCRATCH")
TRIALS={"E10":(1000000,),"E12":(100000,1000000),"E14":(1000000,)}

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(4<<20),b""): h.update(b)
    return h.hexdigest()

def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def stage(name,**more):
    tmp=PROGRESS/"status.new"
    tmp.write_text(json.dumps(dict(stage=name,utc=stamp(),pid=os.getpid(),**more),indent=2),encoding="utf8")
    tmp.replace(PROGRESS/"status.json")
    print(name,more,flush=True)

def missing_inputs():
    needed=[]
    events=SESSION/"work/r3_recovered_supervisor/events.log"
    if events.is_file():
        last=events.read_text(encoding="utf8").splitlines()[-1:]
        if last and " exit " in last[0] and int(last[0].rsplit(" exit ",1)[1])!=0:
            raise RuntimeError("Upstream service controller exited with a failure: "+last[0])
    for stage_name,scales in TRIALS.items():
        out=ROOT/stage_name
        needed.extend([out/("tradeoff.csv" if stage_name=="E12" else "paired.csv"),out/"provenance.json",out/"cmd.txt"])
        for n in scales:
            local=out/"runs"/str(n)
            failed=local/"raw/verification_failed.json"
            if failed.is_file(): raise ValueError(f"{stage_name} recorded a correctness failure: {failed}")
            needed.append(local/"completed.json")
    return [str(p.relative_to(ROOT)) for p in needed if not p.is_file()]

def validate_prior():
    ensure_prior_complete()
    # The aggregation program verifies every trial receipt against the completed run.
    # Require its exact sealed run-plan and completion receipts for all four upstream runs.
    for phase,scales in TRIALS.items():
        root=ROOT/phase
        provenance=json.loads((root/"provenance.json").read_text(encoding="utf-8-sig"))
        seals=provenance["verified_source_files"]
        for n in scales:
            run=root/"runs"/str(n)
            for name in ["provenance.json","completed.json"]:
                entries=[v for k,v in seals.items() if k.replace("\\","/").endswith(f"/{phase}/runs/{n}/{name}")]
                if entries!=[sha(run/name)]: raise ValueError(f"{phase} {n} {name} fails aggregation identity")
            done=json.loads((run/"completed.json").read_text(encoding="utf-8-sig"))
            expected=(12*20*5 if phase in ("E10","E14") else 6*20*9)
            if done["schedules"]!=20 or done["requests_per_trial"]!=4096 or len(done["receipts"])!=expected:
                raise ValueError(f"Incomplete {phase}/{n} trial receipts")
        table="tradeoff.csv" if phase=="E12" else "paired.csv"
        rows=evidence_rows(ROOT.parent,f"results/{phase}/{table}")
        if not rows: raise ValueError(f"Missing {phase} aggregate")
        verify_grid(ROOT.parent,phase,rows)

def linux(path):
    p=Path(path).resolve()
    return subprocess.check_output(["wsl.exe", "-d", "Ubuntu-22.04", "--", "wslpath", "-u", str(p)], text=True).strip()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--distro",default="Ubuntu-22.04")
    ap.add_argument("--wait",action="store_true",help="wait for the upstream experiment receipts without measuring")
    ap.add_argument("--cuda-python",type=Path,default=Path(sys.executable))
    args=ap.parse_args()
    PROGRESS.mkdir(exist_ok=True,parents=True)
    lock=(PROGRESS/"run.lock").open("a+b")
    if lock.tell()==0: lock.write(b"\0");lock.flush()
    lock.seek(0)
    try: msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError: raise SystemExit("A local E13 pipeline already owns the run lock")
    previous=None
    log=PROGRESS/"commands.log"
    def run(name,cmd):
        command=list(map(str,cmd)); stage(name)
        with log.open("a",encoding="utf8") as f:
            f.write(stamp()+" "+subprocess.list2cmdline(command)+"\n")
        with (PROGRESS/(name+".log")).open("a",encoding="utf8") as f:
            subprocess.run(command,cwd=SESSION,stdout=f,stderr=subprocess.STDOUT,check=True)
    try:
        with log.open("a",encoding="utf8") as f:
            f.write(stamp()+" launch "+subprocess.list2cmdline([sys.executable,*sys.argv])+"\n")
        while True:
            missing=missing_inputs()
            if not missing: break
            if missing!=previous: stage("awaiting_upstream",missing=missing);previous=missing
            if not args.wait: raise SystemExit("Upstream completion receipts pending; pass --wait for continuous supervision")
            time.sleep(30)
        validate_prior()
        run("cuda_preflight",[args.cuda_python,"-B","-c",
            "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))"])
        wsl=["wsl","-d",args.distro,"--","env","PYTHONDONTWRITEBYTECODE=1"]
        # The private coverage observer has its own build tree and compilation never modifies upstream sources.
        run("native_coverage_build",wsl+["bash",linux(HERE/"build.sh")])
        run("snapshot_and_ground_truth",[args.cuda_python,"-B",HERE.parent/"prepare_10m.py","--distro",args.distro])
        run("coverage",wsl+[SERVICE_PY,linux(HERE/"coverage.py"),"--selected","B2R"])
        run("service",wsl+[SERVICE_PY,linux(HERE/"service.py"),"--selected","B2R","--schedules","20",
                           "--cpus","0,1,2",*(["--module-dir",NATIVE] if NATIVE else []),*(["--scratch",SCRATCH] if SCRATCH else [])])
        dest=ROOT/"E13"
        manifest=dest/"SHA256SUMS.txt"
        count=0
        for line in manifest.read_text(encoding="utf-8-sig").splitlines():
            target,relative=line.split("  ",1)
            if sha(dest/relative)!=target: raise ValueError(f"E13 bundle verification failed: {relative}")
            count+=1
        stage("complete",files_checked=count,coverage_sha256=sha(dest/"coverage.csv"),paired_sha256=sha(dest/"paired.csv"))
    except Exception as exc:
        stage("stopped",error=str(exc))
        raise
    finally: lock.close()

if __name__=="__main__": main()
