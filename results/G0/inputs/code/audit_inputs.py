"""Re-hash R4's historical inputs. Run from the trusted Windows workspace."""
import argparse
import ast
import concurrent.futures
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def native_path(p):
    if p.startswith("/"):
        host = subprocess.check_output(["wsl.exe","-d","Ubuntu-22.04","--","wslpath","-w",p],text=True).strip()
        return Path(host) if len(host) > 1 and host[1] == ":" else None
    return Path(p)

def main():
    ap=argparse.ArgumentParser()
    for flag in ("pack","prior-work","output"):
        ap.add_argument("--"+flag,required=True,type=Path)
    ap.add_argument("--distro",default="Ubuntu-22.04")
    a=ap.parse_args()
    root=a.pack.resolve()
    ref=root/"r3_results_ref"
    out=a.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    jobs={}
    def add(role,path,expected,source):
        path=str(path)
        if path not in jobs:
            jobs[path]={"role":role,"path":path,"expected_sha256":expected,"references":[source]}
        else:
            if jobs[path]["expected_sha256"]!=expected:
                raise ValueError("R3 references disagree for "+path)
            jobs[path]["references"].append(source)
    # Resolve the historical references as data; never import pack-supplied code.
    for name,plan_group in (("E10",None),("E12",None),("E13","service")):
        src=ref/name/"provenance.json"
        obj=read_json(src)
        plans=(obj[plan_group] if plan_group else obj)["run_plans"]
        for i,plan in enumerate(plans):
            for field in ("inputs","native"):
                for path,digest in plan[field].items():
                    role="Original WSL service native module" if field=="native" else "Original WSL service input"
                    prefix=("service." if plan_group else "")+f"run_plans[{i}].{field}"
                    add(role,path,digest,f"r3_results_ref/{name}/provenance.json#{prefix}")
    for member,digest in read_json(ref/"E15/input_sha256.json").items():
        add("Original R3 native input",member,digest,"r3_results_ref/E15/input_sha256.json")
    with (ref/"input_audit.csv").open(encoding="utf-8-sig",newline="") as f:
        for i,row in enumerate(csv.DictReader(f),2):
            if row["artifact"] in {"source prefix","yandex confirmation order"} or (row["artifact"]=="t2i original index" and row["path"].endswith("_20261030.index")):
                path=Path(row["path"])
                wsl=subprocess.check_output(["wsl.exe","-d",a.distro,"--","wslpath","-u",str(path)],text=True).strip()
                add(row["artifact"],wsl,row["expected"],f"r3_results_ref/input_audit.csv:{i}")
    staged=read_json(ref/"E13/service_input_staging.json")
    for item in staged["files"]:
        for version in ("source","staged"):
            add(f"10M {version}",item[version],item["sha256"],f"r3_results_ref/E13/service_input_staging.json#{version}")
    add("Official service queries",staged["queries"]["path"],staged["queries"]["sha256"],"r3_results_ref/E13/service_input_staging.json#queries")
    ten=read_json(ref/"E13/coverage_provenance.json")["inputs_and_binaries"]
    for p,digest in ten.items():
        if PurePosixPath(p).suffix in {".raw",".index",".fbin"} or p.endswith("confirm_ids.txt"):
            add("10M coverage input",p,digest,"r3_results_ref/E13/coverage_provenance.json#inputs_and_binaries")
        if p.endswith("attr_10016384.raw") or p.endswith("del10000000.raw"):
            group="attributes" if p.endswith("attr_10016384.raw") else "deletion"
            sealed=read_json(ref/"E13/input_preparation.json")[group]["sha256"]
            add("10M fixture",p,sealed,"r3_results_ref/E13/input_preparation.json#"+group)
    # The public audit CSV lists just hnswalg.h. Two independent references pin all seven.
    instrument=root/"r3_code/r3/service/instrument.py"
    header_source=ast.parse(instrument.read_text(encoding="utf8"))
    frozen=next(ast.literal_eval(v.value) for v in header_source.body if isinstance(v,ast.Assign) and
                isinstance(v.targets[0],ast.Name) and v.targets[0].id=="manifest")
    build=read_json(ref/"E13/build_identity.json")
    if len(frozen)!=7 or frozen!=build["header_sha256"]:
        raise ValueError("Historical header manifests differ")
    for name,digest in frozen.items():
        p=(a.prior_work/"hnswlib-0.8.0/hnswlib"/name).resolve()
        add("Pristine hnswlib 0.8.0 header",p,digest,"r3_code/r3/service/instrument.py#manifest")
        add("Pristine hnswlib 0.8.0 header",p,build["header_sha256"][name],"r3_results_ref/E13/build_identity.json#header_sha256")
    def measure(row):
        row=dict(row)
        p=native_path(row["path"])
        try:
            if p is None:
                cmd=["wsl","-d",a.distro,"--"]
                row["bytes"]=int(subprocess.check_output(cmd+["/usr/bin/stat","-c","%s","--",row["path"]],text=True).strip())
                row["measured_sha256"]=subprocess.check_output(cmd+["/usr/bin/sha256sum","--",row["path"]],text=True).split()[0]
                row["hash_engine"]="original WSL /usr/bin/sha256sum"
            else:
                row["bytes"]=p.stat().st_size
                row["measured_sha256"]=sha(p)
                row["hash_engine"]="Windows hashlib.sha256 streamed from "+str(p)
            row["status"]="matched" if row["expected_sha256"]==row["measured_sha256"] else "MISMATCH"
        except (OSError,subprocess.CalledProcessError) as error:
            row.update(bytes="",measured_sha256="",hash_engine="",status="ERROR "+str(error))
        row["references"]=" | ".join(dict.fromkeys(row["references"]))
        return row
    # One read stream per host volume; native and staged bytes are hashed independently.
    def group(row):
        p=native_path(row["path"])
        return "WSL ext4" if p is None else p.drive.upper()
    groups={}
    for row in jobs.values():
        groups.setdefault(group(row),[]).append(row)
    with concurrent.futures.ThreadPoolExecutor(len(groups)) as pool:
        batches=[pool.submit(lambda selected:[measure(s) for s in selected],part) for part in groups.values()]
        results=[row for batch in batches for row in batch.result()]
    results.sort(key=lambda r:r["path"])
    with (out/"input_hashes.csv").open("w",newline="",encoding="utf8") as f:
        fields=["role","path","bytes","expected_sha256","measured_sha256","status","references","hash_engine"]
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    bad=[(r["path"],r["status"]) for r in results if r["status"]!="matched"]
    summary=dict(completed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),sha256_comparisons=len(results),
                 failures=bad,per_domain={key:len(rows) for key,rows in groups.items()},
                 audit_sha256=sha(out/"input_hashes.csv"))
    (out/"input_status.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    print(json.dumps(summary),flush=True)
    if bad: raise SystemExit(1)

if __name__=="__main__": main()
