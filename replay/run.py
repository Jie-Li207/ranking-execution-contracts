"""Seal inputs, record both native paths, and run the independent 100k experiment replay."""
import argparse
import hashlib
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
from pathlib import Path


HERE=Path(__file__).resolve().parent
REPO=HERE.parent
CONDITIONS=("plain","delete_1pct","attr_lt_5")
ORIGINAL="0fb2c1b1d3aae1ea959b536f96844f3f3ae6a2f32ce063f2c31f93d84a7e5c32"
INSTRUMENTED="a5f4b8c82e3fd93524b25da35516dba739a3e6af4a365fc7d3bcbc913947d93b"


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(8<<20),b""):h.update(block)
    return h.hexdigest()


def dump(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2)+"\n")
    tmp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pool",required=True,choices=["dev","confirm"])
    for k in ("data","headers","sealed","scratch","raw","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--cpu",type=int,default=3)
    a=p.parse_args()
    for k in ("data","headers","sealed","scratch","raw","out"):setattr(a,k,getattr(a,k).resolve())
    if a.pool=="confirm" and not (REPO/"results/PREREGISTRATION.md").exists():
        raise ValueError("Frozen experiment registration required")
    for d in (a.scratch,a.raw,a.out):d.mkdir(exist_ok=True,parents=True)
    if (a.out/"BLOCKING_MISMATCH.json").exists():raise ValueError("Resolve prior replay mismatch before re-execution")
    os.sched_setaffinity(0,{a.cpu})
    with (a.out/"cmd.txt").open("a",buffering=1) as log:
        def run(cmd):
            cmd=list(map(str,cmd));log.write(shlex.join(cmd)+"\n");subprocess.run(cmd,check=True)
        log.write(shlex.join([sys.executable,*sys.argv])+"\n")
        if shutil.disk_usage(a.raw).free < (300_000_000 if a.pool=="dev" else 2_500_000_000):
            raise OSError("Insufficient disk for full E20 native traces")
        seal=json.loads(a.sealed.read_text(encoding="utf-8-sig"))
        byname={Path(s).name:sha for s,sha in seal.items()}
        inputs=[a.data/n for n in ["100000_20261030.index",a.pool+".raw",a.pool+"_ids.txt","attr.raw","del100000.raw"]]
        hashes={str(f):digest(f) for f in inputs}
        for f in inputs:
            if hashes[str(f)]!=byname[f.name]:raise ValueError("Changed sealed input "+str(f))
        if inputs[1].stat().st_size!=(256 if a.pool=="dev" else 2048)*800:raise ValueError("query partition size")
        original=a.headers/"hnswlib/hnswalg.h"
        if digest(original)!=ORIGINAL:raise ValueError("changed hnswlib header")
        obs=a.scratch/"observed/hnswlib"
        run([sys.executable,"-B",REPO/"baselines/traversal/instrument.py",a.headers/"hnswlib",obs])
        if digest(obs/"hnswalg.h")!=INSTRUMENTED:raise ValueError("changed E15 event header")
        flags=["-std=c++17","-O3","-march=native","-pthread","-fvisibility=hidden","-fPIC"]
        for name,inc,defines in [("upstream",a.headers,[]),("record",obs.parent,["-DOBSERVE"])]:
            run(["g++-11",*flags,*defines,"-I"+str(inc),"-I"+str(REPO/"outputs/native"),"-I"+str(REPO/"baselines/traversal"),
                 HERE/"record.cpp","-o",a.scratch/name])
        sources=[*sorted(HERE.glob("*.py")),HERE/"record.cpp",REPO/"baselines/traversal/probes.hpp",REPO/"baselines/traversal/instrument.py",
                 REPO/"outputs/native/instrument.py",REPO/"outputs/native/guards.hpp",REPO/"outputs/native/native_common.hpp",
                 REPO/"outputs/native/metric.hpp",*sorted((a.headers/"hnswlib").glob("*.h")),*sorted(obs.glob("*.h"))]
        artifacts={str(f):digest(f) for f in sources+[a.scratch/"upstream",a.scratch/"record"]}
        binding=hashlib.sha256(json.dumps([hashes,artifacts],sort_keys=True).encode()).hexdigest()
        commit=subprocess.check_output(["git","-C",REPO,"rev-parse","HEAD"],text=True).strip()
        log.write("git "+commit+"\n")
        meta=dict(pool=a.pool,queries=inputs[1].stat().st_size//800,scale=100000,k=10,ef=128,seed=20261030,
                  cpu=a.cpu,input_sha256=hashes,sources_and_binaries_sha256=artifacts,binding=binding,commit=commit,
                  compiler=subprocess.check_output(["g++-11","--version"],text=True).splitlines()[0],host=platform.platform(),
                  compile_flags=flags,capacity="N/A (no cache)",touch_eligibility="N/A (no service writers)",
                  raw_directory=str(a.raw))
        dump(a.out/"provenance.json",meta)
        for condition in CONDITIONS:
            receipt=a.out/(condition+"_trace.json")
            expected=[a.raw/(condition+".oracle"),a.raw/(condition+".events")]
            if receipt.is_file():
                done=json.loads(receipt.read_text())
                if done["binding"]==binding and all(f.is_file() and digest(f)==done["files"][f.name] for f in expected):
                    continue
                raise ValueError("Existing trace does not match frozen run: "+condition)
            for binary,controls in [("upstream",[]),("record",["--emit-all"])]:
                run([a.scratch/binary,inputs[0],inputs[1],inputs[3],inputs[4],condition,a.raw,*controls])
            dump(receipt,dict(condition=condition,pool=a.pool,binding=binding,files={f.name:digest(f) for f in expected}))
        run([sys.executable,"-B",HERE/"spec_replay.py","--index",inputs[0],"--attrs",inputs[3],"--deletes",inputs[4],
             "--query-ids",inputs[2],"--raw",a.raw,"--out",a.out])


if __name__=="__main__":main()
