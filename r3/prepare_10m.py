"""Build, seal and resume the single native 10M snapshot and Windows-CUDA exact reference."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time

from e13.coverage import ensure_prior_complete

ROWS=10_000_000
CAPACITY=10_016_384
SEED=20261030
HERE=Path(__file__).resolve().parent
SESSION=HERE.parent
PRIOR=SESSION/"work"
DEST=SESSION/"outputs/RankingContracts_R3/results/E13"
ARTIFACTS=Path(os.environ.get("R3_STORAGE", SESSION/"work/large")).resolve()
INDEX=ARTIFACTS/"index/t2i_10000000_20261030.index"
BASE=ARTIFACTS/"input/t2i_10016384.fbin"
SOURCE=HERE/"build_prefix.cpp"
INDEX_HEADER=struct.Struct("<6QiI3QdQ")

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(8<<20),b""): h.update(b)
    return h.hexdigest()

def readj(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def establish(path,obj):
    """Publish a stable identity. Never replace a previously accepted identity."""
    if path.is_file():
        if readj(path)!=obj: raise ValueError(f"Sealed identity changed: {path}")
        return
    new=path.with_name(path.name+".partial")
    new.write_text(json.dumps(obj,indent=2)+"\n",encoding="utf8")
    new.replace(path)

def linux(path):
    p=Path(path).resolve()
    return subprocess.check_output(["wsl.exe", "-d", "Ubuntu-22.04", "--", "wslpath", "-u", str(p)], text=True).strip()

def check_index(path,rows,capacity):
    """Scan bytes once to hash the snapshot and verify every internal→external label."""
    import numpy as np
    h=hashlib.sha256()
    with path.open("rb") as f:
        raw=f.read(INDEX_HEADER.size)
        offset,max_count,count,stride,label,data,maxlev,entry,mmax,m0,m,mult,ef=INDEX_HEADER.unpack(raw)
        if (offset,max_count,count,mmax,m0,m,ef)!=(0,capacity,rows,16,32,16,200):
            raise ValueError(f"Unexpected serialized HNSW parameters: {path}")
        if (data,label,stride)!=(132,932,940) or maxlev<0 or entry>=rows or not math.isclose(mult,1/math.log(16),rel_tol=1e-12):
            raise ValueError(f"Unexpected inner-product float32 / label layout: {path}")
        h.update(raw)
        for first in range(0,rows,8192):
            n=min(8192,rows-first); buf=f.read(n*stride)
            if len(buf)!=n*stride: raise EOFError(path)
            h.update(buf)
            ids=np.ndarray(shape=(n,),dtype="<u8",buffer=buf,offset=label,strides=(stride,))
            if not np.array_equal(ids,np.arange(first,first+n,dtype=np.uint64)):
                raise ValueError("Snapshot labels must equal internal IDs for the original optimistic service adapter")
        # Validate the serialized upper-level section and its endpoint while it is hot.
        tail=f.read()
        h.update(tail)
    upper_size=4+16*4
    view=memoryview(tail); off=0; actual_max=0
    for _ in range(rows):
        size,=struct.unpack_from("<I",view,off)
        if size%upper_size: raise ValueError("Malformed upper-layer allocation")
        actual_max=max(actual_max,size//upper_size)
        off+=size+4
    if off!=len(view) or actual_max!=maxlev: raise ValueError("Upper-layer tail or max level differs")
    return dict(snapshot_sha256=h.hexdigest(),bytes=path.stat().st_size,serialized_rows=count,capacity=max_count,
                stride=stride,label_offset=label,data_offset=data,maxlevel=maxlev,entrypoint_internal_id=entry,
                label_identity_count=rows,upper_level_bytes=len(view))

def source_inputs():
    sealed=readj(DEST/"source_prefix/download.json")
    local=readj(BASE.with_suffix(".download.json"))
    if local!=sealed or (sealed["rows"],sealed["bytes"])!=(CAPACITY,8+CAPACITY*800): raise ValueError("Source receipt differs")
    with BASE.open("rb") as f:
        if struct.unpack("<II",f.read(8))!=(1_000_000_000,200): raise ValueError("Source fbin header differs")
    if BASE.stat().st_size!=sealed["bytes"] or digest(BASE)!=sealed["sha256"]: raise ValueError("Source bytes differ")
    return sealed["sha256"]

def verify_gt(npz,metadata,ids):
    import numpy as np
    m=readj(metadata)
    if (m["query_pool"],m["queries"],m["scale"],m["append"],m["epochs"])!=("confirm",2048,ROWS,0,1):
        raise ValueError("Exact reference parameters differ")
    if Path(m["base"]).resolve()!=BASE.resolve() or Path(m["query_source"]).resolve()!=(PRIOR/"data/queries.fbin").resolve():
        raise ValueError("Exact reference input paths differ")
    if m["implementation_sha256"]!=digest(HERE/"exact_top10.py") or not m["device"].startswith("cuda"):
        raise ValueError("Exact-reference implementation or device differs")
    with np.load(npz,allow_pickle=False) as data:
        gold=data["top10"]; q=data["query_ids"]
        if gold.shape!=(1,2048,10) or not np.array_equal(q,ids) or not np.issubdtype(gold.dtype,np.integer):
            raise ValueError("Exact reference shape / row order differs")
        if gold.min()<0 or gold.max()>=ROWS or np.any(np.diff(np.sort(gold,axis=2),axis=2)==0):
            raise ValueError("Invalid exact top-10 labels")
    return dict(npz_sha256=digest(npz),metadata_sha256=digest(metadata),query_count=2048,k=10)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distro",required=True)
    args=parser.parse_args()
    ensure_prior_complete()
    evidence=DEST/"build"; evidence.mkdir(parents=True,exist_ok=True)
    import msvcrt
    lockfile=SESSION/"work/r3_build/e13_prepare.lock"
    lockfile.parent.mkdir(exist_ok=True,parents=True)
    guard=lockfile.open("a+b")
    if guard.tell()==0: guard.write(b"\0");guard.flush()
    guard.seek(0)
    try: msvcrt.locking(guard.fileno(),msvcrt.LK_NBLCK,1)
    except OSError: raise SystemExit("A 10M build/ground-truth preparation is already running")
    git=subprocess.check_output(["git","-C",HERE,"rev-parse","HEAD"],text=True).strip()
    git_args=subprocess.list2cmdline([sys.executable,*sys.argv])
    cmdlog=evidence/"cmd.txt"
    def note(s):
        with cmdlog.open("a",encoding="utf8") as f: f.write(s+"\n")
    def run(cmd,log):
        cmd=list(map(str,cmd))
        note(subprocess.list2cmdline(cmd))
        with (evidence/log).open("a",encoding="utf8") as f:
            subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
    note(f"launch {time.strftime('%Y-%m-%dT%H:%M:%S%z')} git={git}\n"+git_args)
    base_sha=source_inputs()
    header_dir=PRIOR/"hnswlib-0.8.0/hnswlib"
    header_sha={p.name:digest(p) for p in sorted(header_dir.glob("*.h"))}
    historical=readj(DEST.parent/"E15/provenance.json")["sources_and_binaries_sha256"]
    expected={Path(k).name:v for k,v in historical.items() if "/hnswlib-0.8.0/hnswlib/" in k}
    if len(expected)!=7 or header_sha!=expected:
        raise ValueError("Unmodified hnswlib 0.8.0 headers differ")
    exe=SESSION/"work/r3_build/e13_native_builder"; exe.parent.mkdir(exist_ok=True,parents=True)
    flags=["-std=c++17","-O3","-march=native","-pthread"]
    wsl=["wsl","-d",args.distro,"--"]
    intent=evidence/"build_identity.json"; frozen=evidence/"snapshot.json"
    if not intent.exists() and (INDEX.exists() or Path(str(INDEX)+".state").exists()):
        raise ValueError("Existing graph lacks its original build identity")
    params=dict(rows=ROWS,capacity=CAPACITY,dimension=200,metric="inner_product",M=16,efConstruction=200,
                seed=SEED,threads=1,checkpoint_stride=4_000_000,distro=args.distro,fbin_sha256=base_sha,
                source_sha256=digest(SOURCE),header_sha256=header_sha,flags=flags)
    if intent.exists():
        saved=readj(intent)
        if any(saved.get(k)!=v for k,v in params.items()): raise ValueError("Build parameters, source or input changed")
    sealed_index=INDEX.is_file() and frozen.is_file() and intent.is_file()
    if not intent.exists() or (not exe.is_file() and not sealed_index):
        tmp=exe.with_suffix(".new")
        run(wsl+["g++",*flags,"-I"+linux(header_dir.parent),linux(SOURCE),"-o",linux(tmp)],"compile.log")
        if intent.exists() and digest(tmp)!=saved["builder_sha256"]: raise ValueError("Rebuilt binary differs")
        tmp.replace(exe)
    params["builder_sha256"]=digest(exe) if exe.is_file() else saved["builder_sha256"]
    establish(intent,params)
    INDEX.parent.mkdir(exist_ok=True,parents=True)
    if frozen.exists() and not INDEX.exists(): raise ValueError("Sealed snapshot is missing")
    if not INDEX.exists():
        state=Path(str(INDEX)+".state")
        checkpoint=Path(str(INDEX)+".checkpoint.4000000")
        checkpoint_receipt=evidence/"checkpoint_4000000.json"
        # Both the 4M checkpoint and final partial snapshot coexist during final publication.
        # The pinned layout requires at least 940 row bytes + 4 upper-allocation length bytes per row.
        minimum=0
        for p,n in [(checkpoint,4_000_000),(Path(str(INDEX)+".partial"),ROWS)]:
            present=p.stat().st_size if p.exists() else 0
            minimum+=max(0,INDEX_HEADER.size+944*n-present)
        available=shutil.disk_usage(INDEX.parent).free
        note(f"index filesystem available={available} minimum_additional_bytes={minimum}")
        if available<minimum:
            raise OSError("Insufficient disk even for the lower bound of the 4M checkpoint and 10M snapshot")
        if not state.is_file():
            if checkpoint_receipt.exists(): raise ValueError("Sealed RNG checkpoint is missing")
            run(wsl+[linux(exe),linux(BASE),linux(INDEX),str(ROWS),"4000000","4000000"],"build.log")
        rng=state.read_text().split()
        if len(rng)!=4 or [int(x) for x in rng[:2]]!=[ROWS,4_000_000]:
            raise ValueError("Saved source offset or RNG checkpoint differs")
        ck=check_index(checkpoint,4_000_000,CAPACITY)
        establish(checkpoint_receipt,dict(**ck,state_sha256=digest(state),identity_sha256=digest(intent)))
        run(wsl+[linux(exe),linux(BASE),linux(INDEX),str(ROWS),"4000000","0"],"build.log")
    verified=check_index(INDEX,ROWS,CAPACITY)
    graph=dict(**params,**{k:v for k,v in verified.items() if k not in params},snapshot=str(INDEX),
               internal_ids="source-order insertion; checked every stored label",identity_sha256=digest(intent))
    if frozen.is_file():
        prior=readj(frozen)
        if any(prior.get(k)!=v for k,v in graph.items()): raise ValueError("Sealed snapshot/identity mismatch")
    else:
        establish(frozen,dict(**graph,git=git,completed_unix=time.time()))
    note("verified existing-or-new native snapshot sha256="+graph["snapshot_sha256"])
    data=PRIOR/"data"; queries=data/"queries.fbin"; idfile=data/"confirm_ids.txt"
    with queries.open("rb") as f:
        if struct.unpack("<II",f.read(8))!=(100000,200): raise ValueError("Official query header differs")
    ids=list(map(int,idfile.read_text().split()))
    query_sha=digest(queries); id_sha=digest(idfile)
    if query_sha!="4b9aabc321ca42a674d5854d1f95347deb902c489c7b49b34e38960f60dad784": raise ValueError("Query fbin changed")
    expected_ids=sorted(range(100000),key=lambda i:hashlib.sha256(str(i).encode("ascii")).digest())[256:2304]
    if ids!=expected_ids: raise ValueError("Confirmation query manifest changed")
    exact=SESSION/"work/r3_exact"; exact.mkdir(exist_ok=True)
    outputs=[exact/"confirm_10000000.npz",exact/"confirm_10000000.json"]
    exact_intent=evidence/"exact_identity.json"; exact_receipt=evidence/"ground_truth.json"
    identity=dict(fbin_sha256=base_sha,query_source_sha256=query_sha,query_ids_sha256=id_sha,
                  snapshot_sha256=graph["snapshot_sha256"],scale=ROWS,pool="confirm",queries=2048,k=10,
                  implementation_sha256=digest(HERE/"exact_top10.py"),device="cuda")
    if any(p.exists() for p in outputs) and not exact_intent.exists():
        raise ValueError("Existing ground truth lacks its original sealed input identity")
    establish(exact_intent,identity)
    if exact_receipt.exists() and not all(p.exists() for p in outputs): raise ValueError("Sealed ground truth is missing")
    if not all(p.exists() for p in outputs):
        staging=exact/"e13_staging"; staging.mkdir(exist_ok=True)
        previous=SESSION/"outputs/service/service.py"
        run([sys.executable,"-B",HERE/"exact_top10.py","--phase","confirm","--base",BASE,"--queries",queries,
             "--prior-service",previous,"--scale",str(ROWS),"--device","cuda","--out",staging],"exhaustive.log")
        verify_gt(staging/outputs[0].name,staging/outputs[1].name,ids)
        for p in outputs:
            new=staging/p.name
            if p.exists():
                if digest(p)!=digest(new): raise ValueError(f"Unsealed partial output differs: {p}")
            else: new.replace(p)
    checked=verify_gt(*outputs,ids)
    if checked["k"] != identity["k"] or checked["query_count"] != identity["queries"]:
        raise ValueError("Verified query count or top-k differs from the frozen exact-reference identity")
    establish(exact_receipt,identity | checked)
    note("verified existing-or-new exact reference sha256="+checked["npz_sha256"])
    print(graph["snapshot_sha256"],checked["npz_sha256"],flush=True)

if __name__=="__main__": main()
