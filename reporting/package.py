"""Build and re-open both experiment releases; every archived byte has a SHA-256 entry."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
from zipfile import ZIP_DEFLATED,ZIP_STORED,ZipFile
from aggregate import REPO,read_json,require

SOURCE_EXT={".py",".sh",".bash",".ps1",".cpp",".cc",".c",".h",".hpp",".patch",".toml"}
FULL_ONLY={".npz",".npy",".events",".oracle",".u32",".so",".bin",".log"}
FORBIDDEN={".fbin",".index",".sqlite",".db",".vhdx",".pyc"}

def live(path):
    if os.name!="nt" or not path.startswith("/"):return Path(path)
    if path.startswith("/mnt/") and path[6]=="/":return Path(path[5].upper()+":/"+path[7:])
    return Path("//wsl.localhost/Ubuntu-22.04"+path)

def hashstream(stream):
    h=hashlib.sha256()
    for block in iter(lambda:stream.read(8<<20),b""): h.update(block)
    return h.hexdigest()

def filehash(p):
    with p.open("rb") as f:return hashstream(f)

def inventory(partial):
    files={}; seals={}; full=set()
    def add(name,file,seal=None,raw=False):
        name=str(name).replace(chr(92),"/")
        require(not name.startswith("/") and ".." not in PurePosixPath(name).parts,"Unsafe output member")
        if name in files:require(files[name].resolve()==file.resolve(),"Conflicting release member "+name)
        if file.is_symlink():raise ValueError("Release must contain regular files: "+str(file))
        if not file.is_file():raise ValueError("Missing release input "+str(file))
        if file.suffix.lower() in FORBIDDEN:raise ValueError("Raw input accidentally selected: "+str(file))
        files[name]=file
        if seal:seals[name]=seal
        if raw or file.suffix.lower() in FULL_ONLY:full.add(name)
    for p in (REPO/"results").rglob("*"):
        if not p.is_file() or any(x.startswith(".") or x=="__pycache__" for x in p.relative_to(REPO).parts):
            continue
        add(p.relative_to(REPO),p)
    for area in ("replay","flat","service","reporting","checks","tools","baselines","work","outputs"):
        for p in (REPO/area).rglob("*"):
            parts=p.relative_to(REPO/area).parts
            if not p.is_file() or any(x.startswith(".") or x=="__pycache__" for x in parts):continue
            if p.suffix.lower() in SOURCE_EXT or (p.name=="README.md" and area not in ("outputs","work")):
                add(p.relative_to(REPO),p)
    for area in ("figures","paper_fill"):
        for p in (REPO/area).glob("*"):
            if p.is_file():add(p.relative_to(REPO),p)
    for name in ("prepare.py","requirements.txt","REPORT.md"):add(name,REPO/name)
    inputs=REPO/"results/G0/inputs"
    from aggregate import csvrows
    packet=REPO.parent/"work/r4_pack_input/RankingContracts_ExperimentPack_R4"
    if (inputs/"provenance.json").is_file():
        for member,seal in read_json(inputs/"provenance.json")["source_packet_member_sha256"].items():
            add("references/"+member,packet/member,seal)
    compare=REPO/"results/G0/anchor/provenance.json"
    if compare.is_file():
        info=read_json(compare)["original_reference"]
        rel="r3_results_ref/E10/paired.csv"
        add("references/"+rel,packet/rel,info["sha256"])
    top=REPO/"results/provenance.json"
    if top.is_file():
        for name,seal in read_json(top).get("r3_reference_sha256",{}).items():
            add(name,packet/name.removeprefix("references/"),seal)
    if (inputs/"input_hashes.csv").is_file():
        for row in csvrows(inputs/"input_hashes.csv"):
            p=live(row["path"])
            if p.suffix==".h":
                add("dependencies/hnswlib-0.8.0/hnswlib/"+p.name,p,row["expected_sha256"])
            if p.suffix==".so":
                add("native/original/"+p.name,p,row["expected_sha256"],True)
    gate=REPO/"results/G0/parity/provenance.json"
    if gate.exists():
        for path,digest in read_json(gate)["binaries"].items():
            p=live(path)
            folder="r4" if p.name.startswith(("tkde_flat","contract_guard_")) else "original"
            add("native/"+folder+"/"+p.name,p,digest,True)
    for exp in ["E20"]:
        dest=REPO/"results"/exp
        if not (dest/"provenance.json").is_file():continue
        prov=read_json(dest/"provenance.json")
        for path,digest in prov["sources_and_binaries_sha256"].items():
            p=live(path)
            if p.name in ("upstream","record"): add("native/E20/"+p.name,p,digest,True)
        raw=live(prov["raw_directory"])
        for condition in ("plain","delete_1pct","attr_lt_5"):
            receipt=dest/(condition+"_trace.json")
            if not receipt.exists():
                if partial:
                    # A failure can interrupt a stream before it receives a seal.
                    for p in raw.glob(condition+".*"):
                        if p.is_file(): add("results/E20/raw_unsealed/"+p.name,p,raw=True)
                    continue
                raise ValueError("Missing sealed native trace "+str(receipt))
            for name,seal in read_json(receipt)["files"].items():add("results/E20/raw/"+name,raw/name,seal,True)
    return files,seals,full

def add_stream(archive,name,path,kind):
    from zipfile import ZipInfo
    info=ZipInfo.from_file(path,name)
    info.compress_type=kind
    # Level 1 keeps the full private release practical while compressing event streams.
    info._compresslevel=1
    h=hashlib.sha256()
    with path.open("rb") as src,archive.open(info,"w",force_zip64=True) as dest:
        for chunk in iter(lambda:src.read(8<<20),b""):
            h.update(chunk);dest.write(chunk)
    return h.hexdigest()

def put_text(z,book,name,text):
    data=text.encode("utf8");z.writestr(name,data,compress_type=ZIP_DEFLATED,compresslevel=6)
    book[name]=hashlib.sha256(data).hexdigest()

def verify(path):
    with ZipFile(path) as z:
        lines=z.read("SHA256SUMS.txt").decode().splitlines()
        expected={line.split("  ",1)[1]:line.split("  ",1)[0] for line in lines}
        require(set(z.namelist())==set(expected)|{"SHA256SUMS.txt"} and len(z.namelist())==len(expected)+1,"Manifest/member mismatch")
        for name,want in expected.items():
            with z.open(name) as src: actual=hashstream(src)
            require(actual==want,"Archive integrity failed: "+name)
    return len(expected)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--full-dir",type=Path,required=True)
    p.add_argument("--compact-dir",type=Path,required=True);p.add_argument("--date",default=dt.datetime.now().strftime("%Y%m%d"))
    p.add_argument("--partial-reason");a=p.parse_args()
    results=REPO/"results"
    if not a.partial_reason:
        for exp in ("E16","E18","E17","E19"):
            require((results/exp/"paired.csv").is_file() and (results/exp/"provenance.json").is_file(),f"Unfinished {exp}")
        require((results/"E20/verification.json").is_file() and (results/"G0/parity/verified.json").is_file(),"Replay and input verification incomplete")
        require(all((REPO/"figures"/f).is_file() for f in ("fig_flat_variants.pdf","fig_heavy_update.pdf")),"Missing requested figures")
    require((results/"hypotheses.csv").is_file() and (REPO/"paper_fill/text_snippets.md").is_file(),"No result-scoped report")
    files,seals,fullonly=inventory(bool(a.partial_reason))
    suffix="_partial" if a.partial_reason else ""
    filename="RankingContracts_results_"+a.date+suffix
    pairs=[(a.full_dir/(filename+".zip"),False),(a.compact_dir/(filename+"_compact.zip"),True)]
    hashes={};result=[]
    for path,compact in pairs:
        path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_name("."+path.name+".partial")
        if path.exists():
            count=verify(path)
            with ZipFile(path) as z:
                previous={v.split("  ",1)[1]:v.split("  ",1)[0] for v in z.read("SHA256SUMS.txt").decode().splitlines()}
                members={n for n in files if not compact or n not in fullonly}
                require(set(previous)==members|{"README_阅读说明.txt"},"Existing release has different members; preserving it")
                for name in members:
                    observed=filehash(files[name])
                    require(observed==previous[name] and (name not in seals or seals[name]==observed),"Current evidence differs from existing release "+name)
                    hashes[name]=observed
                if a.partial_reason:require(a.partial_reason in z.read("README_阅读说明.txt").decode(),"Existing partial reason differs")
            result.append(dict(path=str(path.resolve()),bytes=path.stat().st_size,member_hashes_verified=count,sha256=filehash(path)))
            print(json.dumps(result[-1],ensure_ascii=False),flush=True)
            continue
        require(shutil.disk_usage(path.parent).free>100*2**20,"Insufficient free disk")
        book={}
        with ZipFile(temp,"w",allowZip64=True) as z:
            for name,src in sorted(files.items()):
                if compact and name in fullonly:continue
                kind=ZIP_STORED if src.suffix.lower() in (".npz",".pdf",".zip") else ZIP_DEFLATED
                observed=add_stream(z,name,src,kind)
                require(name not in seals or seals[name]==observed,"Changed sealed release input "+name)
                require(name not in hashes or hashes[name]==observed,"File changed between the two releases "+name)
                hashes[name]=observed;book[name]=observed
            intro=["experiment 排名与执行契约实验"+("（部分交付）" if a.partial_reason else "（正式交付）"),
                   "从 REPORT.md、results/hypotheses.csv 和 paper_fill/text_snippets.md 阅读。各数据表均可回到逐调度结果及原始凭证。",
                   "原始索引、图库和 SQLite 初始库由 G0/inputs 的逐文件 SHA-256 标识。这两份结果 ZIP 均不纳入上述已有输入。",
                   "主机源文件位置仅用于本地复现。代码目录与实验工作树同名。完整/精简包内 SHA256SUMS.txt 覆盖除清单本身之外的所有成员。"]
            if a.partial_reason:intro.append("实验停止原因是 "+a.partial_reason)
            if compact:
                intro+=["","以下文件存于同日完整版。每行列出 SHA-256、字节数和完整版内路径。",
                        *[f"{hashes[n]}  {files[n].stat().st_size}  {n}" for n in sorted(fullonly)]]
            else:intro+=["","完整版保留逐请求 NPZ、原生参考、全部 E20 事件、已部署原生库及过程日志。"]
            put_text(z,book,"README_阅读说明.txt","\n".join(intro)+"\n")
            z.writestr("SHA256SUMS.txt","".join(h+"  "+n+"\n" for n,h in sorted(book.items())),compress_type=ZIP_DEFLATED)
        if compact:require(temp.stat().st_size<=60_000_000,"Compact archive exceeds 60 MB")
        count=verify(temp);temp.replace(path)
        result.append(dict(path=str(path.resolve()),bytes=path.stat().st_size,member_hashes_verified=count,sha256=filehash(path)))
        print(json.dumps(result[-1],ensure_ascii=False),flush=True)
    sums=a.compact_dir/(filename+"_SHA256SUMS.txt")
    sums.write_text("".join(r["sha256"]+"  "+Path(r["path"]).name+"\n" for r in result),encoding="utf8")

if __name__=="__main__":main()
