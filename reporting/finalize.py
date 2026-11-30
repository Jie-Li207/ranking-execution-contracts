"""Task-local experiment release supervisor; honors all gates without scheduling system tasks."""
import argparse
import datetime as dt
import hashlib
import json
import math
import msvcrt
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from aggregate import REPO,HERE,csvrows,digest,read_json,require

WORK=REPO.parent/"work/results_finalizer"
OUT=REPO/"results"
EXPECTED={"G0/anchor":5,"E16":46,"E18":12,"E17":12,"E19":21}

def now():return dt.datetime.now(dt.timezone.utc).isoformat()

def write(path,obj):
    tmp=path.with_suffix(".new");tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf8");tmp.replace(path)

def event(state,**fields):
    obj=dict(stage=state,utc=now(),**fields)
    write(WORK/"status.json",obj)
    with (WORK/"events.log").open("a",encoding="utf8") as f:f.write(json.dumps(obj,ensure_ascii=False)+"\n")
    print(state,flush=True)

def run(name,cmd):
    args=list(map(str,cmd))
    with (WORK/"commands.log").open("a",encoding="utf8") as f:f.write(now()+" "+subprocess.list2cmdline(args)+"\n")
    with (WORK/(name+".log")).open("a",encoding="utf8") as f:subprocess.run(args,cwd=REPO.parent,stdout=f,stderr=subprocess.STDOUT,check=True)

def waiting():
    needed=[OUT/"G0/parity/verified.json",OUT/"E20/verification.json",OUT/"G0/inputs/input_status.json"]
    needed.extend(OUT/s/"provenance.json" for s in EXPECTED)
    return [str(p.relative_to(REPO)) for p in needed if not p.is_file()]

def blockers():
    runpaths=[OUT/"G0/anchor/run/raw",OUT/"G0/parity",OUT/"E20",*[OUT/s/("runs/10000000/raw" if s=="E19" else "runs/1000000/raw") for s in EXPECTED if s!="G0/anchor"]]
    names=("verification_failed.json","BLOCKING_MISMATCH.json","H8_blocking_witness.csv")
    paths=[p/n for p in runpaths for n in names]+[OUT/"E16/H8_blocking_witness.csv"]
    return [str(p.relative_to(REPO)) for p in paths if p.is_file()]

def gate():
    require(not blockers(),"A blocking witness exists")
    basis={}
    for exp,rows in EXPECTED.items():
        dest=OUT/exp;provenance=read_json(dest/"provenance.json")
        raw=dest/("run" if exp=="G0/anchor" else "runs/10000000" if exp=="E19" else "runs/1000000")
        for name,key in [("completed.json","completed_sha256"),("provenance.json","raw_provenance_sha256")]:
            require(digest(raw/name)==provenance[key],"Aggregation seal differs for "+exp+"/"+name)
        ns=read_json(raw/"completed.json")["schedules"]
        require(len(csvrows(dest/"paired.csv"))==rows and provenance["hash_verified_receipts"]==rows*ns,"Incomplete registered grid "+exp)
        for name,sha in provenance["result_csv_sha256"].items(): require(digest(dest/name)==sha,"Modified aggregate: "+exp+"/"+name)
        basis[exp]=digest(dest/"provenance.json")
    for stage,filename,field in [("E20","verification.json","evidence"),("G0/parity","verified.json","hashes")]:
        receipt=read_json(OUT/stage/filename)
        for name,seal in receipt[field].items():require(digest(OUT/stage/name)==seal,"Changed review gate "+stage+"/"+name)
        basis[stage]=digest(OUT/stage/filename)
    require(not read_json(OUT/"G0/inputs/input_status.json")["failures"],"Sealed input mismatch")
    return basis

def plot_qa():
    from PIL import Image
    metrics={}
    for name in ("fig_flat_variants","fig_heavy_update"):
        pdf=REPO/"figures"/(name+".pdf");target=WORK/name
        run(name+"_render",["pdftoppm","-f","1","-l","1","-r","150","-png","-singlefile",pdf,target])
        xml=target.with_suffix(".html")
        run(name+"_text",["pdftotext","-bbox",pdf,xml])
        page,=ET.parse(xml).getroot().findall(".//{*}page")
        w,h=float(page.get("width")),float(page.get("height"))
        require(abs(w-252)<.75 and h>150,"Figure is not a 3.5-inch single-column page")
        words=page.findall(".//{*}word");require(len(words)>20,"No usable figure labels")
        for word in words:
            require(float(word.get("xMin"))>=-.2 and float(word.get("yMin"))>=-.2 and
                    float(word.get("xMax"))<=w+.2 and float(word.get("yMax"))<=h+.2,"Clipped PDF label "+str(word.text))
        with Image.open(target.with_suffix(".png")) as image:
            require(image.width>450 and image.height>700,"Incorrect raster dimensions")
            image.convert("RGB").getextrema()
            metrics[name]=dict(pdf_sha256=digest(pdf),width_pt=w,height_pt=h,raster=image.size,word_boxes_in_page=len(words))
    write(REPO/"figures/provenance.json",dict(verified=metrics,source=digest(HERE/"figures.py"),
          paper_style_sha256=digest(REPO/"baselines/service/paper_style.py"),tables={e:digest(OUT/e/"paired.csv") for e in ("E16","E17")}))
    commands=[subprocess.list2cmdline([sys.executable,"-B",str(HERE/"figures.py"),e]) for e in ("E16","E17")]
    git=subprocess.check_output(["git","-C",REPO,"rev-parse","HEAD"],text=True).strip()
    (REPO/"figures/cmd.txt").write_text("\n".join(commands)+"\nGit "+git+"\n")

def report_qa():
    rows=csvrows(OUT/"hypotheses.csv")
    require([r["hypothesis"] for r in rows]==["H"+str(i) for i in range(7,15)],"Incomplete hypothesis list")
    require(all(r["verdict"] in ("成立","不成立","无法判定") and r["csv_rows"] for r in rows),"Unreferenced or invalid verdict")
    texts=[REPO/"REPORT.md",REPO/"paper_fill/text_snippets.md",REPO/"paper_fill/tab_service.tex",REPO/"paper_fill/tab_state.tex"]
    lengths={}; count=0
    for file in texts:
        content=file.read_text(encoding="utf8");matches=re.findall(r"(results/[^\s，。；、|（）;]+?\.csv) L(\d+)",content)
        require(matches,"No linked CSV rows in "+str(file))
        for path,line in matches:
            if path not in lengths:lengths[path]=len(csvrows(REPO/path))+1
            require(2<=int(line)<=lengths[path],"Unresolved data-row reference "+path+":"+line)
        count+=len(matches)
    return dict(csv_references_checked=count,report_sha256=digest(REPO/"REPORT.md"),hypothesis_sha256=digest(OUT/"hypotheses.csv"))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--full-dir",type=Path,required=True)
    p.add_argument("--compact-dir",type=Path,required=True);p.add_argument("--wait",action="store_true");a=p.parse_args()
    WORK.mkdir(parents=True,exist_ok=True)
    lock=(WORK/"run.lock").open("a+b")
    if lock.tell()==0:lock.write(b"\0");lock.flush()
    lock.seek(0)
    try: msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:raise SystemExit("Another experiment finalizer holds the task-local lock")
    try:
        prior=None
        while True:
            failures=blockers()
            if failures: raise ValueError("Explicit correctness witness: "+str(failures))
            absent=waiting()
            if not absent:break
            if absent!=prior:event("waiting_for_verified_stages",missing=absent);prior=absent
            if not a.wait:raise RuntimeError("Upstream results pending; use --wait for task-local supervision")
            time.sleep(30)
        prepared=WORK/"ready_to_package.json"
        if not prepared.is_file():
            # The anchor's initial comparison was available on Windows immediately. Repeat the
            # published aggregate in the pinned baseline environment once the last service job exits.
            previous=csvrows(OUT/"G0/anchor/anchor_comparison.csv")
            code="/mnt/"+REPO.drive[0].lower()+REPO.as_posix()[2:]+"/reporting/aggregate.py"
            event("rechecking_anchor_in_original_python")
            run("g0_original_python",["wsl","-d","Ubuntu-22.04","--","env","PYTHONDONTWRITEBYTECODE=1",
                "OPENBLAS_NUM_THREADS=1","OMP_NUM_THREADS=1","/var/tmp/tkde-service-py/bin/python","-B",code,"G0"])
            current=csvrows(OUT/"G0/anchor/anchor_comparison.csv")
            require(len(previous)==len(current)==3,"Incomplete cross-runtime anchor")
            for before,after in zip(previous,current):
                require(before.keys()==after.keys(),"Cross-runtime anchor columns differ")
                for name,expected in before.items():
                    if expected==after[name]:continue
                    require(math.isclose(float(expected),float(after[name]),rel_tol=2e-14,abs_tol=1e-15),
                            "Original Python/NumPy yielded different anchor statistics: "+name)
        event("checking_stage_receipts")
        binding=gate()
        if prepared.exists():
            old=read_json(prepared);require(old["binding"]==binding,"Sealed upstream evidence changed")
            for name,seal in old["outputs"].items():require(digest(REPO/name)==seal,"Prepared release output changed: "+name)
            date=old["date"]
        else:
            event("rendering_and_checking_figures")
            for e in ("E16","E17"):run("figures_"+e,[sys.executable,"-B",HERE/"figures.py",e])
            plot_qa()
            event("preparing_report");run("report",[sys.executable,"-B",HERE/"report.py"])
            audit=report_qa()
            paths=[REPO/"REPORT.md",OUT/"hypotheses.csv",OUT/"provenance.json",OUT/"cmd.txt",
                   *sorted((REPO/"figures").glob("*")),*sorted((REPO/"paper_fill").glob("*"))]
            date=dt.datetime.now().strftime("%Y%m%d")
            write(prepared,dict(binding=binding,date=date,outputs={p.relative_to(REPO).as_posix():digest(p) for p in paths if p.is_file()},report_audit=audit))
        event("packaging_and_reopening_both_archives")
        run("package",[sys.executable,"-B",HERE/"package.py","--date",date,"--full-dir",a.full_dir,"--compact-dir",a.compact_dir])
        archives=[a.full_dir/f"RankingContracts_results_{date}.zip",a.compact_dir/f"RankingContracts_results_{date}_compact.zip"]
        external=archives[1].parent/f"RankingContracts_results_{date}_SHA256SUMS.txt"
        seals={name:sha for sha,name in (line.split("  ",1) for line in external.read_text().splitlines())}
        for f in archives:require(digest(f)==seals[f.name],"Published ZIP SHA-256 mismatch")
        event("complete",archives=[dict(path=str(f.resolve()),bytes=f.stat().st_size,sha256=seals[f.name]) for f in archives],
              sha256sums=str(external.resolve()))
    except Exception as exc:
        event("stopped_without_publishing_partial",error=f"{type(exc).__name__}: {exc}");raise
    finally:lock.close()

if __name__=="__main__":main()
