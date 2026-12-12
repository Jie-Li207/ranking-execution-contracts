"""Check evidence locations and optionally compile the generated snippets in IEEEtran."""
import argparse
import csv
import re
import shutil
import subprocess
from pathlib import Path
from evidence import rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument("bundle",type=Path)
    p.add_argument("--tex-scratch",type=Path)
    args=p.parse_args();root=args.bundle.resolve();fill=root/"paper_fill"
    pair=re.compile(r"\u0060?((?:results|paper_fill)/[\w./-]+\.csv)\u0060? L(\d+(?:[–-]\d+)?(?:, \d+(?:[–-]\d+)?)*)")
    supported=0;registry={}
    for file in [root/"REPORT.md",fill/"text_snippets.md",*sorted(fill.glob("*.tex"))]:
        for path,loc in pair.findall(file.read_text(encoding="utf-8")):
            if path not in registry:registry[path]={r.line for r in rows(root,path)}
            for token in loc.split(", "):
                ends=list(map(int,re.split("[–-]",token)))
                if min(ends)<2 or max(ends)<min(ends) or not set(range(ends[0],ends[-1]+1))<=registry[path]:
                    raise ValueError((file,path,loc))
                supported+=1
    print(f"Validated {supported} evidence line references or ranges in {len(registry)} CSV files")
    if not args.tex_scratch:return
    dest=args.tex_scratch.resolve();dest.mkdir(exist_ok=True,parents=True)
    inputs=[]
    for file in sorted(fill.glob("e*.tex")):
        shutil.copyfile(file,dest/file.name)
        inputs.append(r"\input{"+file.name+"}")
    figure_env=fill/"service_figures.tex"
    if figure_env.exists():
        shutil.copyfile(figure_env,dest/figure_env.name)
        (dest/"figures").mkdir(exist_ok=True)
        for p in re.findall(r"\{(figures/[\w.-]+\.pdf)\}",figure_env.read_text(encoding="utf-8")):
            shutil.copyfile(root/p,dest/p)
        inputs.append(r"\input{"+figure_env.name+"}")
    body=[r"\documentclass[journal]{IEEEtran}",r"\usepackage{booktabs,graphicx}",r"\begin{document}",
          r"\noindent\mbox{}\par",*inputs,r"\clearpage",r"\end{document}"]
    (dest/"check.tex").write_text("\n".join(body)+"\n",encoding="utf-8")
    exe=shutil.which("pdflatex")
    if not exe: raise RuntimeError("pdflatex unavailable")
    subprocess.run([exe,"-interaction=nonstopmode","-halt-on-error","check.tex"],cwd=dest,
        stdout=(dest/"console.log").open("w"),stderr=subprocess.STDOUT,check=True)
    log=(dest/"check.log").read_text(encoding="utf-8",errors="replace")
    if "Overfull \\hbox" in log:raise ValueError("IEEEtran table width exceeded")
    raster=shutil.which("pdftoppm")
    if not raster:raise RuntimeError("pdftoppm unavailable")
    subprocess.run([raster,"-png","-r","120","check.pdf","render"],cwd=dest,check=True)
    print("Compiled and rendered",len(inputs),"IEEEtran snippet files")


if __name__=="__main__":main()
