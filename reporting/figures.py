"""Render experiment figures from complete tables using the supplied paper style."""
import argparse
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from aggregate import REPO,csvrows,digest

style_file=REPO/"baselines/service/paper_style.py"
if digest(style_file)!="2b82e5064c7d646245f08c300b6bad2dd5cc081af2d961a1c79f3bd83559613f":
    raise ValueError("Figure style differs from the experiment packet")
sys.path.insert(0,str(style_file.parent))
import paper_style as style

MARK={"none":("#777777","x","--"),"global":("#171717","+","--"),"flat8":(style.BASE,"s","-"),
      "flat32g":("#A44B00","v","--"),"flat32o":("#B86C50","D","-"),"flatSg":("#04755A","^","--"),
      "flatSo":("#237E64","P","-"),"compact":(style.MAIN,"o","-"),"compactNT":("#6D46A2","D","-"),
      "beam":("#315674","^","-")}

def series(ax,rows,p,capacity,updates,metric,positions=None):
    subset=[r for r in rows if r["policy"]==p and (capacity is None or r["guard_capacity"]==capacity) and r["status"]=="verified"]
    vals={int(r["append_per_txn"]):r for r in subset}
    x=[i for i,u in enumerate(updates) if u in vals]
    if not x:return
    matches=[vals[updates[i]] for i in x]
    y=np.array([float(r[metric]) for r in matches])
    color,marker,ls=MARK[p]
    if capacity=="default": ls="--"
    label=p+((" D" if capacity=="default" else " S") if capacity else "")
    kwargs=dict(color=color,marker=marker,linestyle=ls,alpha=.95,label=label,markeredgewidth=.45,linewidth=1.0,markersize=3.5)
    pos=np.asarray(x) if positions is None else np.asarray(positions)[x]
    if metric=="speedup_vs_full":
        low=np.array([float(r["ci_full_lo"]) for r in matches]); high=np.array([float(r["ci_full_hi"]) for r in matches])
        ax.errorbar(pos,y,yerr=[np.maximum(0,y-low),np.maximum(0,high-y)],capsize=1.7,elinewidth=.62,**kwargs)
    else: ax.plot(pos,y,**kwargs)

def finish(ax,x,labels,ncol=3):
    ax.set_xticks(x,labels)
    ax.margins(x=.13)
    ax.set_xlabel("Appends per transaction")
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.015),ncol=ncol,fontsize=6,columnspacing=.9,
              labelspacing=.32,handlelength=1.5,handletextpad=.3,borderaxespad=0)

def save(fig,path):
    with matplotlib.rc_context({"savefig.bbox":None}):
        fig.savefig(path,bbox_inches=None,metadata={"Creator":"experiment result figure generator"})
    plt.close(fig)

def flat(rows,path):
    fig,axes=plt.subplots(3,1,figsize=(style.COL,6.65))
    fig.subplots_adjust(top=.915,bottom=.105,left=.18,right=.965,hspace=1.05)
    core=[r for r in rows if r["budget_mib"]=="64"]; anchor=[r for r in rows if r["budget_mib"]=="16"]; us=[16,64,256]
    choices=[("none",None),("global",None),("flat8",None),("flat32g",None),("flat32o",None),("flatSg",None),("flatSo",None)]
    for i,(p,cap) in enumerate(choices):
        series(axes[0],core,p,cap,us,"speedup_vs_full",np.arange(3)+(i-3)*.045)
    guards=[(p,c) for p in ("compact","compactNT") for c in ("default","sized")]
    for i,(p,c) in enumerate(guards):
        series(axes[1],core,p,c,us,"speedup_vs_full",np.arange(3)+(i-1.5)*.045)
    for i,(p,c) in enumerate([("flatSo",None),("beam","default"),("beam","sized"),*guards]):
        series(axes[2],anchor,p,c,[16],"speedup_vs_full",[(i-3)*.023])
    for i,(ax,group,legend_cols) in enumerate(zip(axes,["64 MiB · Flat","64 MiB · guard","16 MiB · anchor"],[4,2,4])):
        ax.axhline(1,color=style.MUTED,lw=.6,zorder=0)
        ax.set_ylabel("Speedup vs global")
        if i==2: ax.set_xlim(-.15,.15)
        finish(ax,range(3) if i<2 else [0],us if i<2 else [16],legend_cols)
        ax.set_xlabel("Appends per transaction ("+group+")")
    fig.text(.18,.018,"D = default capacity. S = formula-sized capacity.",fontsize=6.1,color=style.INK2)
    save(fig,path)

def heavy(rows,path):
    fig,axes=plt.subplots(3,1,figsize=(style.COL,6.4))
    fig.subplots_adjust(top=.915,bottom=.065,left=.20,right=.96,hspace=.96)
    policies=["none","global","flat32o","flatSo","compact","compactNT"]
    for i, (ax,metric,label) in enumerate(zip(axes,["hit_pct","p95_ms","writer_wall_pct"],
                                              ["Cache hits (%)","Reader p95 (ms)","Writer / wall (%)"])):
        for j,p in enumerate(policies):
            series(ax,rows,p,None,[1024,4096],metric,np.arange(2)+(j-2.5)*.022)
        ax.set_ylabel(label)
        if i==2: ax.axhline(50,color=style.MUTED,ls=":",lw=.8,zorder=0)
        finish(ax,[0,1],["1,024","4,096"],3)
    save(fig,path)

def main():
    p=argparse.ArgumentParser();p.add_argument("experiment",choices=("E16","E17"));a=p.parse_args()
    source=REPO/"results"/a.experiment/"paired.csv"
    rows=csvrows(source);style.apply()
    dest=REPO/"figures";dest.mkdir(exist_ok=True)
    if a.experiment=="E16": flat(rows,dest/"fig_flat_variants.pdf")
    else: heavy(rows,dest/"fig_heavy_update.pdf")

if __name__=="__main__":main()
