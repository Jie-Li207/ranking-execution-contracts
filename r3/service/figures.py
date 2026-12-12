"""R3 figures from completed measured CSVs."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import paper_style as style


POLICIES={
    'none':('Fresh',style.INK,'x'),'global':('Global',style.MUTED,'+'),
    'footprint':('Flat',style.BASE,'s'),'beam_optimistic':('Beam',style.MAIN,'o'),
    'compact_beam_optimistic':('Compact',style.MID,'^'),'geometric':('Geometric','#6c5990','v'),
    'semantic98':('Semantic .98','#467771','D'),'semantic95':('Semantic .95','#765d46','P'),
    'delta_merge':('Delta merge','#a34d68','*')}


def load(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return [r for r in csv.DictReader(f) if r['status']=='verified']


def render_budget(rows,dest):
    fig,axes=plt.subplots(3,1,figsize=(style.COL,4.8),sharex=True)
    handles=[]; labels=[]
    for ax,u in zip(axes,(16,64,256)):
        for p,(name,col,marker) in POLICIES.items():
            points=sorted((r for r in rows if int(r['append_per_txn'])==u and r['policy']==p),
                          key=lambda r:int(r['budget_mib']))
            if not points: continue
            if p=='compact_beam_optimistic': name=points[0]['compact_variant']
            x=[int(r['budget_mib']) for r in points]
            y=[float(r['speedup_vs_full']) for r in points]
            lo=[float(r['ci_full_lo']) for r in points]
            hi=[float(r['ci_full_hi']) for r in points]
            ax.fill_between(x,lo,hi,color=col,alpha=.10,linewidth=0)
            artist,=ax.plot(x,y,color=col,marker=marker,label=name,
                            markeredgecolor=col,markersize=3,linewidth=1.1)
            if name not in labels: handles.append(artist); labels.append(name)
        ax.set_xscale('log',base=2)
        ax.set_title(f'{u} appends per transaction',loc='left',pad=1)
        ax.axhline(1,color=style.MUTED,linestyle=':',linewidth=.6,zorder=0)
    axes[1].set_ylabel('Speedup relative to global')
    axes[-1].set_xticks([16,32,64,128],labels=['16','32','64','128'])
    axes[-1].set_xlabel('Cache budget (MiB)')
    fig.subplots_adjust(left=.17,right=.965,top=.86,bottom=.10,hspace=.51)
    style.legend_above(fig,handles,labels,ncol=3,y=.91)
    fig.savefig(dest)
    plt.close(fig)


def render_tradeoff(rows,dest):
    fig,axes=plt.subplots(2,1,figsize=(style.COL,4.2),sharex=True)
    handles=[]; labels=[]
    for ax,scale in zip(axes,(100000,1000000)):
        for p,(name,col,marker) in POLICIES.items():
            q=[r for r in rows if int(r['scale'])==scale and r['policy']==p]
            if not q: continue
            if p=='compact_beam_optimistic': name=q[0]['compact_variant']
            x=[float(r['id_drift_pct']) for r in q]
            y=[float(r['speedup_vs_full']) for r in q]
            artist=ax.scatter(x,y,marker=marker,color=col,label=name,s=18,linewidths=.85,alpha=.8,
                              facecolors='none' if marker not in ('x','+') else col,
                              clip_on=False)
            if name not in labels: handles.append(artist); labels.append(name)
        ax.axvline(0,color=style.MUTED,linestyle=':',linewidth=.7,zorder=0)
        ax.axhline(1,color=style.MUTED,linestyle=':',linewidth=.7,zorder=0)
        ax.set_title('100k vectors' if scale==100000 else '1M vectors',loc='left',pad=2)
        ax.set_xscale('symlog',linthresh=.01)
        ax.set_xlim(left=-.002)
        ax.set_ylabel('Speedup vs. global')
    axes[-1].set_xlabel('Ordered top-10 ID drift (% of requests)')
    fig.subplots_adjust(left=.16,right=.96,top=.78,bottom=.13,hspace=.42)
    style.legend_above(fig,handles,labels,ncol=3,y=.82)
    fig.savefig(dest)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind',choices=('budget','tradeoff'))
    p.add_argument('csv',type=Path); p.add_argument('out',type=Path)
    args=p.parse_args()
    style.apply()
    matplotlib.rcParams['savefig.bbox']=None
    args.out.parent.mkdir(parents=True,exist_ok=True)
    (render_budget if args.kind=='budget' else render_tradeoff)(load(args.csv),args.out)
