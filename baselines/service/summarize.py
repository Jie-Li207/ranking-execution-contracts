"""Aggregate completed, verified schedules without silently dropping a cell."""
import argparse
import csv
import json
import shlex
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from storage import atomic_json,file_hash


def write(path,rows):
    fields=list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fields)
        w.writeheader()
        w.writerows(rows)


def quantiles(v):
    return np.quantile(v,[.25,.5,.75,.95,.99])


def paired(ratios):
    v=np.asarray(ratios)
    if len(v)==1: return float(v[0]),'', ''
    indices=np.random.default_rng(20261030).integers(0,len(v),(2000,len(v)))
    lo,hi=np.quantile(np.median(v[indices],axis=1),[.025,.975])
    return float(np.median(v)),float(lo),float(hi)


def compare_anchors(rows,previous,dest):
    evidence=[]
    for u,policy,folder,name in [
            (16,'footprint','wsl20_e2_1000000','anchor_r1'),
            (16,'beam_optimistic','wsl20_e2_1000000','anchor_r1'),
            (64,'footprint','wsl20_e4_1000000','high_update')]:
        prior=previous/folder/'paired.csv'
        with prior.open(encoding='utf-8-sig',newline='') as f:
            old=next(r for r in csv.DictReader(f) if r['regime']==name and r['policy']==policy)
        new=next(r for r in rows if r['append_per_txn']==u and r['budget_mib']==16 and r['policy']==policy)
        lo,hi=float(old['ci95_lo_none']),float(old['ci95_hi_none'])
        point=float(old['paired_vs_none'])
        evidence.append(dict(append_per_txn=u,budget_mib=16,policy=policy,old_source=str(prior),
                             old_sha256=file_hash(prior),old_speedup=point,old_ci_lo=lo,old_ci_hi=hi,
                             new_speedup=new['speedup_vs_none'],new_ci_lo=new['ci_lo'],new_ci_hi=new['ci_hi'],
                             new_median_in_old_interval=(lo<=new['speedup_vs_none']<=hi),
                             intervals_overlap=(new['ci_hi']>=lo and new['ci_lo']<=hi),
                             old_wall_s_median=float(old['wall_seconds_median']),new_wall_s_median=new['wall_seconds']))
    write(dest/'anchor_comparison.csv',evidence)


def report(roots,dest,experiment):
    groups=defaultdict(dict)
    inputs={}
    provenance=[]
    for root in roots:
        plan=json.loads((root/'provenance.json').read_text())
        done=json.loads((root/'completed.json').read_text())
        provenance.append(plan)
        inputs[str(root/'provenance.json')]=file_hash(root/'provenance.json')
        inputs[str(root/'completed.json')]=file_hash(root/'completed.json')
        labels=set()
        for name,digest in done['receipts'].items():
            file=root/'raw'/name
            if file_hash(file)!=digest: raise ValueError('Changed verification receipt: '+name)
            r=json.loads(file.read_text())
            c=r['config']
            group=groups[r['scale'],c['update'],c['bytes']//2**20,c['alpha']]
            k=(r['seed'],r['policy'])
            if k in group: raise ValueError('Duplicate paired schedule')
            group[k]=r
            labels.add(r['label'])
        planned={block+'_'+policy for block,order in plan['policy_order'].items() for policy in order}
        if planned!=labels: raise ValueError('Incomplete experiment matrix')
    all_stats,schedules,decomp,dist=[],[],{},[]
    for (scale,u,b,alpha),group in groups.items():
        seeds=sorted({s for s,_ in group})
        policies=sorted({p for _,p in group})
        for p in policies:
            rows=[group[s,p] for s in seeds]
            config=dict(scale=scale,append_per_txn=u,budget_mib=b,policy=p)
            if alpha is not None: config['alpha']=alpha
            if p=='compact_beam_optimistic':
                config['compact_variant']=rows[0]['compact_variant']
            stats=dict(config)
            na=[r for r in rows if r['status']=='N/A']
            if na:
                if len(na)!=len(rows) or len({r['reason'] for r in na})!=1: raise ValueError('Partial N/A cell')
                stats.update(status='N/A',reason=na[0]['reason'],required_bytes=na[0].get('required_bytes',''),schedules=0)
                all_stats.append(stats)
                schedules.extend(dict(config,seed=r['seed'],status='N/A',reason=r['reason']) for r in na)
                if experiment=='E10' and p in ('beam_optimistic','compact_beam_optimistic'):
                    d=decomp.setdefault((scale,u,b),dict(scale=scale,append_per_txn=u,budget_mib=b))
                    tag='B0' if p=='beam_optimistic' else (rows[0]['compact_variant'] or 'compact')
                    d[tag+'_status']='N/A: '+na[0]['reason']
                continue
            if any(r['status']!='verified' for r in rows): raise ValueError('Unverified result')
            for baseline,tags in [('none',('speedup_vs_none','ci_lo','ci_hi')),
                                  ('global',('speedup_vs_full','ci_full_lo','ci_full_hi')),
                                  ('footprint',('speedup_vs_footprint','ci_fp_lo','ci_fp_hi'))]:
                refs=[group[s,baseline] for s in seeds]
                val=('', '', '') if any(r['status']=='N/A' for r in refs) else paired(
                    [ref['wall_seconds']/r['wall_seconds'] for ref,r in zip(refs,rows)])
                stats.update(zip(tags,val))
            measurements=[]
            for r in rows:
                rec=dict(wall_seconds=r['wall_seconds'],throughput=r['throughput'],
                         hit_pct=100*r['hits']/r['requests'],admitted_after_update=r['admitted_after_update'],
                         evictions=r['evictions'],peak_aux_mib=r['peak_auxiliary_payload_bytes']/2**20)
                rec.update({k:r[k] for k in ('p50_ms','p95_ms','p99_ms','id_drift_pct','join_err_pct',
                           'set_drift_pct','distance_drift_pct','joined_row_err_pct','own_id_join_err_pct',
                           'recall10_exact','hits','validation_seconds','recording_seconds','realized_repeat_pct') if k in r})
                schedules.append(dict(config,seed=r['seed'],measurement_class=r['measurement_class'],
                                      requests=r['requests'],status='verified',**rec))
                measurements.append(rec)
            distribution=dict(config)
            for k in measurements[0]:
                q=quantiles([m[k] for m in measurements])
                stats[k]=float(q[1])
                distribution.update({k+'_'+tag:float(v) for tag,v in zip(('q25','median','q75','p95','p99'),q)})
            dist.append(distribution)
            stats.update(schedules=len(seeds),measurement_class=rows[0]['measurement_class'],status='verified')
            all_stats.append(stats)
            if experiment=='E10' and p in ('beam_optimistic','compact_beam_optimistic'):
                fp=[group[s,'footprint'] for s in seeds]
                d=decomp.setdefault((scale,u,b),dict(scale=scale,append_per_txn=u,budget_mib=b))
                tag='B0' if p=='beam_optimistic' else rows[0]['compact_variant']
                if any(r['status']=='N/A' for r in fp): d[tag+'_status']='N/A footprint'
                else:
                    d[tag+'_status']='verified'
                    for k in ('hits','validation_seconds','recording_seconds','evictions'):
                        d[tag+'_'+k]=float(np.median([r[k] for r in rows]))
                        d['footprint_'+k]=float(np.median([r[k] for r in fp]))
                        d[tag+'_'+k+'_paired_minus_footprint']=float(np.median([r[k]-ref[k] for r,ref in zip(rows,fp)]))
    dest.mkdir(exist_ok=True,parents=True)
    write(dest/'schedules.csv',schedules)
    write(dest/('tradeoff.csv' if experiment=='E12' else 'paired.csv'),all_stats)
    write(dest/'distributions.csv',dist)
    if decomp: write(dest/'beam_decomposition.csv',list(decomp.values()))
    atomic_json(dest/'provenance.json',{'run_plans':provenance,'verified_source_files':inputs})
    (dest/'cmd.txt').write_text('\n'.join(p['command']+'\nGit '+p['git_commit'] for p in provenance)+'\n')
    return all_stats


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',nargs='+',type=Path,required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--experiment',required=True,choices=('E10','E12','E14','E13b'))
    p.add_argument('--previous-service',type=Path)
    args=p.parse_args()
    stats=report(args.runs,args.dest,args.experiment)
    if args.previous_service:
        if args.experiment!='E10': p.error('--previous-service applies to E10')
        compare_anchors(stats,args.previous_service,args.dest)
    with (args.dest/'cmd.txt').open('a') as f: f.write(shlex.join([sys.executable,*sys.argv])+'\n')
