"""Run the paired baseline T2I/SQLite service after the traversal and compact-recorder checks."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

for variable in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[variable]='1'

import numpy as np
from protocol import configs,fbin,partitions,trace_for
from storage import atomic_json,file_hash,lock_run,prepare_database
from verify import build_oracle,load_exact,verify
from engine_check import verify_modules


def verify_cpus(cpus):
    if len(cpus)<3 or not set(cpus).issubset(os.sched_getaffinity(0)):
        raise ValueError('Provide at least three allowed CPU IDs')
    table=subprocess.check_output(['lscpu','-p=CPU,CORE,SOCKET,NODE'],text=True)
    topo={int(cpu):(core,socket,node) for cpu,core,socket,node in
          (line.split(',') for line in table.splitlines() if not line.startswith('#'))}
    selected=[topo[cpu] for cpu in cpus]
    if len({t[2] for t in selected})!=1 or len({t[:2] for t in selected})!=len(cpus):
        raise ValueError('Requested CPUs are not distinct guest cores in a single NUMA node')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('artifact','snapshot','gallery','queries','out','scratch','oracle-dir'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--experiment',choices=('E10','E12','E14','E13b'),required=True)
    parser.add_argument('--scale',type=int,choices=(100000,1000000,10000000),required=True)
    parser.add_argument('--mode',choices=('development','wsl20','server'),required=True)
    parser.add_argument('--schedules',type=int,default=20)
    parser.add_argument('--cpus',default='0,1,2')
    parser.add_argument('--compact',choices=('B1','B2R','unavailable'),required=True)
    parser.add_argument('--unavailable-reason')
    parser.add_argument('--exact-dir',type=Path)
    parser.add_argument('--dev-cell',help='For development integration only, choose one named cell')
    args=parser.parse_args()
    args.dataset='t2i'
    args.cpus=[int(k) for k in args.cpus.split(',')]
    verify_cpus(args.cpus)
    if args.mode=='wsl20' and 'microsoft' not in os.uname().release.lower():
        parser.error('--mode wsl20 requires WSL')
    schedules=1 if args.mode=='development' else args.schedules
    if args.mode!='development' and schedules!=20 and not (args.experiment=='E13b' and 5<=schedules<=20):
        parser.error('20 paired schedules are required for E10/E12/E14, 5–20 for E13b')
    if args.compact=='unavailable' and not args.unavailable_reason:
        parser.error('Provide the actual reason for N/A compact rows')
    if args.experiment=='E12' and args.mode!='development' and not args.exact_dir:
        parser.error('E12 requires exhaustive current-epoch top10 inputs')
    args.requests=512 if args.mode=='development' else 4096
    args.measurement_class={'development':'development_smoke','wsl20':f'wsl_paired_{schedules}','server':'physical_linux_paired'}[args.mode]
    args.out.mkdir(exist_ok=True,parents=True)
    args.oracle_dir.mkdir(exist_ok=True,parents=True)
    raw=args.out/'raw'
    raw.mkdir(exist_ok=True)
    command=shlex.join([sys.executable,*sys.argv])
    lock=lock_run(args.out/'.run.lock')
    args.scratch.mkdir(parents=True,exist_ok=True)
    machine_lock=lock_run(args.scratch/'baseline-matched-service.lock')
    os.environ['TMPDIR']=str(args.scratch.resolve())
    if (raw/'verification_failed.json').exists():
        raise RuntimeError('An explicit exact-service failure is on record; preserve it and restart in a new output directory after repair')
    args.db_template=prepare_database(args.scratch,args.scale)
    regimes,policies=configs(args.artifact,args.experiment,args.scale)
    if args.dev_cell:
        if args.mode!='development': parser.error('--dev-cell cannot select measured configurations')
        regimes=[c for c in regimes if c['name']==args.dev_cell]
        if not regimes: parser.error('Unknown development cell')
    from matched_runner import run
    import hnswlib,hnsw_observer,tkde_snapshot
    if importlib.metadata.version('hnswlib')!='0.8.0':
        raise ValueError('Fresh oracle must be hnswlib 0.8.0')
    modules=[hnswlib,hnsw_observer,tkde_snapshot]
    if args.compact!='unavailable':
        import tkde_compact_service
        if tkde_compact_service.variant!=args.compact: raise ValueError('Incorrect compact binary')
        modules.append(tkde_compact_service)
    snapshot_hash=file_hash(args.snapshot)
    gallery_hash=file_hash(args.gallery)
    query_hash=file_hash(args.queries)
    here=Path(__file__).resolve().parent
    source=sorted(here.glob('*.py'))+sorted(here.glob('*.hpp'))+sorted(here.glob('*.cpp'))+[here.parent/'compact/compact.hpp']
    info=dict(command=command,git_commit=subprocess.check_output(['git','-C',str(args.artifact),'rev-parse','HEAD'],text=True).strip(),
              inputs={str(k):v for k,v in ((args.snapshot,snapshot_hash),(args.gallery,gallery_hash),(args.queries,query_hash),
                                          (args.db_template,file_hash(args.db_template)))},
              native={str(m.__file__):file_hash(m.__file__) for m in modules},
              sources={str(k):file_hash(k) for k in source},kernel=os.uname().release,sqlite=__import__('sqlite3').sqlite_version,
              numpy=np.__version__,python=sys.version,lscpu=subprocess.check_output(['lscpu'],text=True),
              core_mask=args.cpus,native_slots=2,join_slots=1,schedules=schedules,requests=args.requests,
              scale=args.scale,regimes=regimes,measurement_class=args.measurement_class,compact_variant=args.compact,
              unavailable_reason=args.unavailable_reason)
    if args.exact_dir:
        info['exact']={str(path):file_hash(path) for u in sorted({r['update'] for r in regimes})
                       for path in [args.exact_dir/f'service_{args.scale}_u{u}.npz']}
    if args.compact!='unavailable':
        build=Path(tkde_compact_service.__file__).with_name('build.json')
        if build.exists():
            compiled=json.loads(build.read_text())
            if info['native'][str(tkde_compact_service.__file__)] not in compiled['binary'].values():
                raise ValueError('Compact binary disagrees with its build record')
            info['compact_build']=compiled
    orders={}
    for c in regimes:
        for s in range(20261031,20261031+schedules):
            order=list(policies)
            np.random.default_rng(s).shuffle(order)
            orders[f"{c['name']}_{s}"]=order
    info['policy_order']=orders
    plan=args.out/'provenance.json'
    if plan.exists():
        previous=json.loads(plan.read_text())
        for k in set(info)-{'command','git_commit','lscpu'}:
            if previous.get(k)!=info[k]: raise ValueError('Resume provenance differs: '+k)
    else:
        atomic_json(plan,info)
        (args.out/'cmd.txt').write_text(command+'\nGit '+info['git_commit']+'\n')
    gallery=fbin(args.gallery,args.scale+max(r['update'] for r in regimes)*((args.requests-1)//256))
    official=fbin(args.queries,100000)
    if len(official)!=100000: raise ValueError('Incorrect query dataset length')
    dev,service=partitions(official)
    take=dev if args.mode=='development' else service
    args.official_ids=take
    args.warm_queries=np.asarray(official[dev[:32]])
    queries=np.asarray(official[take])
    args.gallery=gallery
    extra=gallery[args.scale:]
    confirm=sorted(range(len(official)),key=lambda i:hashlib.sha256(str(i).encode()).digest())[256:2304]
    gate_ids=dev if args.mode=='development' else np.asarray(confirm)
    verify_modules(args,official,gate_ids,extra,raw,dict(snapshot=snapshot_hash,gallery=gallery_hash,
                   queries=query_hash,native=info['native'],variant=args.compact,mode=args.mode))
    ids_path=args.out/'query_ids.npy'
    if ids_path.exists() and not np.array_equal(np.load(ids_path),take): raise ValueError('Changed partition')
    if not ids_path.exists(): np.save(ids_path,take)
    receipts=[]
    # Process one update strength at a time, so the immutable native reference can
    # be shared across budgets and alpha values without rebuilding any HNSW snapshot.
    for u in sorted({c['update'] for c in regimes}):
        key=':'.join([snapshot_hash,gallery_hash,query_hash,str(args.requests),str(u),
                      info['native'][str(hnswlib.__file__)],info['sources'][str(here/'verify.py')]])
        oracle_path=args.oracle_dir/('native_'+hashlib.sha256(key.encode()).hexdigest()+'.npz')
        oracle=build_oracle(oracle_path,args.snapshot,args.scale,u,queries,extra,args.requests)
        exact=load_exact(args.exact_dir/f'service_{args.scale}_u{u}.npz',take,(args.requests-1)//256+1) if args.exact_dir else None
        for c in (r for r in regimes if r['update']==u):
            for s in range(20261031,20261031+schedules):
                expected=trace_for(s,c,args.requests,len(queries))
                for policy in orders[f"{c['name']}_{s}"]:
                    label=f"{c['name']}_{s}_{policy}"
                    receipt=raw/(label+'.verified.json')
                    if args.compact=='unavailable' and policy=='compact_beam_optimistic':
                        result=dict(label=label,scale=args.scale,seed=s,policy=policy,config=c,status='N/A',reason=args.unavailable_reason)
                    else:
                        result=run(args,c,s,policy,queries,extra,args.snapshot,'ip',200,raw)
                    if result.get('status')!='N/A':
                        result.update(verify(raw,result,oracle,exact,expected),status='verified')
                    result['compact_variant']=args.compact if policy=='compact_beam_optimistic' else ''
                    result['oracle_sha256']=json.loads(oracle_path.with_suffix('.json').read_text())['sha256']
                    if receipt.exists() and result!=json.loads(receipt.read_text()): raise ValueError('Verification receipt differs: '+label)
                    atomic_json(receipt,result)
                    receipts.append(receipt)
        del oracle,exact
    atomic_json(args.out/'completed.json',dict(schedules=schedules,requests_per_trial=args.requests,
                receipts={p.name:file_hash(p) for p in receipts}))
    lock.close()
    machine_lock.close()


if __name__=='__main__':
    main()
