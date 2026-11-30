"""Verify the service modules in their actual Python ABI before timing."""
import importlib
import json
import os

import numpy as np

from protocol import load_native
from storage import atomic_json,file_hash


def verify_modules(args,official,ids,extra,raw_dir,identity):
    out=raw_dir/'engine_parity.npz'
    gate=raw_dir/'engine_parity.json'
    if gate.exists():
        old=json.loads(gate.read_text())
        if old['identity']!=identity or file_hash(out)!=old['npz_sha256']:
            raise ValueError('Existing module parity evidence changed')
        return
    queries=np.asarray(official[ids])
    scale=args.scale
    cap=scale+2000
    labels=np.arange(scale,scale+16,dtype=np.uint64)
    oracle=load_native(args.snapshot,cap)
    before=oracle.knn_query(queries,k=10,num_threads=1)
    oracle.add_items(extra[:16],labels,num_threads=1)
    after=oracle.knn_query(queries,k=10,num_threads=1)
    del oracle
    evidence=dict(query_ids=ids,native_before_ids=before[0],native_before_bits=before[1].view(np.uint32),
                  native_after_ids=after[0],native_after_bits=after[1].view(np.uint32))
    policies=['footprint','beam_optimistic']
    if args.compact!='unavailable': policies.append('compact_beam_optimistic')
    counts={}
    def check(stage,policy,i,ans,native):
        actual_ids,dist=ans[:2]
        target_ids,target_dist=native[0][i],native[1][i]
        if np.array_equal(actual_ids,target_ids) and np.array_equal(dist.view(np.uint32),target_dist.view(np.uint32)): return
        witness=dict(stage=stage,policy=policy,query_id=int(ids[i]),returned_ids=actual_ids.tolist(),
                     native_ids=target_ids.tolist(),returned_bits=dist.view(np.uint32).tolist(),
                     native_bits=target_dist.view(np.uint32).tolist())
        atomic_json(raw_dir/'verification_failed.json',witness)
        raise ValueError(f"Service adapter differs before timing: {policy}, {stage}, {ids[i]}")
    for policy in policies:
        flat=policy=='footprint'
        module=importlib.import_module({'footprint':'hnsw_observer','beam_optimistic':'tkde_snapshot',
                                        'compact_beam_optimistic':'tkde_compact_service'}[policy])
        params=(str(args.snapshot),200,'ip',cap,128)
        idx=module.Index(*params,True) if flat else module.Index(*params)
        rows=[]
        for i,q in enumerate(queries):
            row=idx.query(q,10,True) if flat else idx.record(q,10)
            check('record',policy,i,row,before)
            rows.append(row)
        idx.append(extra[:16],labels)
        if not flat: idx.touch_eligibility(7919%(scale-256),256)
        admitted=np.empty(len(ids),bool)
        for i,(q,row) in enumerate(zip(queries,rows)):
            admitted[i]=idx.valid(*row[2:]) if flat else idx.validate(q,row[2])
            if admitted[i]: check('admitted_after_append',policy,i,row,after)
            fresh=idx.query(q,10,True) if flat else idx.record(q,10)
            check('fresh_after_append',policy,i,fresh,after)
        counts[policy]={'recorded':len(ids),'admitted_after_append':int(admitted.sum()),
                        'post_append_recorded':len(ids),'mismatches':0}
        evidence[policy+'_admitted']=admitted
        del rows,idx
    temp=out.with_name('.engine_parity.tmp.npz')
    np.savez_compressed(temp,**evidence)
    os.replace(temp,out)
    atomic_json(gate,dict(identity=identity,engines=counts,npz_sha256=file_hash(out),query_count=len(ids)))
