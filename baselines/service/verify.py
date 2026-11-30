"""Build an independent current-epoch hnswlib and SQLite reference outside timing."""
import os
import sqlite3
from pathlib import Path

import numpy as np

from protocol import EXACT, load_native
from storage import atomic_json, file_hash


def build_oracle(path,snapshot,scale,update,queries,extra,requests):
    """Every row is the untouched binding's actual order, including tie order."""
    nwrite=(requests-1)//256
    if not path.exists() or not path.with_suffix('.json').exists():
        idx=load_native(snapshot,scale+max(2000,nwrite*update))
        all_ids,all_dist,changed_ids,changed_values,offsets=[],[],[],[],[0]
        with sqlite3.connect(':memory:') as db:
            db.execute('create table record(id integer primary key,revision integer not null)')
            # The join projects only id/revision. Every untouched original key has revision 0.
            touched=set()
            for e in range(1,nwrite+1):
                low=e*7919%max(1,scale-256)
                touched.update(range(low,low+256))
            db.executemany('insert into record values(?,0)',((v,) for v in sorted(touched)))
            for e in range(nwrite+1):
                if e:
                    a=(e-1)*update
                    labels=np.arange(scale+a,scale+a+update,dtype=np.uint64)
                    idx.add_items(extra[a:a+update],labels,num_threads=1)
                    db.executemany('insert into record values(?,?)',((int(v),e) for v in labels))
                    low=e*7919%max(1,scale-256)
                    db.execute('update record set revision=? where id>=? and id<?',(e,low,low+256))
                ids,dist=idx.knn_query(queries,k=10,num_threads=1)
                all_ids.append(ids)
                all_dist.append(dist)
                changes=db.execute('select id,revision from record where revision<>0 order by id').fetchall()
                changed_ids.extend(v for v,_ in changes)
                changed_values.extend(v for _,v in changes)
                offsets.append(len(changed_ids))
        temp=path.with_name('.'+path.stem+'.tmp.npz')
        np.savez_compressed(temp,ids=all_ids,distances=all_dist,
                            revision_id=np.asarray(changed_ids,np.int64),
                            revision_value=np.asarray(changed_values,np.int32),offsets=offsets)
        os.replace(temp,path)
        atomic_json(path.with_suffix('.json'),{'sha256':file_hash(path),'engine':'unmodified hnswlib 0.8.0 + independent SQLite'})
    import json
    if file_hash(path)!=json.loads(path.with_suffix('.json').read_text())['sha256']:
        raise ValueError('Changed oracle cache')
    with np.load(path) as data:
        return {k:data[k] for k in data.files}


def join_at(ids,epochs,oracle,scale,u):
    result=np.zeros(ids.shape,np.int32)
    if np.any(ids<0) or np.any(ids>=(scale+epochs[:,None]*u)):
        raise ValueError('Returned an ID not present in its advertised snapshot')
    for e in np.unique(epochs):
        start,end=oracle['offsets'][e:e+2]
        if start==end: continue
        where=epochs==e
        keys=oracle['revision_id'][start:end]
        query=ids[where]
        slot=np.searchsorted(keys,query).clip(max=len(keys)-1)
        result[where]=np.where(keys[slot]==query,oracle['revision_value'][start:end][slot],0)
    return result


def load_exact(path,query_ids,epochs):
    with np.load(path) as data:
        ids=data['query_ids']
        top=data['top10']
        if top.shape!=(epochs,len(ids),10) or len(np.unique(ids))!=len(ids):
            raise ValueError(f'Invalid exhaustive reference {path}')
        lookup={int(v):i for i,v in enumerate(ids)}
        slots=[lookup[int(v)] for v in query_ids]
        return top[:,slots,:]


def verify(out,row,oracle,exact,expected_trace):
    count=row['requests']
    u=row['config']['update']
    nwrite=(count-1)//256
    if len(row['updates'])!=nwrite or row['peak_auxiliary_payload_bytes']>row['config']['bytes']:
        raise ValueError('Incomplete writes or exceeded budget')
    with np.load(out/(row['label']+'.npz')) as raw:
        epoch=raw['epochs']
        query=raw['trace']
        if not np.array_equal(query,expected_trace) or np.any(epoch<0) or np.any(epoch>nwrite):
            raise ValueError('Unpaired requests or invalid transaction epoch')
        ids=raw['ids']
        reference=oracle['ids'][epoch,query]
        returned=raw['distances'].view(np.uint32)
        expected=oracle['distances'][epoch,query].view(np.uint32)
        revisions=join_at(reference,epoch,oracle,row['scale'],u)
        own=join_at(ids,epoch,oracle,row['scale'],u)
        drift=np.any(ids!=reference,axis=1)
        wrong_set=np.any(np.sort(ids,axis=1)!=np.sort(reference,axis=1),axis=1)
        distance_drift=np.any(returned!=expected,axis=1)
        wrong_join=np.any(raw['values']!=revisions,axis=1)
        wrong_own=np.any(raw['values']!=own,axis=1)
        lat=raw['latency_seconds']
        if not np.all(np.isfinite(lat)&(lat>0)) or not np.allclose(np.quantile(lat,[.5,.95,.99])*1000,
                    [row[k] for k in ('p50_ms','p95_ms','p99_ms')]):
            raise ValueError('Inconsistent raw request latency')
        metrics=dict(id_drift_pct=100*drift.mean(),set_drift_pct=100*wrong_set.mean(),
                     distance_drift_pct=100*distance_drift.mean(),join_err_pct=100*wrong_join.mean(),
                     joined_row_err_pct=100*(wrong_join|drift).mean(),own_id_join_err_pct=100*wrong_own.mean())
        if exact is not None:
            if np.any(np.diff(np.sort(ids,axis=1),axis=1)==0):
                raise ValueError('Repeated top-k ID makes recall ambiguous')
            gold=exact[epoch,query]
            matches=(ids[:,:,None]==gold[:,None,:]).any(axis=2)
            metrics['recall10_exact']=matches.mean()
        bad=wrong_own.copy()
        if row['policy'] in EXACT: bad|=drift|distance_drift|wrong_join
        if bad.any():
            first=int(np.flatnonzero(bad)[0])
            atomic_json(out/'verification_failed.json',dict(label=row['label'],step=first,
                    epoch=int(epoch[first]),query_slot=int(query[first]),actual_ids=ids[first].tolist(),
                    native_ids=reference[first].tolist(),actual_bits=returned[first].tolist(),
                    native_bits=expected[first].tolist(),actual_revisions=raw['values'][first].tolist(),
                    native_revisions=revisions[first].tolist(),returned_id_revisions=own[first].tolist()))
            raise ValueError(f"Per-request verification failed: {row['label']}, step {first}")
        return {k:float(v) for k,v in metrics.items()}
