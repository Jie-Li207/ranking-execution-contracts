# Adapted from ranked-execution artifact ac5845d, work/benchmark_updates.py.
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[name]='1'
from pathlib import Path
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager,nullcontext
import argparse,hashlib,json,sqlite3,sys,threading,time
import shutil
import tempfile
import numpy as np
from audit_updates import native,canonical
import hnsw_observer
from controls import Controls, ExecutionPlacement
from storage import atomic_json, completed_trial, file_hash

class RWLock:
    def __init__(self):
        self.c=threading.Condition(); self.readers=0; self.writing=False; self.waiting=0
    @contextmanager
    def read(self):
        with self.c:
            while self.writing or self.waiting: self.c.wait()
            self.readers+=1
        try: yield
        finally:
            with self.c: self.readers-=1; self.c.notify_all()
    @contextmanager
    def write(self,reserved=False):
        with self.c:
            if not reserved: self.waiting+=1
            while self.writing or self.readers: self.c.wait()
            self.waiting-=1; self.writing=True
        try: yield
        finally:
            with self.c: self.writing=False; self.c.notify_all()
    def reserve(self):
        with self.c: self.waiting+=1
    def cancel(self):
        with self.c: self.waiting=0; self.c.notify_all()

def entry_bytes(v, policy):
    # 24-byte key/snapshot, uint64 IDs, float32 distances, then policy metadata.
    size = 24 + v[0].nbytes + v[1].nbytes
    if policy == 'footprint':
        return size + v[2].nbytes + v[3].nbytes + 16
    if policy in ('beam_pinned','beam_optimistic'):
        return size + v[2].nbytes
    if policy == 'geometric':
        return size + 16
    if policy.startswith('semantic'):
        return size + v[2].nbytes
    return size
def trace_for(seed,rho,window,requests,pool):
    rng=np.random.default_rng(seed); order=rng.permutation(pool); cursor=0; trace=[]
    for j in range(requests):
        if j and rng.random()<rho: qi=trace[int(rng.integers(max(0,j-window),j))]
        else: qi=int(order[cursor%pool]); cursor+=1
        trace.append(qi)
    return np.array(trace,np.int32)
def run(args,config,seed,policy,queries,extra,path,metric,dim,out):
    label=f'{config["name"]}_{seed}_{policy}'
    target=out/(label+'.json')
    raw = out/(label+'.npz')
    if target.exists():
        return completed_trial(target,raw,dict(label=label,config=config,scale=args.scale,seed=seed,
                               policy=policy,requests=args.requests,measurement_class=args.measurement_class))
    trace=trace_for(seed,config['rho'],config['window'],args.requests,len(queries))
    count=args.requests; update=config['update']; clients=config['clients']; cap=config['bytes']
    controls = Controls(queries, args.gallery, extra, policy, update)
    placement = ExecutionPlacement(args.cpus, config)
    adapter=policy=='footprint' or args.wrapper=='matched'
    optimistic = policy in ('beam_pinned','beam_optimistic')
    if optimistic:
        import importlib
        engine = importlib.import_module('tkde_optimistic' if policy == 'beam_pinned' else 'tkde_snapshot')
        idx = engine.Index(str(path),dim,metric,args.scale+2000,128)
        clock = engine.SeqClock()
    else:
        idx=hnsw_observer.Index(str(path),dim,metric,args.scale+2000,128,policy=='footprint') if adapter else native(path,metric,dim,args.scale,128)
    version_bytes=idx.version_bytes() if optimistic or policy == 'footprint' else 0
    if optimistic:
        version_bytes += 8  # additional outer transaction sequence
    if version_bytes>cap: raise RuntimeError('Insufficient budget for index version state')
    # Restore the same WAL-enabled baseline before every trial, outside the timed interval.
    scratch = tempfile.TemporaryDirectory(dir=args.scratch,prefix=label+'_')
    dbpath = Path(scratch.name)/"records.sqlite"
    shutil.copyfile(args.db_template,dbpath)
    gate=RWLock(); native_slots=threading.Semaphore(2); cache_lock=threading.Lock(); schedule=threading.Condition(); cache=OrderedDict()
    join_slots=threading.Semaphore(config.get('join_slots',clients))
    state={'epoch':0,'index_epoch':0,'completed':0,'next':0,'abort':False,'payload':0,'peak':version_bytes,'hits':0,'checks':0,'admitted_after_update':0,'evictions':0}
    epochs=np.zeros(count,np.int32); ids=np.full((count,10),-1,np.int64); values=np.full((count,10),-1,np.int32); dists=np.zeros((count,10),np.float32); lat=np.zeros(count); stages=np.zeros((count,4)); hits=np.zeros(count,bool); checked_mask=np.zeros(count,bool); updates=[]
    sql='select id,revision from record where id in ('+','.join('?' for _ in range(10))+')'
    sql_pool = placement.sql_pool(dbpath)
    optimistic_retries = np.zeros(count, np.uint8)
    def join(value):
        with join_slots:
            records = sql_pool.submit(placement.join, sql, tuple(int(i) for i in value[0])).result()
        return np.array([records[int(i)] for i in value[0]], np.int32)
    def optimistic_hit(qi, step):
        with cache_lock:
            item = cache.get(qi)
        if item is None:
            return None
        value, recorded_epoch = item
        for attempt in range(3):
            optimistic_retries[step] = attempt
            seq = clock.load()
            if seq % 2:
                continue
            epoch = state['epoch']
            if recorded_epoch != epoch:
                checked_mask[step] = True
                with cache_lock:
                    state['checks'] += 1
                valid = idx.validate(queries[qi],value[2])
                if not valid:
                    if clock.load() != seq:
                        continue
                    return None
            joined = join(value)
            if clock.load() == seq:
                with cache_lock:
                    if cache.get(qi) is item:
                        cache[qi] = (value,epoch)
                        cache.move_to_end(qi)
                    state['hits'] += 1
                    state['admitted_after_update'] += int(recorded_epoch != epoch)
                hits[step] = True
                return value, joined, epoch
        return None
    def completed():
        with schedule:
            state['completed'] += 1
            if state['completed'] % 256 == 0 and state['completed'] < count:
                gate.reserve()
            schedule.notify_all()
    def worker():
        placement.pin_reader()
        try:
            while True:
                with schedule:
                    if state['abort']: break
                    step=state['next']; state['next']+=1
                if step>=count: break
                qi=int(trace[step]); t=time.perf_counter()
                if optimistic:
                    hit = optimistic_hit(qi, step)
                    if hit is not None:
                        value, joined, epoch = hit
                        end = time.perf_counter()
                        ids[step], dists[step], values[step], epochs[step] = value[0], value[1], joined, epoch
                        lat[step] = end - t
                        stages[step,1] = end - t  # optimistic path includes its SQLite join
                        completed()
                        continue
                with gate.read():
                    acquired=time.perf_counter(); epoch=state['epoch']; index_epoch=state['index_epoch']; v=None
                    if policy!='none' and not optimistic:
                        with cache_lock:
                            key = controls.lookup_key(cache, qi)
                            old = cache.get(key)
                            if old is not None:
                                candidate,validated=old
                                ok=policy=='global' or validated==index_epoch
                                if controls.approximate:
                                    ok = controls.admitted(candidate, qi, epoch)
                                elif not ok:
                                    state['checks']+=1; checked_mask[step]=True; ok=idx.valid(*candidate[2:])
                                    if ok: state['admitted_after_update']+=1; cache[qi]=(candidate,index_epoch)
                                if ok: v=candidate; hits[step]=True; state['hits']+=1; cache.move_to_end(key)
                    checked=time.perf_counter()
                    if v is None:
                        with native_slots:
                            if optimistic:
                                result = idx.record(queries[qi],10)
                            elif adapter:
                                result=idx.query(queries[qi],10,policy=='footprint')
                                if policy!='footprint': result=result[:2]
                            else:
                                ni,nd=idx.knn_query(queries[qi],k=10,num_threads=1); result=(ni[0],nd[0])
                        v=(*canonical(result[0],result[1]),*result[2:])
                        v = controls.record(v, qi, epoch)
                    searched=time.perf_counter()
                    joined=join(v)
                    if policy!='none' and not hits[step]:
                        with cache_lock:
                            old=cache.get(qi)
                            if old is not None: state['payload']-=entry_bytes(old[0],policy)
                            cache[qi]=(v,epoch if optimistic else index_epoch); cache.move_to_end(qi); state['payload']+=entry_bytes(v,policy)
                            while state['payload']+version_bytes>cap:
                                _,removed=cache.popitem(last=False); state['payload']-=entry_bytes(removed[0],policy); state['evictions']+=1
                            state['peak']=max(state['peak'],state['payload']+version_bytes)
                    end=time.perf_counter(); epochs[step]=epoch; ids[step]=v[0]; dists[step]=v[1]; values[step]=joined; lat[step]=end-t; stages[step]=[acquired-t,checked-acquired,searched-checked,end-searched]
                completed()
        except BaseException:
            with schedule: state['abort']=True; schedule.notify_all()
            gate.cancel()
            raise
    def writer():
        placement.pin_writer()
        conn=sqlite3.connect(dbpath)
        try:
            for epoch,threshold in enumerate(range(256,count,256),1):
                with schedule:
                    while state['completed']<threshold and not state['abort']: schedule.wait()
                    if state['abort']: break
                start=time.perf_counter()
                with gate.write(reserved=True):
                    if optimistic:
                        clock.begin_write()
                    acquired=time.perf_counter(); begin=(epoch-1)*update
                    if update:
                        if adapter: idx.append(extra[begin:begin+update],np.arange(args.scale+begin,args.scale+begin+update,dtype=np.uint64))
                        else: idx.add_items(extra[begin:begin+update],np.arange(args.scale+begin,args.scale+begin+update),num_threads=1)
                        conn.executemany('insert into record values(?,?)',((i,epoch) for i in range(args.scale+begin,args.scale+begin+update)))
                    low=(epoch*7919)%max(1,args.scale-256)
                    if optimistic:
                        idx.touch_eligibility(low,256)
                    conn.execute('update record set revision=? where id>=? and id<?',(epoch,low,low+256)); conn.commit()
                    state['epoch']=epoch
                    if update:
                        state['index_epoch']+=1
                        if policy=='global':
                            with cache_lock: cache.clear(); state['payload']=0
                    completed_at=state['completed']
                    if optimistic:
                        clock.end_write()
                updates.append({'epoch':epoch,'requested_after':threshold,'completed_at':completed_at,'queue_seconds':acquired-start,'transaction_seconds':time.perf_counter()-acquired})
        except BaseException:
            with schedule: state['abort']=True; schedule.notify_all()
            gate.cancel()
            raise
        finally: conn.close()
    # Warm search and SQLite paths using development queries only; no warm cache entries.
    for q in args.warm_queries:
        ans = idx.record(q,10) if optimistic else idx.query(q,10,policy=='footprint')
        sql_pool.submit(placement.join,sql,tuple(int(i) for i in ans[0])).result()
    cpu0=time.process_time(); t0=time.perf_counter()
    with ThreadPoolExecutor(max_workers=clients+1) as pool:
        wf=pool.submit(writer); readers=[pool.submit(worker) for _ in range(clients)]
        for f in readers: f.result()
        wf.result()
    elapsed=time.perf_counter()-t0
    cpu_seconds=time.process_time()-cpu0
    sql_pool.shutdown()
    placement.close()
    assert state['completed']==count and not state['abort']
    pending = out/('.'+label+'.partial.npz')
    np.savez_compressed(pending,trace=trace,epochs=epochs,ids=ids,distances=dists,values=values,latency_seconds=lat,stages_seconds=stages,cache_hit=hits,certificate_checked=checked_mask,optimistic_retries=optimistic_retries)
    os.replace(pending,raw)
    row={'label':label,'dataset':args.dataset,'scale':args.scale,'seed':seed,'policy':policy,'config':config,'requests':count,'wall_seconds':elapsed,'process_cpu_seconds':cpu_seconds,'throughput':count/elapsed,'p50_ms':float(np.median(lat)*1000),'p95_ms':float(np.quantile(lat,.95)*1000),'p99_ms':float(np.quantile(lat,.99)*1000),'stages_seconds':stages.sum(axis=0).tolist(),'hits':state['hits'],'native_calls':count-state['hits'],'certificate_checks':state['checks'],'admitted_after_update':state['admitted_after_update'],'peak_auxiliary_payload_bytes':state['peak'],'version_bytes':version_bytes,'evictions':state['evictions'],'updates':updates,'verification':'pending independent fresh replay','placement':placement.log,'measurement_class':args.measurement_class}
    row['npz_sha256'] = file_hash(raw)
    atomic_json(target,row)
    print({k:row[k] for k in ['label','wall_seconds','p95_ms','hits','admitted_after_update']},flush=True)
    del idx
    scratch.cleanup()
    return row
