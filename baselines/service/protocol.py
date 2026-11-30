"""Frozen baseline configurations, request streams, and canonical native setup."""
import ast
import hashlib
import struct

import numpy as np


EXACT = ('none', 'global', 'footprint', 'beam_optimistic', 'compact_beam_optimistic')
CONTROLS = ('geometric','semantic98','semantic95','delta_merge')


def configs(artifact, experiment, scale):
    source = (artifact / 'work/prepare_updates.py').read_text(encoding='utf-8')
    protocols = next(ast.literal_eval(node.value) for node in ast.parse(source).body
                     if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name)
                     and node.targets[0].id=='protocols')
    protocol = 'service_confirmation_protocol.json' if scale==100000 else 'service_scale_protocol.json'
    anchor = next(c for c in protocols[protocol]['configurations'] if c['name']=='anchor')
    grids = {
        ('E10',1000000): ((16,64,256),(16,32,64,128),(None,)),
        ('E12',100000): ((16,64,256),(4,16),(None,)),
        ('E12',1000000): ((16,64,256),(16,64),(None,)),
        ('E14',1000000): ((16,64),(16,64),(.8,1.,1.2)),
        ('E13b',10000000): ((16,64),(64,128),(None,)),
    }
    updates,budgets,alphas = grids[experiment,scale]
    configs = []
    for alpha in alphas:
        for u in updates:
            for budget in budgets:
                name=f'u{u}_m{budget}' if alpha is None else f'z{alpha:.1f}_u{u}_m{budget}'
                configs.append(dict(anchor,name=name,clients=1,join_slots=1,bytes=budget*2**20,update=u,alpha=alpha))
    return configs, EXACT+CONTROLS if experiment=='E12' else EXACT


def trace_for(seed,config,requests,pool):
    rng=np.random.default_rng(seed)
    if config['alpha'] is not None:
        order=np.random.default_rng(20261030).permutation(pool)
        p=np.arange(1,pool+1,dtype=np.float64)**(-config['alpha'])
        return rng.choice(order,size=requests,p=p/p.sum()).astype(np.int32)
    order=rng.permutation(pool)
    cursor=0
    trace=[]
    for j in range(requests):
        if j and rng.random()<config['rho']:
            qi=trace[int(rng.integers(max(0,j-config['window']),j))]
        else:
            qi=int(order[cursor%pool])
            cursor+=1
        trace.append(qi)
    return np.asarray(trace,np.int32)


def fbin(path,minimum):
    with path.open('rb') as f:
        rows,dim=struct.unpack('<II',f.read(8))
    size=path.stat().st_size-8
    if dim!=200 or size%(dim*4) or min(rows,size//(dim*4))<minimum:
        raise ValueError(f'Invalid T2I prefix: {path}')
    return np.memmap(path,dtype='<f4',offset=8,mode='r',shape=(size//(dim*4),dim))


def partitions(queries):
    order=sorted(range(len(queries)),key=lambda i:hashlib.sha256(str(i).encode()).digest())
    seen={hashlib.sha256(queries[i].tobytes()).digest() for i in order[:2304]}
    service=[]
    for i in order[2304:]:
        key=hashlib.sha256(queries[i].tobytes()).digest()
        if key not in seen:
            seen.add(key)
            service.append(i)
            if len(service)==4096: break
    if len(service)!=4096: raise ValueError('Incomplete official service query pool')
    return np.asarray(order[:256]),np.asarray(service)


def canonical(ids,distances):
    order=np.lexsort((ids,distances),axis=-1)
    return np.take_along_axis(ids,order,axis=-1),np.take_along_axis(distances,order,axis=-1)


def load_native(path,capacity):
    import hnswlib
    idx=hnswlib.Index(space='ip',dim=200)
    idx.load_index(str(path),max_elements=capacity)
    idx.set_num_threads(1)
    idx.set_ef(128)
    return idx
