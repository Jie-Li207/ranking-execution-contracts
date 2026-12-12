"""Extend the exhaustive development reference by the single 256-row smoke writer."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from protocol import fbin,partitions


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('base','queries','base_exact','out'): p.add_argument(field,type=Path)
    a=p.parse_args()
    x=fbin(a.base,100256)
    all_q=fbin(a.queries,100000)
    with np.load(a.base_exact) as src:
        take=src['query_ids']
        before=src['top10'][0]
    assert np.array_equal(take,partitions(all_q)[0])
    q=np.asarray(all_q[take],dtype=np.float64)
    old_scores=np.einsum('qd,qkd->qk',q,np.asarray(x[before],dtype=np.float64))
    assert np.array_equal(np.take_along_axis(before,np.lexsort((before,-old_scores),axis=1),axis=1),before)
    added=np.arange(100000,100256)
    new_scores=q@np.asarray(x[added],dtype=np.float64).T
    label=np.concatenate([before,np.broadcast_to(added,new_scores.shape)],axis=1)
    scores=np.concatenate([old_scores,new_scores],axis=1)
    pos=np.lexsort((label,-scores),axis=1)[:,:10]
    after=np.take_along_axis(label,pos,axis=1)
    a.out.mkdir(exist_ok=True,parents=True)
    dst=a.out/'service_100000_u256.npz'
    np.savez_compressed(dst,query_ids=take,top10=np.stack([before,after]))
    dst.with_suffix('.json').write_text(json.dumps(dict(mode='development_only',queries=256,epochs=2,
            source=str(a.base_exact),source_sha256=hashlib.sha256(a.base_exact.read_bytes()).hexdigest(),
            output_sha256=hashlib.sha256(dst.read_bytes()).hexdigest()),indent=2)+'\n')
