"""Offline exhaustive inner-product ground truth, with ascending label order for ties."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import struct
import time
import numpy as np
import torch

def load_fbin(path):
    with path.open("rb") as f:
        header, dim = struct.unpack("<II", f.read(8))
    size = path.stat().st_size-8
    assert dim==200 and size%(4*dim)==0 and header>=size//(4*dim)
    return np.memmap(path,mode="r",dtype="<f4",offset=8,shape=(size//(4*dim),dim))

def query_rows(queries, phase, prior_service):
    order=sorted(range(len(queries)),key=lambda i:hashlib.sha256(str(i).encode()).digest())
    if phase=="confirm":
        return np.asarray(order[256:2304])
    if phase=="dev":
        return np.asarray(order[:256])
    tree=ast.parse(prior_service.read_text(encoding="utf-8-sig"))
    function,=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=="partitions"]
    ns={"hashlib":hashlib,"np":np}
    exec(compile(ast.Module(body=[function],type_ignores=[]),str(prior_service),"exec"),ns)
    return ns["partitions"](queries)[1]

def merge(a_scores,a_labels,b_scores,b_labels):
    scores=torch.cat((a_scores,b_scores),dim=1)
    labels=torch.cat((a_labels,b_labels),dim=1)
    # Both candidates are already sorted by score then label. All newly added
    # labels exceed all prior labels, so stable ordering preserves ties.
    ix=torch.argsort(scores,descending=True,stable=True,dim=1)[:,:10]
    return scores.gather(1,ix),labels.gather(1,ix)

def update(q, database, start, end, tile, scores, labels):
    for a in range(start,end,tile):
        b=min(end,a+tile)
        xb=torch.as_tensor(np.array(database[a:b],dtype=np.float64),device=q.device)
        for j in range(0,len(q),256):
            sl=slice(j,min(j+256,len(q)))
            dots=q[sl] @ xb.T
            ix=torch.argsort(dots,dim=1,descending=True,stable=True)[:,:10]
            score,ids=merge(scores[sl],labels[sl],dots.gather(1,ix),ix+a)
            scores[sl],labels[sl]=score,ids
    return scores,labels

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--phase",choices=["dev","confirm","service"],required=True)
    p.add_argument("--base",required=True,type=Path)
    p.add_argument("--queries",required=True,type=Path)
    p.add_argument("--prior-service",required=True,type=Path)
    p.add_argument("--scale",type=int,required=True)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--device",default="cuda")
    a=p.parse_args()
    db,queries=load_fbin(a.base),load_fbin(a.queries)
    source_ids=query_rows(queries,a.phase,a.prior_service)
    assert len(db)>=a.scale+(3840 if a.phase=="service" else 0)
    q=torch.as_tensor(np.array(queries[source_ids],dtype=np.float64),device=a.device)
    scores=torch.full((len(q),10),float("-inf"),device=q.device,dtype=q.dtype)
    labels=torch.full(scores.shape,-1,device=q.device,dtype=torch.int64)
    a.out.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    update(q,db,0,a.scale,8192,scores,labels)
    assert (labels>=0).all()
    for u in ([16,64,256] if a.phase=="service" else [0]):
        stem=f"{a.phase}_{a.scale}"+(f"_u{u}" if u else "")
        s,l=scores.clone(),labels.clone()
        ids=[l.cpu().numpy().copy()]
        for epoch in (range(15) if u else []):
            update(q,db,a.scale+epoch*u,a.scale+(epoch+1)*u,8192,s,l)
            ids.append(l.cpu().numpy().copy())
        tmp=a.out/(stem+".part")
        with tmp.open("wb") as f:np.savez_compressed(f,query_ids=source_ids,top10=np.stack(ids))
        tmp.replace(a.out/(stem+".npz"))
        (a.out/(stem+".json")).write_text(json.dumps(dict(query_pool=a.phase,queries=len(q),scale=a.scale,
            append=u,epochs=len(ids),base=str(a.base),query_source=str(a.queries),
            metric="inner product, exhaustive tiled FP64 BLAS on original float32 vectors, ascending label ties",
            torch=torch.__version__,device=str(q.device),seconds=time.perf_counter()-start,
            implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))
        print(stem,len(ids),len(q),flush=True)

if __name__=="__main__":
    main()
