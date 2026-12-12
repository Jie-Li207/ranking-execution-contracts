"""Integration check on the 256 development queries only, outside formal timing."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from suite import ROOT, check_masks, configs, fbin, grid, native_verify, partitions, run, trace_for
from storage import atomic_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("inputs","out","template","scratch"):
        parser.add_argument("--"+arg,type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    args.scratch.mkdir(parents=True,exist_ok=True)
    if (args.out/"verification_failed.json").exists():
        raise RuntimeError("Earlier development parity failure")
    n=100000
    gallery=fbin(args.inputs/"base.fbin",n+16)
    allq=fbin(args.inputs/"queries.fbin",100000)
    dev,_=partitions(allq)
    qs=np.array(allq[dev])
    snapshot=args.inputs/"100000_20261030.index"
    a=SimpleNamespace(dataset="t2i",scale=n,gallery=gallery,requests=512,
                      measurement_class="development_only",cpus=[0,1,2],official_ids=dev,
                      warm_queries=qs[:32],scratch=args.scratch,db_template=args.template)
    cfg=dict(configs(ROOT,"E10",1000000)[0][0],name="development",update=16,bytes=16*2**20)
    oracle=native_verify.build_oracle(args.out/"dev_reference.npz",snapshot,n,16,qs,gallery[n:],512)
    seed=20261031
    expected=trace_for(seed,cfg,512,len(qs))
    comparisons={}
    checks={}
    for p,c in grid("E16")[0][2]:
        a.guard_capacity=c
        a.touch_eligibility=p in ("beam","compact")
        row=run(a,cfg,seed,p,qs,gallery[n:],snapshot,"ip",200,args.out)
        row.update(native_verify.verify(args.out,row,oracle,None,expected),status="verified")
        comparisons[p]=row
        check_masks(args.out,comparisons,cfg["name"],seed)
        checks[row["label"]]={k:row[k] for k in ("hits","guard_resets","id_drift_pct","distance_drift_pct","join_err_pct","state_total_bytes")}
    atomic_json(args.out/"development_only.json",dict(queries=len(qs),requests=512,receipts=checks))


if __name__=="__main__":
    main()
