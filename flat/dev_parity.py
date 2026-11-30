"""Untimed Flat development parity and forced-reset checks on the sealed 100k development inputs."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import hnswlib
import numpy as np


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    return native


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    seals = {"100000_20261030.index":"bc935b26b225be49cf5201f444f679584e55e0c434b27d77a2e0b2aea63d7c65",
             "dev.raw":"2a58b67ac7e2693aad766303f00f9b42dfeb9c5cf64f696e4ee8b3a277e04c04",
             "dev_ids.txt":"a9b5b5c15293cf8d881cd789e5b76929169d4fdb7bb926cd0e551b813cd215b0",
             "base.fbin":"ea9d07246273aaf1ee255894ccab314e14f6a276fb53b4c697611d003fa3b67b"}
    for filename, sealed in seals.items():
        if digest(args.data / filename) != sealed:
            raise ValueError(f"Input seal mismatch: {filename}")
    flat = module("tkde_flat", args.flat)
    flat8 = module("hnsw_observer", args.flat8)
    input_ids = np.loadtxt(args.data/"dev_ids.txt", dtype=np.int64)
    queries = np.fromfile(args.data/"dev.raw", np.float32).reshape(256,200)
    vectors = np.fromfile(args.data/"base.fbin",np.float32,16*200,offset=8+100000*200*4).reshape(16,200)
    labels = np.arange(100000,100016,dtype=np.uint64)
    snap = str(args.data/"100000_20261030.index")
    capacity = 102000
    oracle = hnswlib.Index(space="ip",dim=200)
    oracle.load_index(snap,max_elements=capacity)
    oracle.set_ef(128)
    before = oracle.knn_query(queries,k=10,num_threads=1)
    oracle.add_items(vectors,labels,num_threads=1)
    after = oracle.knn_query(queries,k=10,num_threads=1)
    del oracle
    evidence = {"query_ids":input_ids,"before_ids":before[0],"before_bits":before[1].view(np.uint32),
                "after_ids":after[0],"after_bits":after[1].view(np.uint32)}
    summaries, recorded = {}, {}
    failure = args.output/"verification_failed.json"
    if failure.exists():
        raise RuntimeError("Unresolved earlier development failure")

    def equal(actual, expected, policy, stage, i):
        if not np.array_equal(actual,expected):
            failure.write_text(json.dumps(dict(policy=policy,stage=stage,query_id=int(input_ids[i]),
                actual=np.asarray(actual).tolist(),expected=np.asarray(expected).tolist()),indent=2)+"\n")
            raise RuntimeError(f"{policy}/{stage}/{input_ids[i]}; witness retained")

    for policy in ("flat8","flat32g","flat32o","flatSg","flatSo","tiny_map"):
        params = (snap,200,"ip",capacity,128,True)
        optimistic = policy in ("flat32o","flatSo")
        instrumented = policy != "flat8"
        sparse = policy in ("flatSg","flatSo","tiny_map")
        if instrumented:
            idx = flat.Index(*params,sparse,2 if policy=="tiny_map" else 8192,0 if sparse else capacity+41)
        else:
            idx = flat8.Index(*params)
        old = []
        valid = lambda q,row: idx.validate(q,row[2]) if optimistic else idx.valid(*row[2:])
        query = lambda q: idx.record(q,10) if optimistic else idx.query(q,10,True)
        for stage, reference in (("before",before),("after",after)):
            for i,q in enumerate(queries):
                row = query(q)
                equal(row[0],reference[0][i],policy,stage+"_ids",i)
                equal(row[1].view(np.uint32),reference[1][i].view(np.uint32),policy,stage+"_bits",i)
                equal(valid(q,row),True,policy,stage+"_fresh_certificate",i)
                if not instrumented:
                    recorded[stage,i]=(row[2],row[3],row[4],row[5])
                elif policy!="tiny_map" or stage=="before":
                    nodes,versions,entry,level=recorded[stage,i]
                    cert=row[2]
                    equal(cert[2::2],nodes,policy,stage+"_all_nodes",i)
                    equal(cert[3::2],versions,policy,stage+"_versions",i)
                    equal(cert[:2],[entry,level],policy,stage+"_entry_level",i)
                    equal(cert.nbytes,8+8*len(nodes),policy,stage+"_bytes",i)
                if stage=="before":
                    old.append(row)
            if stage=="before":
                idx.append(vectors,labels)
        mask=np.array([valid(q,row) for q,row in zip(queries,old)],dtype=bool)
        for i in np.flatnonzero(mask):
            equal(old[i][0],after[0][i],policy,"cached_ids",i)
            equal(old[i][1].view(np.uint32),after[1][i].view(np.uint32),policy,"cached_bits",i)
        if policy=="tiny_map":
            equal(mask,np.zeros(len(mask),bool),policy,"no_old_generation",0)
            if not idx.log_resets():
                raise ValueError("Tiny map failed to exercise reset")
        elif instrumented:
            equal(mask,evidence["flat8_mask"],policy,"flat8_mask",0)
        if instrumented:
            state=idx.state_breakdown()
            equal(state["state_total_bytes"],idx.version_bytes(),policy,"accounting",0)
            equal(state["state_total_bytes"],sum(v for k,v in state.items() if k!="state_total_bytes"),
                  policy,"state_sum",0)
            if not sparse:
                equal(state["state_versions_bytes"],4*(capacity+41),policy,"separate_capacity",0)
        else:
            state={"state_versions_bytes":idx.version_bytes()}
        evidence[policy+"_mask"]=mask
        summaries[policy]=dict(queries=len(mask),admitted=int(mask.sum()),state=state,
                               resets=idx.log_resets() if instrumented else 0)
        del old,idx
    npz=args.output/"development_parity.npz"
    np.savez_compressed(npz,**evidence)
    receipt=dict(scope="development",inputs=seals,policies=summaries,
                 binaries={p.name:digest(p) for p in [Path(hnswlib.__file__),args.flat8,args.flat]},
                 npz_sha256=digest(npz))
    (args.output/"development_parity.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("data","flat8","flat","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    main(parser.parse_args())
