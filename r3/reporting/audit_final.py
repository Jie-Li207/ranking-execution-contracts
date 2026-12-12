"""Independently verify scientific conclusions directly inside the final R3 ZIP."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import struct
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np


def records(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"),newline="")))


def archive_csv(archive, path):
    return records(archive.read(path))


def exact(actual, expected, context):
    if actual != expected:
        raise ValueError((context, actual, expected))


def numeric(actual, expected, context):
    if not math.isclose(float(actual),float(expected),rel_tol=1e-12,abs_tol=1e-12):
        raise ValueError((context,actual,expected))


def coverage(archive):
    base="results/E13/"
    final=archive_csv(archive,base+"coverage.csv")
    scope=archive_csv(archive,base+"contract_scope.csv")
    per_query=archive_csv(archive,base+"recall_per_query.csv")
    summary,=archive_csv(archive,base+"recall.csv")
    prof=json.loads(archive.read(base+"coverage_provenance.json"))
    n=int(prof["confirmation_queries"])
    exact((n,len(final),len(scope)),(2048,36,8),"10M protocol")
    na={(r["mutation"],r["amount"],r["variant"]) for r in scope if r["reason"]}
    groups=defaultdict(list)
    for r in final:groups[(r["mutation"],r["amount"])].append(r)
    total=accepted=cases_seen=0
    for (mutation,amount),group in groups.items():
        prefix=base+f"coverage_raw/{mutation}_{amount}/"
        oq=gzip.decompress(archive.read(prefix+"oracle.bin.gz"))
        exact(len(oq),2*n*120,prefix)
        equal=[oq[120*i:120*(i+1)]==oq[120*(n+i):120*(n+i+1)] for i in range(n)]
        observed=defaultdict(dict)
        for q in records(gzip.decompress(archive.read(prefix+"queries.csv.gz"))):
            i=int(q["query_ordinal"])
            exact(int(q["answer_equal"]),int(equal[i]),(prefix,"ordered IDs and distance bits",i))
            if i in observed[q["variant"]]:raise ValueError("Duplicate query")
            observed[q["variant"]][i]=int(q["admit"])
        for r in group:
            policy=r["variant"]
            if (mutation,amount,policy) in na:
                exact((mutation!="append",policy in ("Flat","Tiered"),r["admitted"],policy in observed),(True,True,"N/A",False),(prefix,policy))
                continue
            v=observed[policy]
            exact(set(v),set(range(n)),prefix)
            k=sum(v.values())
            false=sum(flag and not equal[i] for i,flag in v.items())
            exact((int(r["admitted"]),int(r["total"]),int(r["false_adm"]),false),(k,n,0,0),(prefix,policy))
            numeric(r["coverage_pct"],100*k/n,r)
            total+=n
            accepted+=k
            cases_seen+=1
            if mutation=="append" and amount=="1024" and policy in ("B0","Flat"):
                if policy=="B0":b0=k
                else:flat=k
        if mutation=="append" and amount=="16":
            native=[struct.unpack_from("<10Q",oq,i*120) for i in range(n)]
    with np.load(io.BytesIO(archive.read(base+"build/confirm_10000000.npz")),allow_pickle=False) as truth:
        gold=truth["top10"][0]
        ids=truth["query_ids"]
    exact((len(per_query),gold.shape,len(ids)),(n,(n,10),n),"recall grid")
    overlap=0
    for i,r in enumerate(per_query):
        g=tuple(map(int,gold[i]))
        exact((i,int(ids[i]),native[i],g),
              (int(r["query_ordinal"]),int(r["query_id"]),tuple(map(int,r["native_labels"].split())),tuple(map(int,r["exact_labels"].split()))),"recall labels")
        count=len(set(g)&set(native[i]))
        exact(count,int(r["overlap_at_10"]),r)
        overlap+=count
    exact((int(summary["total_overlap"]),int(summary["total_labels"])),(overlap,n*10),"recall sum")
    numeric(summary["recall_at_10"],overlap/(n*10),"recall ratio")
    return dict(variants_cases=cases_seen,out_of_scope=len(na),checks=total,admissions=accepted,false=0,
                H5=b0*100>=80*n and flat*100>=50*n,B0=b0,Flat=flat,queries=n,recall_hits=overlap,recall_labels=n*10)


def service_comparisons(archive,report):
    summary={}
    for stage,filename in [("E10","paired"),("E12","tradeoff"),("E14","paired"),("E13","paired")]:
        path=f"results/{stage}/"
        final=archive_csv(archive,path+filename+".csv")
        schedules=archive_csv(archive,path+"schedules.csv")
        by=defaultdict(dict)
        def key(r):return (r["scale"],r["append_per_txn"],r["budget_mib"],r.get("alpha",""),r["policy"])
        for s in schedules:
            k=key(s)
            seed=int(s["seed"])
            if seed in by[k]:raise ValueError("Duplicate service seed")
            by[k][seed]=s
        all_rows=feasible=points=wins=0
        unavailable=[]
        for line,r in enumerate(final,2):
            k=key(r)
            seeds=sorted(by[k])
            measured=(r["status"]=="verified")
            if not measured:
                exact(r["status"],"N/A",k)
                if not r["reason"] or any(by[k][s]["reason"]!=r["reason"] for s in seeds):raise ValueError(k)
                if r.get("required_bytes"):
                    if int(r["required_bytes"])<=int(r["budget_mib"])*2**20:raise ValueError(k)
                unavailable.append((line,list(k),r.get("required_bytes",""),r["reason"]))
            if r["policy"] not in ("beam_optimistic","compact_beam_optimistic"):continue
            all_rows+=1
            if not measured:continue
            estimates=[]
            for baseline,columns in [("footprint",("speedup_vs_footprint","ci_fp_lo","ci_fp_hi")),("global",("speedup_vs_full","ci_full_lo","ci_full_hi"))]:
                other=by[(*k[:-1],baseline)]
                exact(sorted(other),seeds,(k,"paired seeds"))
                if any(other[s]["status"]!="verified" for s in seeds):
                    exact(tuple(r.get(c,"") for c in columns),("","",""),(k,baseline))
                    continue
                ratios=np.array([float(other[s]["wall_seconds"])/float(by[k][s]["wall_seconds"]) for s in seeds])
                sample=np.random.default_rng(20261030).integers(0,len(seeds),(2000,len(seeds)))
                low,high=np.quantile(np.median(ratios[sample],axis=1),[0.025,0.975])
                measured_ci=(np.median(ratios),low,high)
                for c,value in zip(columns,measured_ci):numeric(r[c],value,(stage,line,c))
                estimates.append(measured_ci)
            if len(estimates)==2:
                feasible+=1
                points+=int(all(v[0]>1 for v in estimates))
                wins+=int(all(v[1]>1 for v in estimates))
        tag="E13b" if stage=="E13" else stage
        fragment=f"| {tag} | {all_rows} | {feasible} | {points} | {wins} |"
        if fragment not in report:raise ValueError(("Missing overall comparison in ZIP",fragment))
        summary[tag]=dict(beam_cells=all_rows,paired=feasible,point_wins=points,lower_ci_wins=wins,
                          unavailable=unavailable,total_requests=sum(int(r["requests"]) for r in schedules if r["status"]=="verified"))
    return summary


def service_raw(archive):
    prefix="results/E13/service_runs/10000000/"
    completed=json.loads(archive.read(prefix+"completed.json"))["receipts"]
    index=[r for r in archive_csv(archive,"results/service_references/index.csv") if r["experiment"]=="E13"]
    oracles={}
    for r in index:
        data=archive.read("results/service_references/"+r["oracle_npz"])
        exact(hashlib.sha256(data).hexdigest(),r["oracle_sha256"],"10M service oracle hash")
        with np.load(io.BytesIO(data),allow_pickle=False) as src:oracles[r["oracle_sha256"]]={k:src[k] for k in src.files}
    runs=requests=na=0
    trace_digests={}
    for name,sha in completed.items():
        rd=archive.read(prefix+"raw/"+name)
        exact(hashlib.sha256(rd).hexdigest(),sha,name)
        receipt=json.loads(rd)
        if receipt["status"]=="N/A":
            if not receipt["reason"]:raise ValueError(name)
            na+=1
            continue
        source=oracles[receipt["oracle_sha256"]]
        raw=archive.read(prefix+"raw/"+receipt["label"]+".npz")
        exact(hashlib.sha256(raw).hexdigest(),receipt["npz_sha256"],name)
        with np.load(io.BytesIO(raw),allow_pickle=False) as arr:
            epoch,slots=arr["epochs"],arr["trace"]
            ids,distance_bits,revs=arr["ids"],arr["distances"].view(np.uint32),arr["values"]
        exact(len(epoch),int(receipt["requests"]),name)
        key=receipt["config"]["name"],int(receipt["seed"])
        trace=hashlib.sha256(slots.tobytes()).hexdigest()
        exact(trace_digests.setdefault(key,trace),trace,(key,"paired request order"))
        if not np.array_equal(ids,source["ids"][epoch,slots]):raise ValueError((name,"ordered IDs"))
        if not np.array_equal(distance_bits,source["distances"][epoch,slots].view(np.uint32)):raise ValueError((name,"float32 distance bits"))
        keys=source["revision_id"]
        vals=source["revision_value"]
        # Reconstruct revisions by immutable epoch dictionaries independently of the service's vectorized join.
        for e in np.unique(epoch):
            sl=slice(*source["offsets"][e:e+2])
            revisions=dict(zip(keys[sl],vals[sl]))
            chosen=epoch==e
            wanted=np.fromiter((revisions.get(v,0) for v in ids[chosen].ravel()),dtype=np.int32)
            if not np.array_equal(revs[chosen].ravel(),wanted):raise ValueError((name,"joined revision"))
        runs+=1
        requests+=len(epoch)
    return dict(runs=runs,requests=requests,unavailable_trials=na,distinct_paired_schedules=len(trace_digests))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip",type=Path)
    args=parser.parse_args()
    with zipfile.ZipFile(args.zip) as archive:
        report=archive.read("REPORT.md").decode("utf-8-sig")
        native=coverage(archive)
        combined=service_comparisons(archive,report)
        raw=service_raw(archive)
        exact(raw["requests"],combined["E13b"]["total_requests"],"10M measured request count")
        hypotheses=archive_csv(archive,"paper_fill/hypotheses.csv")
        h5,=[s for s in hypotheses if s["hypothesis"]=="H5"]
        exact(h5["decision"],"成立" if native["H5"] else "不成立","H5")
        for n in ("B0","Flat"):
            if f"{native[n]:,}/{native['queries']:,}" not in h5["finding"]:raise ValueError(("missing H5 numerator",n))
        print(json.dumps(dict(coverage=native,comparisons=combined,service_raw=raw),indent=2,ensure_ascii=False))


if __name__=="__main__":
    main()
