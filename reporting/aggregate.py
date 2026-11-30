"""Verify and aggregate a fully completed, preregistered experiment service grid."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
REPO=HERE.parent
R3_NAMES={"footprint":"flat8","beam_optimistic":"beam","compact_beam_optimistic":"compact"}
FLATS=("flat8","flat32g","flat32o","flatSg","flatSo")
GUARDS=("compact","compactNT","beam")
STATE=tuple("state_"+s+"_bytes" for s in ("versions","shadow","map","log","eligibility","control","total"))
EXTRA=("guard_resets","entry_bytes_median","payload_peak_bytes","writer_seconds_total",*STATE)
DRIFT=("id_drift_pct","set_drift_pct","distance_drift_pct","join_err_pct","joined_row_err_pct","own_id_join_err_pct")
CELLS={"G0":((16,16),),"E16":((16,16),(16,64),(64,64),(256,64)),"E18":((64,64),(256,64)),
       "E17":((1024,128),(4096,128)),"E19":((16,64),(16,128),(64,128))}
BASELINES={"none":("speedup_vs_none","ci_lo","ci_hi"),"global":("speedup_vs_full","ci_full_lo","ci_full_hi"),
           "flat8":("speedup_vs_flat8","ci_flat8_lo","ci_flat8_hi"),"flatSo":("speedup_vs_flatSo","ci_flatSo_lo","ci_flatSo_hi"),
           "flat32g":("speedup_vs_flat32g","ci_flat32g_lo","ci_flat32g_hi")}

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""): h.update(chunk)
    return h.hexdigest()

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def csvrows(path):
    with path.open(encoding="utf-8-sig",newline="") as f: return list(csv.DictReader(f))

def write_csv(path,rows):
    if not rows: raise ValueError("Refusing to create empty summary "+str(path))
    fields=list(dict.fromkeys(k for r in rows for k in r))
    tmp=path.with_suffix(".tmp")
    with tmp.open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    tmp.replace(path)

def require(ok,message):
    if not ok: raise ValueError(message)

def specs(exp,u,b):
    if exp=="G0": return {p:{"original"} for p in ["none","global","flat8","beam","compact"]}
    if exp=="E16": policies=["none","global",*FLATS,"compact","compactNT"]+(["beam"] if (u,b)==(16,16) else [])
    if exp=="E18": policies=["global","flatSo","compact","compactNT"]
    if exp=="E17": policies=["none","global","flat32o","flatSo","compact","compactNT"]
    if exp=="E19": policies=["none","global","flat8","flat32o","flatSo","compact","compactNT"]
    return {p:({"default","sized"} if exp in ("E16","E18") else {"sized"}) if p in GUARDS else
            ({"sized"} if p in ("flatSo","flatSg") else {"na"}) for p in policies}

def paired(ratios):
    values=np.asarray(ratios,dtype=np.float64)
    draws=np.random.default_rng(20261030).integers(0,len(values),(2000,len(values)))
    lo,hi=np.quantile(np.median(values[draws],axis=1),[.025,.975])
    return float(np.median(values)),float(lo),float(hi)

def trial_metrics(r,legacy):
    hit=100*r["hits"]/r["requests"]
    metrics={k:r[k] for k in ("wall_seconds","throughput","admitted_after_update","evictions","p50_ms","p95_ms","p99_ms",
                              "hits","validation_seconds","recording_seconds","realized_repeat_pct",*DRIFT)}
    require(all(r[k]==0 for k in DRIFT),"Exact service drift in "+r["label"])
    tx=[v["transaction_seconds"] for v in r["updates"]]
    require(len(tx)==15 and all(math.isfinite(v) and v>=0 for v in tx),"Incomplete transaction metrics in "+r["label"])
    metrics.update(hit_pct=hit,peak_aux_mib=r["peak_auxiliary_payload_bytes"]/2**20,
                   writer_seconds_total=sum(tx),writer_wall_pct=100*sum(tx)/r["wall_seconds"],transaction_seconds_median=float(np.median(tx)))
    if not legacy:
        for k in EXTRA: metrics[k]=r[k]
        require(r["state_total_bytes"]==sum(r[k] for k in STATE[:-1]),"State accounting mismatch "+r["label"])
        require(r["peak_auxiliary_payload_bytes"]==r["payload_peak_bytes"]+r["state_total_bytes"],"Peak allocation mismatch "+r["label"])
        require(r["peak_auxiliary_payload_bytes"]<=r["config"]["bytes"],"Trial exceeds byte budget "+r["label"])
        require(math.isclose(sum(tx),r["writer_seconds_total"],rel_tol=1e-12),"Writer time mismatch "+r["label"])
    return metrics

def inputs(exp,out,run):
    require(not (run/"raw/verification_failed.json").exists(),"Blocking exact-service witness in "+str(run))
    plan=read_json(run/"provenance.json"); done=read_json(run/"completed.json")
    ns=int(done["schedules"])
    require(ns==20 or exp=="E19" and 5<=ns<=20,"Schedule count outside protocol")
    require(done.get("requests_per_trial",4096)==4096,"Incorrect request count")
    seeds=list(range(20261031,20261031+ns)); scale=10000000 if exp=="E19" else 1000000
    results={}; labels=set()
    for filename,expected in done["receipts"].items():
        require(Path(filename).name==filename and filename.endswith(".verified.json"),"Invalid receipt filename")
        file=run/"raw"/filename
        require(digest(file)==expected,"Modified receipt "+filename); r=read_json(file)
        require(filename==r["label"]+".verified.json" and r["label"] not in labels,"Duplicate/mismatched receipt label "+filename)
        labels.add(r["label"])
        config=r["config"]; u=config["update"]; b=config["bytes"]//2**20
        require((u,b) in CELLS[exp] and r["scale"]==scale and r["seed"] in seeds,"Receipt outside registered grid "+filename)
        require(config["rho"]==.5 and config["window"]==1024 and config["clients"]==config["join_slots"]==1,"Wrong workload "+filename)
        p=R3_NAMES.get(r["policy"],r["policy"]) if exp=="G0" else r["policy"]
        cap="original" if exp=="G0" else r["guard_capacity"]
        require(cap in ("sized","default","na","original"),"Unknown capacity in "+filename)
        key=(u,b,p,cap,r["seed"]);require(key not in results,"Duplicate paired result "+str(key))
        if r["status"]=="verified":
            require(r["requests"]==4096,"Incomplete request trace "+filename)
            npz=file.with_name(r["label"]+".npz"); require(digest(npz)==r["npz_sha256"],"Changed request evidence "+filename)
            with np.load(npz,allow_pickle=False) as raw:
                trace=raw["trace"]; hits=raw["cache_hit"]
                require(trace.shape==hits.shape==(4096,) and hits.dtype==bool and int(hits.sum())==r["hits"],"Invalid hit trace "+filename)
                r["_hit_digest"]=hashlib.sha256(hits.tobytes()).hexdigest()
                r["_request_digest"]=hashlib.sha256(trace.tobytes()).hexdigest()
        else:
            require(r["status"]=="N/A" and r.get("reason")=="shared state exceeds configured byte budget" and
                    r.get("required_bytes",0)>b*2**20,
                    "Unexpected/unexplained N/A "+filename)
        results[key]=r
    # With baseline naming, planned values already include policy alone; experiment also appends its capacity.
    planned=plan["policy_order"]
    recorded={block+"_"+(policy if isinstance(policy,str) else "_".join(policy))
              for block,policies in planned.items() for policy in policies}
    require(recorded==labels,"Receipt labels differ from randomized policy order")
    require(labels=={p.name[:-14] for p in (run/"raw").glob("*.verified.json")},"Unexpected raw receipt")
    for u,b in CELLS[exp]:
        assignments=specs(exp,u,b); actual={(p,c) for (uu,bb,p,c,_) in results if (uu,bb)==(u,b)}
        require({p for p,_ in actual}==set(assignments),f"Missing/unregistered policy in {(u,b)}")
        for p,caps in assignments.items():
            observed={c for pp,c in actual if p==pp}
            require(observed==caps,f"Missing/repeated capacity for {u}/{b}/{p}")
        for p,cap in actual:
            require([s for s in seeds if (u,b,p,cap,s) in results]==seeds,f"Missing paired seeds {u}/{b}/{p}/{cap}")
        for s in seeds:
            requests={r["_request_digest"] for (uu,bb,pp,cap,ss),r in results.items() if (uu,bb,ss)==(u,b,s) and r["status"]=="verified"}
            require(len(requests)==1,f"Unpaired request order for {u}/{b}/{s}")
    return plan,done,results,seeds

def matrix(exp,results,seeds,out,compact_variant):
    stats=[];schedules=[];distributions=[];states=[];h8=[]
    for u,b in CELLS[exp]:
        groups={(p,c):[results[u,b,p,c,s] for s in seeds] for uu,bb,p,c,s0 in results if (u,b)==(uu,bb) and s0==seeds[0]}
        if exp=="E16":
            rw=[next(rows for (name,_),rows in groups.items() if name==p) for p in ("flat8","flat32g","flatSg")]
            eligible=all(r["status"]=="verified" and r["evictions"]==0 for rows in rw for r in rows)
            for i,s in enumerate(seeds):
                records=[rows[i] for rows in rw]; matched=len({r.get("_hit_digest") for r in records})==1
                counts=len({r.get("admitted_after_update") for r in records})==1
                evidence=dict(append_per_txn=u,budget_mib=b,seed=s,eligible=eligible,mask_equal=matched,
                              admissions_equal=counts,**{p+"_evictions":r.get("evictions") for p,r in zip(("flat8","flat32g","flatSg"),records)})
                evidence.update({p+"_mask_sha256":r.get("_hit_digest") for p,r in zip(("flat8","flat32g","flatSg"),records)})
                h8.append(evidence)
                if eligible and not(matched and counts):
                    write_csv(out/"H8_blocking_witness.csv",[evidence])
                    raise ValueError(f"H8 blocking disagreement {u}/{b}/{s}")
        for (p,cap),rows in sorted(groups.items()):
            base=dict(scale=rows[0]["scale"],append_per_txn=u,budget_mib=b,policy=p,guard_capacity=cap,
                      compact_variant=compact_variant if p in ("compact","compactNT") else "",
                      touch=rows[0].get("touch",p in ("beam","compact")))
            na=[r for r in rows if r["status"]=="N/A"]
            if na:
                require(len(na)==len(rows) and len({r["reason"] for r in na})==1,"Mixed N/A cell")
                available={k:na[0].get(k) for k in STATE}
                require(all(all(r.get(k)==available[k] for k in STATE) for r in rows),"Inconsistent N/A allocation")
                detail=dict(status="N/A",reason=na[0]["reason"],required_bytes=na[0]["required_bytes"],**available)
                stats.append(dict(base,**detail,scheduled=len(seeds),schedules=0));states.append(dict(base,**detail))
                distributions.append(dict(base,status="N/A",reason=na[0]["reason"]))
                for r in rows: schedules.append(dict(base,seed=r["seed"],**detail))
                continue
            measurements=[trial_metrics(r,exp=="G0") for r in rows]
            record=dict(base,status="verified",schedules=len(seeds),scheduled=len(seeds),measurement_class=rows[0]["measurement_class"])
            distribution=dict(base,status="verified",schedules=len(seeds))
            for r,m in zip(rows,measurements):
                schedules.append(dict(base,seed=r["seed"],status="verified",measurement_class=r["measurement_class"],
                                      requests=r["requests"],label=r["label"],**m))
            for k in measurements[0]:
                v=[m[k] for m in measurements]
                if all(x is None for x in v):
                    record[k]=None;continue
                require(all(x is not None and math.isfinite(x) for x in v),"Nonfinite/partial "+k)
                q=np.quantile(v,[.25,.5,.75,.95,.99]);record[k]=float(q[1])
                for tag,val in zip(("q25","median","q75","p95","p99"),q): distribution[k+"_"+tag]=float(val)
            for baseline,columns in BASELINES.items():
                refs=next((v for (q,_),v in groups.items() if q==baseline),None)
                triplet=("","","") if refs is None or any(r["status"]!="verified" for r in refs) else paired(
                    [ref["wall_seconds"]/r["wall_seconds"] for ref,r in zip(refs,rows)])
                record.update(zip(columns,triplet))
            record.update(speedup_vs_footprint=record["speedup_vs_flat8"],ci_fp_lo=record["ci_flat8_lo"],ci_fp_hi=record["ci_flat8_hi"])
            record["writer_limited"]=record["writer_wall_pct"]>50
            stats.append(record);distributions.append(distribution)
            if exp!="G0":
                states.append(dict(base,status="verified",schedules=len(seeds),**{k:record[k] for k in (*STATE,"guard_resets","entry_bytes_median","payload_peak_bytes")}))
    return stats,schedules,distributions,states,h8

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("experiment",choices=CELLS)
    ap.add_argument("--results",type=Path,default=REPO/"results")
    ap.add_argument("--r3-reference",type=Path,default=REPO.parent/"work/r4_pack_input/RankingContracts_ExperimentPack_R4/r3_results_ref/E10/paired.csv")
    a=ap.parse_args(); exp=a.experiment
    out=a.results/exp/("anchor" if exp=="G0" else "")
    run=out/("run" if exp=="G0" else ("runs/10000000" if exp=="E19" else "runs/1000000"))
    plan,done,data,seeds=inputs(exp,out,run)
    if exp=="G0":
        variant=plan["compact_build"]["variant"]
    else:
        compact,=[build for build in plan["headers"] if build["variant"]=="B2R"]
        binary_sha,=[sha for name,sha in plan["binaries"].items() if "contract_guard_compact." in name]
        require(binary_sha in compact["sha256"].values(),"Compact variant does not match its compiled binary")
        variant=compact["variant"]
    stats,schedules,distributions,states,h8=matrix(exp,data,seeds,out,variant)
    for name,rows in [("paired",stats),("schedules",schedules),("distributions",distributions),("state_breakdown",states),("h8",h8)]:
        if rows: write_csv(out/(name+".csv"),rows)
    if exp=="E18":
        effects=[]
        contrasts=[("touch off at default",("compact","default"),("compactNT","default")),
                   ("touch off at sized",("compact","sized"),("compactNT","sized")),
                   ("size at touch on",("compact","default"),("compact","sized")),
                   ("size at touch off",("compactNT","default"),("compactNT","sized")),
                   ("both changes",("compact","default"),("compactNT","sized")),
                   ("both changes vs sparse Flat",("flatSo","sized"),("compactNT","sized"))]
        for u,b in CELLS[exp]:
            for name,reference,target in contrasts:
                by_seed=lambda pc:{r["seed"]:r for r in schedules if (r["append_per_txn"],r["budget_mib"],r["policy"],r["guard_capacity"])==(u,b,*pc) and r["status"]=="verified"}
                lhs,rhs=by_seed(reference),by_seed(target)
                comparison=dict(append_per_txn=u,budget_mib=b,contrast=name,reference_policy=reference[0],reference_capacity=reference[1],
                                target_policy=target[0],target_capacity=target[1])
                if len(lhs)==len(rhs)==len(seeds):
                    ratio,lo,hi=paired([lhs[s]["wall_seconds"]/rhs[s]["wall_seconds"] for s in seeds])
                    comparison.update(status="verified",schedules=len(seeds),speedup=ratio,ci_lo=lo,ci_hi=hi,
                                      hit_delta_pp=float(np.median([rhs[s]["hit_pct"]-lhs[s]["hit_pct"] for s in seeds])))
                else:comparison.update(status="N/A",reason="One or both compared policies cannot run under the registered budget")
                effects.append(comparison)
        write_csv(out/"ablation.csv",effects)
    if exp=="G0":
        comparisons=[]
        old=csvrows(a.r3_reference)
        for r in stats:
            p=r["policy"]
            if p not in ("flat8","compact","beam"): continue
            line,ref=next((i,v) for i,v in enumerate(old,2) if R3_NAMES.get(v["policy"])==p and (v["append_per_txn"],v["budget_mib"])==("16","16"))
            lo,hi=float(ref["ci_full_lo"]),float(ref["ci_full_hi"])
            comparisons.append(dict(policy=p,r3_csv_line=line,r3_speedup=ref["speedup_vs_full"],r3_lo=lo,r3_hi=hi,
                r4_speedup=r["speedup_vs_full"],r4_lo=r["ci_full_lo"],r4_hi=r["ci_full_hi"],r3_hit_pct=ref["hit_pct"],r4_hit_pct=r["hit_pct"],
                r4_point_inside_r3_interval=lo<=r["speedup_vs_full"]<=hi,intervals_overlap=r["ci_full_hi"]>=lo and r["ci_full_lo"]<=hi))
        write_csv(out/"anchor_comparison.csv",comparisons)
    prov=dict(aggregation_command=shlex.join([sys.executable,*sys.argv]),aggregation_python=sys.version,
         aggregation_numpy=np.__version__,git_commit_at_aggregation=subprocess.check_output(
         ["git","-C",REPO,"rev-parse","HEAD"],text=True).strip(),source_sha256=digest(Path(__file__)),
         raw_provenance_sha256=digest(run/"provenance.json"),completed_sha256=digest(run/"completed.json"),run=plan,
         hash_verified_receipts=len(done["receipts"]),requests=sum(r.get("requests",0) for r in data.values() if r["status"]=="verified"),
         bootstrap=dict(unit="paired schedule",draws=2000,seed=20261030),quantiles="linear, across schedule-level metrics",
         result_csv_sha256={p.name:digest(p) for p in out.glob("*.csv")})
    if exp=="G0": prov["original_reference"]=dict(path=str(a.r3_reference),sha256=digest(a.r3_reference))
    (out/"provenance.json").write_text(json.dumps(prov,indent=2)+"\n",encoding="utf8")
    (out/"cmd.txt").write_text(plan.get("command","")+"\nExperiment git "+str(plan.get("git_commit",plan.get("commit","")))+"\n"+
                              prov["aggregation_command"]+"\nAggregation git "+prov["git_commit_at_aggregation"]+"\n",encoding="utf8")
    print(exp,len(data),"sealed receipts;",len(stats),"policy cells")

if __name__=="__main__": main()
