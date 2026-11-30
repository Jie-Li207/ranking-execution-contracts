"""Independently read both experiment ZIPs, verify hashes and CRCs, and check the published evidence."""
import argparse
import csv
import hashlib
import io
import json
import math
import re
import stat
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

import numpy as np


def check(ok, *message):
    if not ok:raise ValueError(message)


def sha(stream):
    h=hashlib.sha256()
    for buf in iter(lambda:stream.read(4<<20),b""):h.update(buf)
    return h.hexdigest()


def text(z,member):
    return z.read(member).decode("utf-8-sig")


def rows(z,member):
    return list(csv.DictReader(io.StringIO(text(z,member),newline="")))


def replay_receipt(z):
    """Read both current receipts and the unchanged names in archived evidence."""
    current = "results/E20/verification.json"
    historical = "results/E20/review_release.json"
    return historical if current not in z.namelist() and historical in z.namelist() else current


def inventory(z):
    listed={}
    for line in text(z,"SHA256SUMS.txt").splitlines():
        digest,name=line.split("  ",1)
        check(re.fullmatch("[0-9a-f]{64}",digest) and name not in listed,"Malformed manifest",name)
        listed[name]=digest
    names=z.namelist()
    check(set(names)==set(listed)|{"SHA256SUMS.txt"} and len(names)==len(listed)+1,"Duplicate, absent or unlisted member")
    for item in z.infolist():
        name=item.filename
        check(not item.is_dir() and not stat.S_ISLNK(item.external_attr>>16) and
              not PurePosixPath(name).is_absolute() and ".." not in PurePosixPath(name).parts and "\\" not in name,
              "Unusable member",name)
        if name=="SHA256SUMS.txt":continue
        with z.open(item) as stream:
            # Reading to EOF also invokes ZipExtFile's decompressed CRC-32 check.
            check(sha(stream)==listed[name],"SHA-256 mismatch",name)
    return listed


def documented_omissions(full,compact,fhash,chash):
    readme="README_阅读说明.txt"
    check(readme in fhash and readme in chash,"Missing transfer instructions")
    compact_names=set(chash)
    extra=compact_names-set(fhash)
    check(not extra,"Unexpected compact-only members",sorted(extra))
    for name in compact_names-{readme}:
        check(fhash[name]==chash[name],"Different published bytes",name)
    excluded=set(fhash)-compact_names
    listing={}
    for line in text(compact,readme).splitlines():
        match=re.fullmatch(r"([0-9a-f]{64})  (\d+)  (.+)",line)
        if match:
            h,size,name=match.groups()
            check(name not in listing,"Duplicate compact omission",name)
            listing[name]=(h,int(size))
    check(set(listing)==excluded,"Omission list differs from full ZIP",sorted(excluded^set(listing))[:15])
    for name in excluded:
        check(listing[name]==(fhash[name],full.getinfo(name).file_size),"Wrong omission digest/size",name)
        check(not(name.startswith(("figures/","paper_fill/")) or PurePosixPath(name).suffix.lower() in
              {".csv",".json",".md",".py",".cpp",".hpp",".h",".sh",".ps1"}),"Required text or source missing from compact",name)
    for name in compact_names:
        check(PurePosixPath(name).suffix.lower() not in {".npz",".npy",".events",".oracle",".u32",".so",".bin",".fbin",".index",".sqlite",".vhdx"},
              "Unexpected raw member in compact",name)
        check(not name.startswith("native/"),"Binary in compact",name)
    return len(excluded)


def cross_references(z,partial):
    pat=re.compile(r"((?:results|references|paper_fill)/[\w./-]+\.csv)`?\s+L(\d+)(?:[–-](\d+))?")
    reading=["REPORT.md","paper_fill/text_snippets.md","results/hypotheses.csv"]
    reading += [n for n in z.namelist() if n.startswith("paper_fill/") and n.endswith(".tex")]
    used={}
    count=0
    for member in reading:
        prose=text(z,member)
        intervals=pat.findall(prose)
        if not partial and not intervals:raise ValueError(("No source row references",member))
        for source,first,last in intervals:
            if source not in used:
                data=rows(z,source);used[source]=len(data)+1
            check(2<=int(first)<=int(last or first)<=used[source],"Invalid one-based source row",member,source,first,last)
            count+=1
    return dict(references=count,source_csvs=len(used),checked_files=len(reading))


def e20(z):
    base="results/E20/"
    stats=rows(z,base+"replay.csv")
    details=rows(z,base+"query_checks.csv")
    witnesses=rows(z,base+"literal_stop_witnesses.csv")
    checks=rows(z,base+"native_witness_audit.csv")
    rc=json.loads(text(z,replay_receipt(z)))
    by_condition={}
    for r in stats:
        c=r["condition"]
        per=[q for q in details if q["condition"]==c]
        w=[a for a in witnesses if a["condition"]==c]
        audited,=[q for q in checks if q["condition"]==c]
        check(c not in by_condition and len(per)==len(set(q["query_id"] for q in per))==2048,"E20 partition",c)
        check(int(r["queries"])==2048 and sum(int(q["events_compared"]) for q in per)==int(r["events_compared"]),"E20 event count",c)
        gaps={q["query_id"] for q in per if int(q["literal_terminal_pop_gap"])}
        check(len(w)==len(gaps)==int(r["mismatches"])==int(r["literal_terminal_pop_gaps"])==int(audited["literal_witnesses_checked"]),
              "E20 literal terminal counts",c)
        check({t["query_id"] for t in w}==gaps and all(t["expected_op"]=="CAND_POP" and t["observed_op"] in ("8","9")
              and float(t["closest_pending"])>float(t["beam_bound"]) and t["pending_extremum_ids"] for t in w),
              "Unexplained E20 literal difference",c)
        check(sum(int(q["tie_events"]) for q in per)==int(r["tie_events"]),"E20 ties",c)
        for k in ("p4_path_mismatches","operational_mismatches"):
            check(int(r[k])==0 and all(int(q[k])==0 for q in per),"Unexplained replay difference",c,k)
        by_condition[c]=(int(r["events_compared"]),len(w),int(r["tie_events"]))
    check(set(by_condition)=={"plain","delete_1pct","attr_lt_5"},"Missing E20 condition")
    for n,h in rc["evidence"].items():check(hashlib.sha256(z.read(base+n)).hexdigest()==h,"Changed E20 receipt",n)
    verdict,=[h for h in rows(z,"results/hypotheses.csv") if h["hypothesis"]=="H14"]
    check(verdict["verdict"]==("不成立" if witnesses else "成立"),"H14 does not reflect its literal primary endpoint")
    return by_condition


def paired(z,stage):
    stem=f"results/{stage}/"
    finals=rows(z,stem+"paired.csv")
    ss=rows(z,stem+"schedules.csv")
    def cell(r):
        return (int(r["scale"]),int(r["append_per_txn"]),int(r["budget_mib"]),r["policy"],r["guard_capacity"])
    groups=defaultdict(dict)
    for s in ss:
        seed=int(s["seed"])
        group=groups[cell(s)]
        check(seed not in group,"duplicate schedule",stage,cell(s),seed)
        group[seed]=s
    check(len(finals)==len(groups)==len({cell(r) for r in finals}),"Incomplete grid",stage)
    registered={"E16":((16,16),(16,64),(64,64),(256,64)),"E18":((64,64),(256,64)),
                "E17":((1024,128),(4096,128)),"E19":((16,64),(16,128),(64,128))}
    policies={"E16":("none","global","flat8","flat32g","flat32o","flatSg","flatSo","compact","compactNT"),
              "E18":("global","flatSo","compact","compactNT"),
              "E17":("none","global","flat32o","flatSo","compact","compactNT"),
              "E19":("none","global","flat8","flat32o","flatSo","compact","compactNT")}
    expected=set()
    for u,b in registered[stage]:
        strategy=policies[stage]+(("beam",) if stage=="E16" and (u,b)==(16,16) else ())
        for p in strategy:
            if p in {"beam","compact","compactNT"}: caps=("default","sized") if stage in ("E16","E18") else ("sized",)
            else:caps=("sized",) if p in {"flatSg","flatSo"} else ("na",)
            expected.update((10_000_000 if stage=="E19" else 1_000_000,u,b,p,c) for c in caps)
    check(set(groups)==expected,"Missing or extraneous preregistered cells",stage,sorted(set(groups)^expected))
    provenance=json.loads(text(z,stem+"provenance.json"))
    for n,h in provenance["result_csv_sha256"].items():
        check(hashlib.sha256(z.read(stem+n)).hexdigest()==h,"Published table hash differs",stage,n)
    bypolicy=defaultdict(list)
    for r in finals:bypolicy[cell(r)[:4]].append(r)
    ratios_checked=measured_requests=unavailable=0
    for r in finals:
        key=cell(r);group=groups[key];seeds=sorted(group)
        check(seeds==list(range(20261031,20261031+len(seeds))),"Invalid schedule order",key)
        if stage=="E19":check(5<=len(seeds)<=20,"10M schedule count",seeds)
        else:check(len(seeds)==20,"WSL schedule count",stage,seeds)
        if r["status"]=="N/A":
            check(r.get("reason") and all(s["status"]=="N/A" for s in group.values()),"Unexplained N/A",stage,key)
            unavailable+=1
            continue
        check(r["status"]=="verified" and all(v["status"]=="verified" for v in group.values()),"Unverified group",stage,key)
        for s in group.values():
            check(int(s["requests"])==4096 and all(float(s[k])==0 for k in
                ("id_drift_pct","distance_drift_pct","join_err_pct","set_drift_pct","joined_row_err_pct","own_id_join_err_pct")),
                "Per-request count or exactness",stage,key,s["seed"])
            measured_requests+=int(s["requests"])
        for baseline,columns in [("global",("speedup_vs_full","ci_full_lo","ci_full_hi")),
                ("none",("speedup_vs_none","ci_lo","ci_hi")),("flat8",("speedup_vs_flat8","ci_flat8_lo","ci_flat8_hi")),
                ("flatSo",("speedup_vs_flatSo","ci_flatSo_lo","ci_flatSo_hi")),
                ("flat32g",("speedup_vs_flat32g","ci_flat32g_lo","ci_flat32g_hi"))]:
            candidates=bypolicy[(*key[:3],baseline)]
            if not candidates or candidates[0]["status"]=="N/A":
                check(all(r.get(k,"") in ("","N/A") for k in columns),"Comparison with unavailable baseline",stage,key,baseline)
                continue
            check(len(candidates)==1,"Ambiguous baseline",stage,key)
            refs=groups[cell(candidates[0])]
            check(sorted(refs)==seeds,"Unpaired seeds",stage,key,baseline)
            values=np.asarray([float(refs[s]["wall_seconds"])/float(group[s]["wall_seconds"]) for s in seeds])
            b=np.random.default_rng(20261030).integers(0,len(seeds),(2000,len(seeds)))
            lo,hi=np.quantile(np.median(values[b],axis=1),[.025,.975])
            for k,want in zip(columns,(np.median(values),lo,hi)):
                check(math.isclose(float(r[k]),want,rel_tol=1e-12,abs_tol=1e-12),"Paired CI discrepancy",stage,key,k)
            ratios_checked+=1
    return dict(cells=len(finals),unavailable=unavailable,requests=measured_requests,paired_ratios=ratios_checked)


def sealed_raw(full,fhash):
    runs=docs=executed=na=0
    oracles={h for n,h in fhash.items() if "/oracles/" in n and n.endswith(".npz")}
    for member in fhash:
        if not member.startswith("results/") or not member.endswith("/completed.json"):continue
        meta=json.loads(text(full,member))
        if "receipts" not in meta:continue
        runs+=1
        base=member.rsplit("/",1)[0]+"/raw/"
        for n,h in meta["receipts"].items():
            check(fhash.get(base+n)==h,"Unsealed service record",base,n)
            row=json.loads(text(full,base+n))
            check(row["oracle_sha256"] in oracles,"Missing fresh service oracle",base,n)
            docs+=1
            if row["status"]=="N/A":
                check(row["reason"],"No unavailability reason",base,n)
                na+=1
            else:
                check(row["status"]=="verified" and fhash.get(base+row["label"]+".npz")==row["npz_sha256"],
                      "Unsealed per-request data",base,n)
                executed+=1
    return dict(suites=runs,receipts=docs,measured=executed,unavailable=na)


def hitmask_parity(full,z):
    observed=rows(z,"results/E16/h8.csv")
    schedules=rows(z,"results/E16/schedules.csv")
    flat={"flat8","flat32g","flatSg"}
    by={(s["append_per_txn"],s["budget_mib"],s["seed"],s["policy"]):s for s in schedules if s["policy"] in flat}
    combos={(s["append_per_txn"],s["budget_mib"]) for s in observed}
    allowed={cell:all(v["status"]=="verified" and float(v["evictions"])==0 for k,v in by.items() if k[:2]==cell) for cell in combos}
    check(len(observed)==len({(r["append_per_txn"],r["budget_mib"],r["seed"]) for r in observed})==80,"H8 pairing population")
    eligible=mask_count=0
    for e in observed:
        cell=e["append_per_txn"],e["budget_mib"]
        ok=allowed[cell]
        check(e["eligible"]==str(ok),"H8 evictions exclusion",cell)
        if not ok:continue
        records=[by[(*cell,e["seed"],name)] for name in sorted(flat)]
        masks=[];traces=[]
        for r in records:
            path=f"results/E16/runs/{r['scale']}/raw/{r['label']}.npz"
            with np.load(io.BytesIO(full.read(path)),allow_pickle=False) as raw:
                mask=raw["cache_hit"];tr=raw["trace"]
                check(mask.shape==tr.shape==(4096,) and mask.dtype==bool,"H8 trace shape",path)
                check(int(mask.sum())==int(float(r["hits"])) and hashlib.sha256(mask.tobytes()).hexdigest()==e[r["policy"]+"_mask_sha256"],
                      "H8 mask content",path)
                masks.append(mask);traces.append(tr)
        same=all(np.array_equal(m,masks[0]) for m in masks)
        same_count=len({r["admitted_after_update"] for r in records})==1
        check(all(np.array_equal(t,traces[0]) for t in traces) and e["mask_equal"]==str(same) and e["admissions_equal"]==str(same_count),
              "H8 schedule comparison",cell,e["seed"])
        check(same and same_count,"Blocking H8 mismatch",cell,e["seed"])
        eligible+=1;mask_count+=len(masks)
    return dict(eligible_paired_schedules=eligible,mask_arrays_read=mask_count)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("full",type=Path)
    p.add_argument("compact",type=Path)
    p.add_argument("--partial",action="store_true",help="Verify an explicitly labelled partial delivery.")
    a=p.parse_args()
    check(a.compact.stat().st_size<=60_000_000,"Compact ZIP above 60 MB")
    result={}
    with zipfile.ZipFile(a.full) as full, zipfile.ZipFile(a.compact) as compact:
        fhash,chash=inventory(full),inventory(compact)
        result["omissions_documented"]=documented_omissions(full,compact,fhash,chash)
        result["cross_references"]=cross_references(compact,a.partial)
        required={"REPORT.md","results/PREREGISTRATION.md","results/provenance_r4.txt","paper_fill/text_snippets.md","results/hypotheses.csv"}
        stages=["E16","E18","E17","E19"]
        if not a.partial:
            required.update({"figures/fig_flat_variants.pdf","figures/fig_heavy_update.pdf","results/G0/parity/verified.json",
                "results/G0/header_audit/header_sha256.csv","results/G0/anchor/anchor_comparison.csv",replay_receipt(compact)})
            required.update(f"results/{e}/{name}" for e in stages for name in
                       ("paired.csv","schedules.csv","distributions.csv","state_breakdown.csv","cmd.txt","provenance.json"))
            check(any(n.startswith("paper_fill/") and n.endswith(".tex") for n in chash),"Missing LaTeX snippet")
        check(required<=set(chash),"Required member missing",sorted(required-set(chash)))
        if a.partial:check("停止原因" in text(compact,"README_阅读说明.txt"),"Undocumented partial release")
        for name in required:
            if name.endswith(".pdf"):
                check(compact.read(name).startswith(b"%PDF-"),"Invalid PDF",name)
        hypotheses=rows(compact,"results/hypotheses.csv")
        check(len(hypotheses)==8 and {r["hypothesis"] for r in hypotheses}=={f"H{i}" for i in range(7,15)}
              and all(r["verdict"] in {"成立","不成立","无法判定"} for r in hypotheses),"Missing hypothesis or unsupported verdict")
        if replay_receipt(compact) in chash:
            result["E20"]=e20(compact)
            for c in result["E20"]:
                receipt=json.loads(text(compact,f"results/E20/{c}_trace.json"))
                for n,h in receipt["files"].items():
                    check(fhash.get("results/E20/raw/"+n)==h,"Trace or native oracle missing from full ZIP",n)
        if "results/G0/parity/verified.json" in chash:
            parity=json.loads(text(full,"results/G0/parity/verified.json"))
            check(parity["mode"]=="confirmation" and parity["scale"]==1000000 and parity["queries"]==2048,
                  "Incorrect G0.3 partition")
            for n,h in parity["hashes"].items():check(fhash.get("results/G0/parity/"+n)==h,"Changed G0.3 evidence",n)
        if "results/G0/header_audit/checker_runs.json" in chash:
            audited=json.loads(text(full,"results/G0/header_audit/checker_runs.json"))
            check(all(q["exit"]==0 and "unmoved_removed=0" in q["stdout"].split() for q in audited),
                  "Unmatched deletion in G0.2")
        result["raw"]=sealed_raw(full,fhash)
        result["service"]={e:paired(compact,e) for e in stages if f"results/{e}/paired.csv" in chash}
        if "results/E16/h8.csv" in chash:
            result["H8"]=hitmask_parity(full,compact)
        if {"E16","E17"}<=result["service"].keys():
            comparable=[r for e in ("E16","E17") for r in rows(compact,f"results/{e}/paired.csv")
               if r["policy"]=="compactNT" and r["guard_capacity"]=="sized" and r.get("ci_flatSo_lo")]
            winning=[r for r in comparable if float(r["ci_flatSo_lo"])>1]
            h11,=[h for h in hypotheses if h["hypothesis"]=="H11"]
            check(h11["verdict"]==("成立" if winning else "不成立" if len(comparable)==6 else "无法判定"),"H11 endpoint")
            result["H11"]=dict(comparable=len(comparable),winning=len(winning))
        result["full_members"],result["compact_members"]=len(fhash)+1,len(chash)+1
    for label,path in (("full",a.full),("compact",a.compact)):
        with path.open("rb") as f:bits=sha(f)
        result[label]=dict(name=path.name,bytes=path.stat().st_size,sha256=bits)
    print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__=="__main__":main()
