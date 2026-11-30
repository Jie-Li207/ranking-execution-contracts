"""Descriptive comparisons of independently measured baseline and experiment service cells."""
from pathlib import Path
from aggregate import REPO,csvrows,digest,write_csv

def compare(results,tables):
    sources=REPO/"references/r3_results_ref"
    if not sources.exists():sources=REPO.parent/"work/r4_pack_input/RankingContracts_ExperimentPack_R4/r3_results_ref"
    names={"none":"none","global":"global","flat8":"footprint","beam":"beam_optimistic","compact":"compact_beam_optimistic"}
    originals={}
    hashes={}
    for previous in ("E10","E13"):
        path=sources/previous/"paired.csv"
        hashes[f"references/r3_results_ref/{previous}/paired.csv"]=digest(path)
        for i,r in enumerate(csvrows(path),2):
            originals[previous,r["scale"],r["append_per_txn"],r["budget_mib"],r["policy"]]=r,i
    comparisons=[]
    for experiment in ("E16","E18","E19"):
        previous="E13" if experiment=="E19" else "E10"
        for r in tables[experiment]:
            name=r["policy"]
            if name not in names or name in ("beam","compact") and r["guard_capacity"]!="default":continue
            key=previous,r["scale"],r["append_per_txn"],r["budget_mib"],names[name]
            if key not in originals:continue
            prior,i=originals[key]
            row=dict(experiment=experiment,scale=r["scale"],append_per_txn=r["append_per_txn"],budget_mib=r["budget_mib"],
                policy=name,guard_capacity=r["guard_capacity"],r3_source=f"references/r3_results_ref/{previous}/paired.csv L{i}",
                r4_source=r["_ref"],r3_status=prior["status"],r4_status=r["status"])
            for label,data in [("r3",prior),("r4",r)]:
                for k in ("hit_pct","speedup_vs_full","ci_full_lo","ci_full_hi","wall_seconds"):
                    row[label+"_"+k]=data.get(k,"")
            if r["status"]==prior["status"]=="verified":
                row["hit_delta_pp"]=float(r["hit_pct"])-float(prior["hit_pct"])
                row["r4_speed_point_inside_r3_interval"]=float(prior["ci_full_lo"])<=float(r["speedup_vs_full"])<=float(prior["ci_full_hi"])
            comparisons.append(row)
    if comparisons:write_csv(results/"baseline_comparison.csv",comparisons)
    return comparisons,hashes

def paragraph(comparisons):
    if not comparisons:return []
    lines=["","## 与基线同格结果的描述性对照","",
        "按规模、更新量、预算与策略语义匹配 E10 和 E13 的原表。两组测量分别使用各自的 global 作分母。完整同格行、各组点估计和区间以及两端数据来源见 results/baseline_comparison.csv。default guard 沿用原检查语义，本实验另计重置与状态。","",
        "| 实验 | u / MiB | 策略 | 基线速度 | 实验速度 | 命中变化 pp | 对照行 |","|---|---|---|---:|---:|---:|---|"]
    for i,r in enumerate(comparisons,2):
        if r["policy"] in ("none","global"):continue
        vals=["N/A" if not r.get(k) else f"{float(r[k]):.3f}" for k in ("r3_speedup_vs_full","r4_speedup_vs_full")]
        delta="N/A" if "hit_delta_pp" not in r else f"{r['hit_delta_pp']:+.2f}"
        lines.append(f"| {r['experiment']} | {r['append_per_txn']} / {r['budget_mib']} | {r['policy']} | {vals[0]} | {vals[1]} | {delta} | results/baseline_comparison.csv L{i} |")
    return lines

def compare_memory(results,tables):
    rows=[]
    for exp,policies in tables.items():
        flat={(r["append_per_txn"],r["budget_mib"]):r for r in policies if r["policy"]=="flatSo" and r["status"]=="verified"}
        for guard in policies:
            key=guard["append_per_txn"],guard["budget_mib"]
            if guard["policy"] not in ("compact","compactNT") or guard["status"]!="verified" or key not in flat:continue
            f=flat[key]
            row=dict(experiment=exp,scale=guard["scale"],append_per_txn=key[0],budget_mib=key[1],
                     guard=guard["policy"],guard_capacity=guard["guard_capacity"],guard_evidence=guard["_ref"],flat_evidence=f["_ref"])
            row.update(guard_shared_B=guard["state_total_bytes"],flat_shared_B=f["state_total_bytes"],
                       shared_ratio=float(guard["state_total_bytes"])/float(f["state_total_bytes"]),
                       guard_entry_B=guard["entry_bytes_median"],flat_entry_B=f["entry_bytes_median"],
                       guard_peak_shared_plus_payload_MiB=guard["peak_aux_mib"],flat_peak_shared_plus_payload_MiB=f["peak_aux_mib"])
            rows.append(row)
    if rows:write_csv(results/"memory_comparison.csv",rows)
    return rows
