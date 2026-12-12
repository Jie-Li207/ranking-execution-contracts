"""Assemble E13’s measured headline results, provenance and recursively verified manifest."""
import csv
import hashlib
import json
import shlex
import sys
from pathlib import Path
from coverage import HERE,ROOT,digest,dump

def rows(p):
    with p.open() as f: return list(csv.DictReader(f))
def main():
    out=ROOT/"E13"
    cov=rows(out/"coverage.csv"); paired=rows(out/"paired.csv")
    recall,=rows(out/"recall.csv")
    scope=rows(out/"contract_scope.csv")
    sel=json.loads((out/"coverage_provenance.json").read_text())["selected_variant"]
    schedule=json.loads((out/"service_schedules.json").read_text())
    cells={r["variant"]:(i,r) for i,r in enumerate(cov,start=2) if r["mutation"]=="append" and r["amount"]=="1024"}
    b_row,b=cells["B0"]; f_row,f=cells["Flat"]
    b_pct=float(b["coverage_pct"]); f_pct=float(f["coverage_pct"])
    hypothesis="支持 H5" if b_pct>=80 and f_pct>=50 else "未达到 H5 的两项联合门槛"
    lines=["# E13 10M T2I","",f"构建种子 20261030。未更新索引的原生 Recall@10 为 {100*float(recall['recall_at_10']):.2f}%"
           f"（{recall['total_overlap']}/{recall['total_labels']}，2,048 个确认查询）。每次更新后保留的答案均由未修改 hnswlib 0.8.0 检查有序 ID 和 float32 距离位。",
           "",f"{hypothesis}。追加 1,024 个向量后，完整 Beam（B0）准入 {b['admitted']}/2,048（{b_pct:.2f}%），"
           f"Flat 准入 {f['admitted']}/2,048（{f_pct:.2f}%）。预注册门槛分别为 80% 和 50%。"
           f"见 coverage.csv 第 {b_row}、{f_row} 行。",
           "","| 更新 | 数量 | Flat | Tiered | B0 | "+sel+" |","|---|---:|---:|---:|---:|---:|"]
    for code,amount in dict.fromkeys((r["mutation"],r["amount"]) for r in cov):
        cell={r["variant"]:r for r in cov if r["mutation"]==code and r["amount"]==amount}
        v=[cell[name]["coverage_pct"] for name in ["Flat","Tiered","B0",sel]]
        lines.append("| "+" | ".join([code,amount]+[f"{float(x):.1f}%" if x!="N/A" else x for x in v])+" |")
    lines+=["",f"Flat 和 Tiered 在 {len(scope)} 个软删除或过滤条件下标为 N/A，原合约仅适用于未过滤的纯追加路径。",
            "",f"WSL2 服务每格预定 {schedule['schedules']} 个配对调度。每个有效试验有 4,096 个请求。"
            "N/A 格子的资源原因见 paired.csv。",
            f"SQLite 试验工作目录为 `{schedule['sqlite_scratch']}`，Linux 报告文件系统类型为 {schedule['sqlite_filesystem']}。"
            +(" SQLite 暂存目录位于不同的文件系统。与先前 ext4 的墙钟时间比较包含文件系统差异。"
              if schedule['sqlite_filesystem'] != 'ext4' else ""),
            "","| u | MiB | 策略 | 相对 global 的中位加速比 [95% CI] | p95 ms |","|---:|---:|---|---|---:|"]
    for r in paired:
        if r["status"]=="N/A": speed="N/A"; latency="N/A"
        else:
            speed=f"{float(r['speedup_vs_full']):.3f} [{float(r['ci_full_lo']):.3f}, {float(r['ci_full_hi']):.3f}]"
            latency=f"{float(r['p95_ms']):.3f}"
        lines.append("| "+" | ".join([r["append_per_txn"],r["budget_mib"],r["policy"],speed,latency])+" |")
    (out/"REPORT_E13.md").write_text("\n".join(lines)+"\n")
    covmeta=json.loads((out/"coverage_provenance.json").read_text())
    servicemeta=json.loads((out/"service_summary/provenance.json").read_text())
    assert len(servicemeta["run_plans"])==1
    native_inputs=covmeta["inputs_and_binaries"]
    for asset,sha in servicemeta["run_plans"][0]["inputs"].items():
        if asset in native_inputs: assert native_inputs[asset]==sha
    dump(out/"provenance.json",dict(coverage=covmeta,service=servicemeta,schedule_selection=schedule,
                                   native_recall_per_query_sha256=digest(out/"recall_per_query.csv"),
                                   report_source_sha256=digest(HERE/"report.py")))
    cmd=(out/"coverage_cmd.txt").read_text()+(out/"service_summary/cmd.txt").read_text()
    (out/"cmd.txt").write_text(cmd+shlex.join([sys.executable,str(HERE/"report.py")])+"\n")
    manifest=out/"SHA256SUMS.txt"
    with manifest.open("w") as f:
        for p in sorted(out.rglob("*")):
            if p.is_file() and p!=manifest: f.write(digest(p)+"  "+p.relative_to(out).as_posix()+"\n")

if __name__=="__main__": main()
