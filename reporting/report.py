"""Compose the Chinese R4 report and manuscript snippets from released evidence."""
import argparse
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path
from aggregate import REPO,csvrows,read_json,write_csv,digest
from hypotheses import evaluate,load,find,metric
from round_comparison import compare,compare_memory,paragraph as render_round_comparison

EXPS=("E16","E18","E17","E19")

def speed(r,ref="global"):
    cols={"global":("speedup_vs_full","ci_full_lo","ci_full_hi"),"flatSo":("speedup_vs_flatSo","ci_flatSo_lo","ci_flatSo_hi")}[ref]
    if r["status"]!="verified" or not r.get(cols[0]):return "N/A"
    return f"{float(r[cols[0]]):.3f} [{float(r[cols[1]]):.3f}, {float(r[cols[2]]):.3f}]"

def refs(rs):return ", ".join(r["_ref"] for r in rs)

def entry(rows,u,b,p,cap=None):
    return next((r for r in rows if (int(r["append_per_txn"]),int(r["budget_mib"]),r["policy"])==(u,b,p) and (not cap or r["guard_capacity"]==cap)),None)

def partial_progress(results):
    """Describe unsealed stages without treating their trials as a complete comparison."""
    records=[]
    for stage in EXPS:
        if (results/stage/"paired.csv").is_file():continue
        run=results/stage/("runs/10000000" if stage=="E19" else "runs/1000000")
        if not (run/"provenance.json").is_file():continue
        plan=read_json(run/"provenance.json");grouped={}
        witness=run/"raw/verification_failed.json"
        for block,options in plan["policy_order"].items():
            cell,seed=block.rsplit("_",1)
            for policy,cap in options:
                key=cell,policy,cap
                stat=grouped.setdefault(key,dict(stage=stage,cell=cell,policy=policy,guard_capacity=cap,planned_schedules=0,
                      raw_verified=0,recorded_na=0,verified_requests=0,seed_first=None,seed_last=None,witness_path=""))
                stat["planned_schedules"]+=1
                rpath=run/"raw"/(block+"_"+policy+"_"+cap+".verified.json")
                if not rpath.is_file():continue
                r=read_json(rpath)
                if r["status"]=="N/A":stat["recorded_na"]+=1
                elif r["status"]=="verified":
                    npz=run/"raw"/(r["label"]+".npz")
                    if digest(npz)!=r["npz_sha256"]:raise ValueError("Partial request hash failure "+str(npz))
                    stat["raw_verified"]+=1;stat["verified_requests"]+=r["requests"]
                else:raise ValueError("Unexpected partial status "+str(rpath))
                s=int(seed);stat["seed_first"]=min(s,stat["seed_first"] or s);stat["seed_last"]=max(s,stat["seed_last"] or s)
        for stat in grouped.values():
            if witness.is_file():stat["witness_path"]=witness.relative_to(REPO).as_posix()
        records+=list(grouped.values())
    if records:write_csv(results/"partial_progress.csv",records)
    return records

def table(rows):
    out=["| 更新量 | 预算 MiB | 策略 | 容量 | 相对 global [95% CI] | 命中 % | 相对 flatSo [95% CI] | 数据行 |",
         "|---:|---:|---|---|---|---:|---|---|"]
    for r in rows:
        hit="N/A" if r["status"]!="verified" else f"{float(r['hit_pct']):.2f}"
        out.append(f"| {r['append_per_txn']} | {r['budget_mib']} | {r['policy']} | {r['guard_capacity']} | {speed(r)} | {hit} | {speed(r,'flatSo')} | {r['_ref']} |")
    return out

def tex_files(fill,allrows):
    fill.mkdir(exist_ok=True,parents=True)
    raw=[(e,r) for e in EXPS for r in allrows[e] if r["policy"] in ("flatSo","compactNT") and r["guard_capacity"]=="sized"]
    def tex(rows,file,spec,caption,header):
        text=["% Source row references precede each data row.","\\begin{table*}[t]","\\centering","\\caption{"+caption+"}",
              "\\footnotesize","\\begin{tabular}{"+spec+"}","\\toprule",header+r" \\",r"\midrule"]
        for source,line in rows: text.extend(["% "+source,line+r" \\"])
        text+=["\\bottomrule","\\end{tabular}","\\end{table*}"]
        (fill/file).write_text("\n".join(text)+"\n",encoding="utf8")
    if raw:
        data=[]
        for exp,r in raw:
            if r["status"]=="verified":
                vals=[speed(r),f"{metric(r,'hit_pct'):.2f}",f"{metric(r,'p95_ms'):.3f}",f"{metric(r,'writer_wall_pct'):.1f}"]
            else:vals=["N/A"]*4
            data.append((r["_ref"]," & ".join([exp,r["append_per_txn"],r["budget_mib"],r["policy"],*vals])))
        tex(data,"tab_r4_service.tex","@{}lrrlrrrr@{}",r"Transparent service policies. Speedup is the paired median against global invalidation with its 95\% schedule-bootstrap interval.",
            r"Grid & Appends & MiB & Policy & Speedup & Hit (\%) & Reader p95 (ms) & Writer (\%)")
    states=[]
    for e in ("E16","E19"):
        for r in load(REPO/"results",e,"state_breakdown.csv"):
            cell=(int(r["append_per_txn"]),int(r["budget_mib"]))
            if cell!=((256,64) if e=="E16" else (16,128)):continue
            if r["policy"] not in ("flat8","flat32o","flatSo","compact","compactNT") or r["guard_capacity"]=="default":continue
            vals=[f"{float(r[k])/2**20:.3f}" if r.get(k) else "--" for k in ("state_total_bytes","payload_peak_bytes")]
            record=f"{float(r['entry_bytes_median']):.0f}" if r.get("entry_bytes_median") else "--"
            states.append((r["_ref"]," & ".join([r["scale"],r["policy"],*vals,record])))
    if states:
        tex(states,"tab_r4_state.tex","@{}rlrrr@{}","Shared allocated state and peak retained payload at 256 appends per transaction with 64 MiB on the 1M index and at 16 appends with 128 MiB on the 10M index. Guards use formula-sized capacities. Entry bytes include keys, IDs and distances.",
            r"Scale & Policy & State (MiB) & Payload (MiB) & Entry (B)")
    costs=[]
    for e,u,b in (("E16",256,64),("E19",16,128)):
        for r in allrows[e]:
            if (int(r["append_per_txn"]),int(r["budget_mib"]))!=(u,b) or r["status"]!="verified":continue
            if r["policy"] not in ("flat8","flat32o","flatSo","compact","compactNT") or r["guard_capacity"]=="default":continue
            costs.append((r["_ref"]," & ".join([r["scale"],r["policy"],f"{metric(r,'entry_bytes_median'):.0f}",f"{metric(r,'validation_seconds'):.3f}",
                f"{metric(r,'recording_seconds'):.3f}",f"{metric(r,'hit_pct'):.2f}",f"{metric(r,'guard_resets'):g}"])))
    if costs:
        tex(costs,"tab_r4_record_cost.tex","@{}rlrrrrr@{}","Service record costs at 256 appends per transaction with 64 MiB on the 1M index and at 16 appends with 128 MiB on the 10M index. Guards use formula-sized capacities. Entry is the full retained record in bytes. Validation and recording are total seconds per schedule.",
            r"Scale & Policy & Entry (B) & Validate (s) & Record (s) & Hit (\%) & Resets")

def make(partial_reason):
    results=REPO/"results"
    phases={e:load(results,e,"paired.csv") for e in EXPS}
    replay=load(results,"E20","replay.csv")
    anchor=load(results,"G0/anchor","anchor_comparison.csv")
    parity=load(results,"G0/parity","parity.csv")
    missing=[e for e in EXPS if not phases[e]]
    if len(anchor)!=3:missing.insert(0,"G0.1")
    if not parity:missing.insert(0,"G0.3")
    if len(replay)!=3:missing.insert(0,"E20")
    if not partial_reason and missing:raise ValueError("Missing registered stages: "+", ".join(missing))
    if not partial_reason:
        for e,rows in phases.items():
            p=read_json(results/e/"provenance.json")
            if not p.get("hash_verified_receipts") or not rows:raise ValueError("Missing receipt verification: "+e)
    H=evaluate(results);write_csv(results/"hypotheses.csv",H); byid={h["hypothesis"]:h for h in H}
    comparisons,reference_hashes=compare(results,phases)
    memory=compare_memory(results,phases)
    notes=["# R4 实验报告",""]
    if partial_reason:
        notes+=["**部分交付。** "+partial_reason,"","尚待交付的阶段为 "+("、".join(missing) or "无")+"。",""]
        progress=partial_progress(results)
        if progress:
            notes+=["已有原始凭证的未封存阶段列在 results/partial_progress.csv。已核对现有逐请求文件的哈希。正式配对推断仅使用完整实验。",""]
    notes+=["## R3 锚点与实验口径",""]
    if anchor:
        notes+=["同一 1M 索引、每事务追加 16 个向量、16 MiB 缓存预算。原生搜索、乐观 guard 和读写锁 Flat 均沿用原模块。下表给出 20 个配对调度相对全局失效的中位加速。","",
                "| 策略 | R3 中位数 [95% CI] | R4 中位数 [95% CI] | 命中 %，R3 / R4 | 新点位于原区间 | 数据行 |","|---|---|---|---|---|---|"]
        for r in anchor:
            notes.append(f"| {r['policy']} | {float(r['r3_speedup']):.3f} [{float(r['r3_lo']):.3f}, {float(r['r3_hi']):.3f}] | {float(r['r4_speedup']):.3f} [{float(r['r4_lo']):.3f}, {float(r['r4_hi']):.3f}] | {float(r['r3_hit_pct']):.2f} / {float(r['r4_hit_pct']):.2f} | "+("是" if r["r4_point_inside_r3_interval"]=="True" else "否")+f" | {r['_ref']} |")
        outside=[r["policy"] for r in anchor if r["r4_point_inside_r3_interval"]!="True"]
        if outside: notes+=["","、".join(outside)+" 的点估计落在 R3 区间外。R4 的假设判定和策略排序使用本轮内部配对，以控制机器负载变化。"]
        notes+=["","首次锚点启动在记录来源、提交请求之前遇到 WSL Git 工作树路径错误。修复为 Windows/Linux 可共用的相对指针，两个 Git 客户端验证同一提交后重新启动。上表来自后续完整运行。启动日志保存在 G0/anchor/run/stdout.log。"]
    anchor_meta=results/"G0/anchor/provenance.json"
    anchor_runtime=read_json(anchor_meta) if anchor_meta.is_file() else {}
    toolchain=("正式运行与配对统计沿用 R3 的 Python 3.10、NumPy 1.26.4。" if anchor_runtime.get("aggregation_numpy")=="1.26.4" else
               "正式服务运行在原 Python 3.10、NumPy 1.26.4。当前 G0 配对汇总在 Windows 读取同一批 WSL 凭证。")
    notes+=["","原环境为 WSL2 Ubuntu 22.04。本轮没有独占物理 Linux 服务器复测。每个调度 4,096 个请求。约束、配对种子和原生参考均见各实验 provenance.json。"+toolchain+"图形排版和发布在 Windows 主机完成。速度区间以调度为单位，对每格实际完成的配对比值做 2,000 次 bootstrap，种子 20261030。H11 是唯一预注册的胜负主终点。其他格子作描述性比较，未做多重比较校正。","",
        "表中的命中率是各调度命中比例的中位数。读者 p95 先在每个调度的请求内计算，再跨调度取中位数。写者占比先在每个调度内以事务时间总和除以墙钟时间，再取中位数。","",
        "sized 表示按预注册公式分配容量。u=16 与 u=64 两格的公式容量均小于 R3 默认值，u=256 格才比默认容量大。后文分别报告两种实际配置。","",
        "R3 的 flat8 服务保留 64 位版本和原写法的 16 B 元数据头。四个新 Flat 变体使用 8 B 头，每个被读顶点计 4 B ID 和 4 B 版本。guard 槽内的 4 B 资格原子字段记入 eligibility。B2R 的固定资格历史和计数也记入该项。外层序列锁时钟加计 8 B，其他控制字段计入 control。共享状态与峰值载荷分别列账。每次缓存写入或替换时按完整 entry 采样，含缓存键、ID 和距离。none 不产生 entry。","",
        "## 工程门禁",""]
    if parity:
        notes+=["在同一 1M 原始索引上比对 2,048 个 confirmation 查询，之后追加 16 个向量。完整更新前后搜索和每次被准入的缓存答案均对照未改动 hnswlib 的有序 ID 与距离位。","",
                "| 策略 | 容量 | 更新前 | 追加后准入 | 更新后新鲜搜索 | 差异 | 数据行 |","|---|---|---:|---:|---:|---:|---|"]
        notes += [f"| {r['policy']} | {r['guard_capacity']} | {r['before_compared']} | {r['after_admitted']} | {r['fresh_after_compared']} | {r['mismatches']} | {r['_ref']} |" for r in parity]
    hdr=results/"G0/header_audit/checker_runs.json"
    if hdr.exists():
        checks=read_json(hdr)
        extra=results/"G0/header_audit/deployed_guards/checker_runs.json"
        more=read_json(extra) if extra.exists() else []
        removed=[int(re.search(r"\bunmoved_removed=(\d+)",r["stdout"]).group(1)) for r in checks+more]
        if not partial_reason and (any(removed) or any(r["exit"]!=0 for r in checks+more)):raise ValueError("Unresolved G0 header-audit failure")
        notes+=["",f"逐行头文件差异审计覆盖 {len(checks)} 个初始插桩树和 {len(more)} 个部署 guard 树，未在新增侧找到对应行的删除共 {sum(removed)} 行。各钩子的读写对象和上游代码移动见 results/G0/header_audit/。"]
    notes+=["","## H7–H14",""]
    for h in H:
        notes+=[f"**{h['hypothesis']}　{h['verdict']}。** {h['scope']}。{h['evidence']}。",h["csv_rows"],""]
    reset_text=[];reset_english=[]
    if phases["E16"]:
        beam_d=find(phases["E16"],16,16,"beam","default");beam_s=find(phases["E16"],16,16,"beam","sized")
        if beam_d and beam_s:
            e16_seeds=load(results,"E16","schedules.csv")
            small=[r for r in e16_seeds if r["policy"]=="beam" and r["guard_capacity"]=="sized" and
                   (r["append_per_txn"],r["budget_mib"],r["status"])==("16","16","verified")]
            affected=sum(metric(r,"guard_resets")>0 for r in small)
            reset_text.append(f"u=16 锚点的 B0 在 {affected}/{len(small)} 个公式容量调度中发生重置。此处 map 和 log 均实际缩小，该观测检验了“所有 sized 均为零”，对于真正增容应另看 u=256。{refs([beam_d,beam_s,small[0],small[-1]])}")
            reset_english.append(f"At 16 appends, the sizing formula reduced both capacities below their defaults. Full Beam reset in {affected} of {len(small)} formula-sized schedules. {refs([beam_d,beam_s,small[0],small[-1]])}.")
        for policy in ("compact","compactNT"):
            d=find(phases["E16"],256,64,policy,"default");s=find(phases["E16"],256,64,policy,"sized")
            if d and s:
                reset_text.append(f"u=256、64 MiB 的配置实际增大了两项容量。{policy} 的每调度重置中位数由 {metric(d,'guard_resets'):g} 变为 {metric(s,'guard_resets'):g}，命中率由 {metric(d,'hit_pct'):.2f}% 变为 {metric(s,'hit_pct'):.2f}%。{refs([d,s])}")
                reset_english.append(f"At 256 appends, the formula increased both capacities. For {policy}, median resets per schedule changed from {metric(d,'guard_resets'):g} to {metric(s,'guard_resets'):g} and cache hits from {metric(d,'hit_pct'):.2f}% to {metric(s,'hit_pct'):.2f}%. {refs([d,s])}.")
        reset_text.append("u=256 的 B0 未纳入冻结的 E16 策略表，因此该格的 B0 增容效果无法判定。")
        reset_english.append("The registered grid did not measure full Beam at 256 appends.")
        notes+=["### H13 中的实际扩容和缩容","",*reset_text,""]
    if replay:
        notes+=["## E20 规格与原生轨迹","",
                "| 条件 | 查询 | 比较事件 | 字面规格差异 | 并列弹出 | P4 差异 | 操作顺序修正后的差异 | 数据行 |","|---|---:|---:|---:|---:|---:|---:|---|"]
        notes += [f"| {r['condition']} | {r['queries']} | {r['events_compared']} | {r['mismatches']} | {r['tie_events']} | {r['p4_path_mismatches']} | {r.get('operational_mismatches','未提供')} | {r['_ref']} |" for r in replay]
        if all(int(r.get("operational_mismatches",-1))==0 for r in replay) and any(int(r["mismatches"]) for r in replay):
            notes+=["","第 IV-A 节字面表述先弹出候选再检查终止条件。记录的 hnswlib 执行先查看堆顶，若已越过界限就终止。此时没有终止弹出。修正这一句后，操作重放零差异。字面差异计入 H14。E20 只给出此 100k 索引和三种条件的运行时证据。"]
    for e,rows in phases.items():
        if not rows:continue
        prov=read_json(results/e/"provenance.json")
        notes+=["",f"## {e}","",f"核验 {prov['hash_verified_receipts']:,} 份调度凭证，实际执行 {prov['requests']:,} 个请求。各格状态、配对数、分项内存及分布见本实验目录。","",*table(rows)]
        if e=="E18":
            a=load(results,e,"ablation.csv")
            notes+=["","命中变化用同一种子下目标策略减对照策略的百分点差额取中位数。速度比为对照耗时除以目标耗时。","",
                    "| u | 对照 | 配对命中变化 pp | 配对速度比 [95% CI] | 数据行 |","|---:|---|---:|---|---|"]
            for r in a:
                if r["status"]=="verified":
                    notes.append(f"| {r['append_per_txn']} | {r['contrast']} | {metric(r,'hit_delta_pp'):+.2f} | {metric(r,'speedup'):.3f} [{metric(r,'ci_lo'):.3f}, {metric(r,'ci_hi'):.3f}] | {r['_ref']} |")
        if e=="E17":
            for r in rows:
                if r["status"]=="verified" and r["writer_limited"]=="True":
                    notes.append(f"- {r['policy']} 在 u={r['append_per_txn']} 时由写者主导。写事务占 {metric(r,'writer_wall_pct'):.1f}%，命中 {metric(r,'hit_pct'):.2f}%，读者 p95 {metric(r,'p95_ms'):.3f} ms。{r['_ref']}")
    notes+=render_round_comparison(comparisons)
    notes+=["","## 异常、适用范围与论文修改",""]
    notes+=["配对速度列仅使用同格同种子实际运行的基线。E18 没有安排 none、flat8，E17 没有安排 flat8。对应分母在 CSV 中留空。基线超预算时也没有可用分母。none 的 entry 字节留空，对应零缓存记录。",""]
    na=[r for rows in phases.values() for r in rows if r["status"]!="verified"]
    for r in na: notes.append(f"- {r['scale']} 行、u={r['append_per_txn']}、{r['budget_mib']} MiB、{r['policy']} 因 {r.get('reason')} 未运行。所需共享状态 {r.get('required_bytes','未记录')} B。{r['_ref']}")
    claim=[]
    if memory:
        small=sum(float(r["guard_shared_B"])>float(r["flat_shared_B"]) for r in memory)
        entry_small=sum(float(r["guard_entry_B"])>float(r["flat_entry_B"]) for r in memory)
        peak_small=sum(float(r["guard_peak_shared_plus_payload_MiB"])>float(r["flat_peak_shared_plus_payload_MiB"]) for r in memory)
        lo=min(r["shared_ratio"] for r in memory);hi=max(r["shared_ratio"] for r in memory)
        claim.append(f"在同格匹配的 {len(memory)} 个 guard 策略及容量对比中，flatSo 的共享分配更小者有 {small} 个，guard 与 flatSo 的共享状态比值范围为 {lo:.2f}–{hi:.2f}。按完整缓存条目中位字节比较，flatSo 更小者有 {entry_small} 个。计入缓存载荷后，flatSo 的峰值总量更小者有 {peak_small} 个。三项指标的比较对象均可逐行复核。results/memory_comparison.csv L2–{len(memory)+1}。")
    decision=byid["H11"]["verdict"]
    if decision=="成立":
        wins=[r for e in ("E16","E17") for r in phases[e] if r["policy"]=="compactNT" and r["guard_capacity"]=="sized" and (metric(r,"ci_flatSo_lo") or 0)>1]
        claim+=["摘要及正文第 35、39、281、322 行附近对吞吐的概括需要收窄。在无谓词、无删除的 1M 服务中，关闭资格通知并按更新量配置容量后，compactNT 相对 sparse Flat 满足区间下界大于 1 的条件出现在 "+ "、".join(f"u={r['append_per_txn']}，{r['budget_mib']} MiB，{speed(r,'flatSo')}（{r['_ref']}）" for r in wins)+"。包含过滤或删除的服务必须保留资格变更检查。"]
    elif decision=="不成立":
        claim+=["摘要和结论可以保留 R3 的 38 个共测配置这一历史陈述。在 R4 对齐并发协议及容量后的 1M 已测配置中，compactNT 相对 flatSo 的 95% 配对区间下界均未超过 1。结论的适用范围是已测服务。"+byid["H11"]["csv_rows"]]
    else:claim+=["正文第 39、281 和 322 行的吞吐陈述目前只能针对既有 R3 配置。决定更广表述所需的 R4 配对证据尚不完整。"]
    if byid["H7"]["verdict"]!="无法判定":
        e19=[r for r in phases["E19"] if r["policy"] in ("compact","flatSo","flat32o") and r["status"]=="verified"]
        comparisons=[]
        for u,b in ((16,64),(16,128),(64,128)):
            c=find(e19,u,b,"compact");s=find(e19,u,b,"flatSo")
            if c and s: comparisons.append(metric(c,"state_total_bytes")>metric(s,"state_total_bytes"))
        claim+=["第 IV 节的离线覆盖率与服务内存是不同证据。同预算下服务共享状态的方向在所测 10M 格中"+("均为 compact 大于 sparse Flat。" if comparisons and all(comparisons) else "应逐格表述。")+byid["H7"]["evidence"]+"。"+byid["H7"]["csv_rows"],
               "原第 313 行关于稀疏 Flat 未实现的局限可改为本轮部署范围。建议将 flatSo 作为相同序列锁的主基线，同时保留 flat8 连接历史数值。"]
    else:claim+=["10M 内存断言仍需完整 H7 数据。将 flatSo 列作主比较对象可避免证书精度与并发协议混杂。建议保留 flat8 复现结果。"]
    claim+=["论文仍可主张经 P1–P4 限定的透明复用、原生少改动时更高的准入覆盖及其成本。离线准入率不能直接替代服务的命中率或墙钟比较。H8、H9、H10 和 E18 消融分别给出表示等价、并发与资格通知的边界。",
            "第 313 行及补充材料 S5 对日志重置的推断可用已测容量和策略的实际计数替换。E16 的 beam 只在 u=16、16 MiB 锚点运行。其余未列入计划的 beam 重置不由 compact 代推。"]
    if replay:claim+=["首段及源码审查段可加入 P2/P4 在 100k 三种条件下的实测范围，并使用 E20 所示的终止检查顺序。"+byid["H14"]["csv_rows"]]
    notes += ["",*claim]
    (REPO/"REPORT.md").write_text("\n".join(notes)+"\n",encoding="utf8")
    fill=REPO/"paper_fill";fill.mkdir(exist_ok=True)
    english=[]
    if anchor:
        english+=["At the original service anchor, Flat, full Beam and compact Beam reproduced their historical median hit fractions exactly. "
                  +"The new paired speedup point estimate for Flat fell below the historical interval, so we evaluate the following effects within the present run. "
                  +refs(anchor)+"."]
    if replay:
        literal=sum(int(r["mismatches"]) for r in replay);op=sum(int(r.get("operational_mismatches",0)) for r in replay)
        english+=[f"On the 100k snapshot, independent replay over the unfiltered, one-percent deletion and attribute-filter conditions found {literal:,} literal discrepancies in the terminal queue operation. "
                  f"The implementation checks the closest pending distance before removing the candidate. With that ordering, we observed {op:,} operational mismatches and "
                  f"{sum(int(r['p4_path_mismatches']) for r in replay):,} upper-layer path mismatches. {refs(replay)}."]
    english.extend(reset_english)
    for r in load(results,"E18","ablation.csv"):
        if r["status"]!="verified" or r["contrast"]!="both changes":continue
        english.append(f"In the separate two-factor ablation at {r['append_per_txn']} appends, disabling eligibility notifications and applying the registered capacity formula changed the hit rate by "
                       f"{metric(r,'hit_delta_pp'):+.2f} percentage points. The paired speedup over the default-capacity, notification-enabled compact guard was "
                       f"{metric(r,'speedup'):.3f} [{metric(r,'ci_lo'):.3f}, {metric(r,'ci_hi'):.3f}]. {r['_ref']}.")
    if phases["E16"] and phases["E17"]:
        selected=[r for e in ("E16","E17") for r in phases[e] if r["policy"]=="compactNT" and r["guard_capacity"]=="sized" and metric(r,"ci_flatSo_lo") is not None]
        wins=[r for r in selected if metric(r,"ci_flatSo_lo")>1]
        if wins:
            english+=["With no filters or deletions, the size-configured compact guard without eligibility notifications exceeded sparse Flat on our preregistered paired endpoint in "
                      +", ".join(f"the {r['budget_mib']} MiB configuration at {r['append_per_txn']} appends per transaction ({speed(r,'flatSo')})" for r in wins)+". "+refs(wins)+"."]
            for r in wins:
                e="E16" if int(r["append_per_txn"])<=256 else "E17"
                f=find(phases[e],int(r["append_per_txn"]),int(r["budget_mib"]),"flatSo")
                english+=[f"In that {r['append_per_txn']}-append, {r['budget_mib']} MiB configuration, writes accounted for {metric(r,'writer_wall_pct'):.2f}% of wall time for compact and {metric(f,'writer_wall_pct'):.2f}% for sparse Flat. "
                          f"The corresponding reader p95 latencies were {metric(r,'p95_ms'):.3f} and {metric(f,'p95_ms'):.3f} ms. {refs([r,f])}."]
        elif selected:
            english+=["Across the measured 1M cells, no 95% paired interval for the size-configured compact guard without eligibility notifications had a lower bound above unity against optimistic sparse Flat. "
                      "This inference is limited to requests without a predicate or deletion. "+refs(selected)+"."]
    for e,u,b in (("E17",1024,128),("E17",4096,128)):
        a=find(phases[e],u,b,"compactNT","sized");f=find(phases[e],u,b,"flatSo")
        if a and f:english+=[f"At {u:,} appends per transaction, compact and sparse Flat served {metric(a,'hit_pct'):.2f}% and {metric(f,'hit_pct'):.2f}% of requests from cache. "
                f"Their reader p95 latencies were {metric(a,'p95_ms'):.3f} and {metric(f,'p95_ms'):.3f} ms, with writes occupying {metric(a,'writer_wall_pct'):.1f}% and {metric(f,'writer_wall_pct'):.1f}% of wall time. {refs([a,f])}."]
    for u,b in ((16,64),(64,128)):
        s=find(phases["E19"],u,b,"flatSo");d=find(phases["E19"],u,b,"flat32o");c=find(phases["E19"],u,b,"compact","sized")
        if s and d and c:english+=[f"On the 10M index at {u} appends per transaction and a {b} MiB budget, optimistic sparse Flat, optimistic dense Flat, and the compact guard allocated "
            f"{metric(s,'state_total_bytes')/2**20:.3f}, {metric(d,'state_total_bytes')/2**20:.3f}, and {metric(c,'state_total_bytes')/2**20:.3f} MiB of shared state. "
            f"These figures exclude retained per-query payload. {refs([s,d,c])}."]
    snip=["# Manuscript inserts",""]
    for paragraph in english:snip.extend([paragraph,""])
    snip+=["## 对论文表述的建议","",*claim,"","## 可直接核对的数字",""]
    for h in H: snip.extend([f"- {h['hypothesis']}（{h['verdict']}）。{h['evidence']}。{h['csv_rows']}"])
    if anchor: snip+=["","R3 锚点对照见 "+refs(anchor)+"。"]
    (fill/"text_snippets.md").write_text("\n".join(snip)+"\n",encoding="utf8")
    tex_files(fill,phases)
    repo_commit=subprocess.check_output(["git","-C",REPO,"rev-parse","HEAD"],text=True).strip()
    sources=[p for exp in EXPS for p in (results/exp).glob("*.csv")]
    sources += [p for p in [results/"G0/anchor/anchor_comparison.csv",results/"G0/parity/parity.csv",hdr,
               results/"G0/header_audit/deployed_guards/checker_runs.json",results/"E20/replay.csv",results/"partial_progress.csv"] if p.is_file()]
    command=shlex.join([sys.executable,*sys.argv])
    (results/"cmd.txt").write_text(command+"\nGit "+repo_commit+"\n",encoding="utf8")
    (results/"provenance.json").write_text(json.dumps(dict(git_commit=repo_commit,report_command=command,
        inputs={p.relative_to(REPO).as_posix():digest(p) for p in sources},r3_reference_sha256=reference_hashes,
        text_and_tables={p.relative_to(REPO).as_posix():digest(p) for p in [REPO/"REPORT.md",results/"hypotheses.csv",results/"r3_comparison.csv",results/"memory_comparison.csv",*sorted(fill.glob("*"))] if p.is_file()},
        scripts={p.name:digest(p) for p in [Path(__file__),Path(__file__).with_name("hypotheses.py"),Path(__file__).with_name("round_comparison.py")]},
        partial_reason=partial_reason),indent=2)+"\n",encoding="utf8")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--partial-reason")
    make(p.parse_args().partial_reason)
