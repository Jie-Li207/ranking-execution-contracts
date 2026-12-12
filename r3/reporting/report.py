"""Build R3 report and manuscript snippets from numbered lines of verified CSVs."""
import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from evidence import ci,fixed,one,refs,rows,select,table,tex_table,write_csv
from service_report import service_sections

BASE=Path(__file__).resolve().parents[2]


def previous(root,previous_path):
    out=root/"paper_fill/historical_anchor.csv"
    if not previous_path.is_dir():
        if not out.exists(): raise FileNotFoundError("R2 source CSVs or archived historical_anchor.csv")
        return rows(root,"paper_fill/historical_anchor.csv")
    historical=[]
    for n,u,regime,p in (("wsl20_e2_1000000",16,"anchor_r1","footprint"),
                         ("wsl20_e2_1000000",16,"anchor_r1","beam_optimistic"),
                         ("wsl20_e4_1000000",64,"high_update","footprint")):
        path=n+"/paired.csv"; record=one(rows(previous_path,path),regime=regime,policy=p)
        historical.append(dict(scale=record["scale"],append_per_txn=u,budget_mib=16,policy=p,
              schedules=record["schedules"],median_vs_none=record["paired_vs_none"],lo=record["ci95_lo_none"],
              hi=record["ci95_hi_none"],source="prev_code/service/"+path,source_line=record.line,
              sha256=hashlib.sha256((previous_path/path).read_bytes()).hexdigest()))
    write_csv(out,historical);return rows(root,"paper_fill/historical_anchor.csv")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--bundle",type=Path,default=BASE/"outputs/RankingContracts_R3")
    cli.add_argument("--previous",type=Path,default=BASE/"outputs/service")
    args=cli.parse_args()
    root=args.bundle.resolve();fill=root/"paper_fill";fill.mkdir(parents=True,exist_ok=True)
    hist=previous(root,args.previous)
    cov=rows(root,"results/E11/coverage.csv");head=rows(root,"results/E11/headline.csv")
    gate=rows(root,"results/E15/conformance.csv")
    if not cov or not head or not gate:raise ValueError("Final E11/E15 evidence is required for this R3 report")
    if any(int(r["false_adm"]) for r in cov) or any(int(r["violations"]) for r in gate):
        raise ValueError("Exactness failure in published E11/E15 rows")
    hypotheses={};sections={};snips={};tables={};recommend=[]
    full=one(head,variant="B0",mutation="append");repaired=one(head,variant="B2R",mutation="append")
    h3rows=select(head,mutation="soft_delete_permille")
    narrow01=one(h3rows,variant="B1",amount=1);narrow1=one(h3rows,variant="B1",amount=10)
    original01=one(h3rows,variant="B0",amount=1);original1=one(h3rows,variant="B0",amount=10)
    key=one(rows(root,"results/E11/development/native_witness.csv"))
    ind=one(rows(root,"results/E11/development/reference_witness.csv"))
    fuzz=rows(root,"results/E11/fuzz/summary.csv")
    refmod=rows(root,"results/E11/fuzz/reference_summary.csv")
    audit=rows(root,"results/E11/r2_oracle_comparison.csv")
    siftloss=one(rows(root,"results/E11/sift_quantization.csv"),seed=20261030,amount=1024)
    sift=select(cov,engine="hnswlib-SIFT",seed=20261030,mutation="append",amount=1024)
    sf0=one(sift,variant="B1");sfr=one(sift,variant="B2R")
    retained=100*float(repaired["fraction_of_B0_coverage"]); b=fixed(repaired["cert_bytes_median"],1)
    hypotheses["H2"]=("成立" if float(repaired["cert_bytes_median"])<=3000 and retained>=90 else "不成立",
          f"经确认前登记修正的 B2R 中位 {b} B，保留 B0 覆盖率的 {retained:.2f}%。原版 B2 在开发阶段误准入，停止确认测量。",
          refs(full,repaired,key))
    hypotheses["H3"]=("成立" if int(narrow1["admitted"])>0 and float(narrow01["difference_vs_B0_pp"])>=10 else "不成立",
          f"1% 删除时 B1 覆盖率 {fixed(narrow1['coverage_pct'])}%；0.1% 时相对 B0 增加 {fixed(narrow01['difference_vs_B0_pp'])} 个百分点。",refs(h3rows))
    size=rows(root,"results/E11/size_breakdown.csv")
    size_anchor=one(size,scale=1000000,variant="B2R",mutation="append",amount=1024)
    header=" ".join([f"{zh} {fixed(size_anchor[k],1)} B" for zh,k in [("头部","header_bytes_median"),("读取表与版本","r0_bytes_median"),("阈值","tau_bytes_median"),("候选集","eligibility_bytes_median")]])
    fcounts=", ".join(f"{r['policy']} {int(r['admissions']):,}" for r in fuzz)
    decision_rows=rows(root,"results/E11/decisions_consistency.csv")
    if any(int(r["violations"]) for r in decision_rows):raise ValueError("E11 implication counterexample")
    e11metrics=table(["条件","策略","准入 / 查询","覆盖率","中位字节","校验中位数 μs","CSV 来源"],
        [[("+1,024" if r["mutation"]=="append" else "删除 "+("0.1%" if r["amount"]=="1" else "1%")),
          r["variant"],f"{r['admitted']} / {r['total']}",fixed(r["coverage_pct"])+"%",fixed(r["cert_bytes_median"],1),
          fixed(r["val_us_median"]),refs(r)] for r in head])
    sections["E11"]=[
       "B0 对所有已评估顶点检查资格。B1 将检查限于入口和进入候选队列的顶点。B2R 再将有序顶点增量编码为 varint，将阈值向下存为 FP16，在校验时使用量化区间上端点。对发生边增长的行，未满束的无穷阈值仍然触发拒绝。修正单独登记于 \u0060results/B2_AMENDMENT.md\u0060。",
       f"原版 B2 直接拿下取整阈值比较。开发反例中，读取顶点 {key['source']} 的原阈值为 {key['tau']}，存储值 {key['floor']}，追加距离 {key['append_distance']}。只在尾部追加一个邻居就让原生首位 ID 从 {key['cached_top1']} 变为 {key['fresh_top1']}。原版 B2 准入，B0、B1、B2R 都拒绝。独立模型也重现误准入。{refs(key,ind)}",
       e11metrics,
       f"在追加条件下，各组件的中位编码长度分别为 {header}。组件分布分别取中位数。1M 锚点中位总长未触发 B3 的 Bloom 替换。{refs(size_anchor,rows(root,'results/E11/variant_status.csv'))}",
       f"{len(audit)} 个 T2I/SIFT 条件共核对 {sum(int(r['query_pairs']) for r in audit):,} 组原生更新前后查询对；原版 B0 决策逐位复现。已发表的 B0、B1、B2R 数表中，误准入和两项蕴含关系的反例均为零。{refs(audit,decision_rows,cov)}",
       f"混合变更 fuzz 每个策略接受 {int(fuzz[0]['query_predicate_checks']):,} 次检查，实际准入为 {fcounts}，均为零误准入。独立参考模型每方法检查 {int(refmod[0]['checks']):,} 次，所有准入均与独立新鲜搜索一致。{refs(fuzz,refmod)}",
       f"SIFT 100k、构建种子 {sf0['seed']}、+{sf0['amount']} 时，B1 与 B2R 分别准入 {sf0['admitted']} 和 {sfr['admitted']} 次。额外拒绝的 {siftloss['b1_only_admissions']} 次中，{siftloss['proved_overflow_by_native_10th_distance']} 次可由原生第十名距离证明达到 FP16 有限值上界，其余 {siftloss['other_unclassified']} 次原因未单独识别。{refs(sf0,sfr,siftloss)}"]
    gate_table=[];g_tex=[]
    for scale in (100000,1000000):
        g=select(gate,scale=scale)
        a=one(g,check="P3_a_prefix");z=one(g,check="P3_b_prune_rewrite");d=one(g,check="P3_delete_all_lists")
        pairs=select(g,check="P1_trace_pairs");orc=select(g,check="P1_native_oracle")
        seen=[a,z,d,*pairs,*orc]
        cells=[f"{scale//1000}k" if scale<1000000 else "1M",a["events"],z["events"],d["events"],
               sum(int(r["events"]) for r in pairs),sum(int(r["events"]) for r in orc),sum(int(r["violations"]) for r in g)]
        gate_table.append(cells+[refs(g)])
        g_tex.append(([cells[i] for i in [0,1,2,3,4,6]],g))
    sections["E15"]=["同一快照在无过滤 / 删除、1% 软删除、属性过滤三种状态下重复执行确认查询。P1 对照入口、读取顺序、距离位、堆操作及最终有序结果，另与未修改原生程序逐位核验。P3 逐次检查旧顶点各层有序邻接表的前缀追加与整表重写。",
        table(["规模","尾部追加","整表重写","删除核验列表","完整轨迹对","原生核验","违规","CSV 来源"],gate_table),
        "软删除会翻转 hnswlib 底层表头的删除标志位；邻居数据、计数及其余表头位保持相同。直接将整个物理记录描述为“每个字节不变”会漏掉这个标志位。相应检查分别记录。"+refs(select(gate,check="P3_delete_header_flag_only"),select(gate,check="P3_delete_neighbor_bytes"))]
    tables["e15_conformance"]=tex_table("conformance","Runtime checks on hnswlib. A and B count changed old lists classified as suffix appends and versioned rewrites. Trace pairs cover three query conditions.",
        ["Scale","A","B","Lists (delete)","Trace pairs","Viol."],g_tex)
    header_tex=["Guard","Entry (B)",r"Valid. ($\mu$s)",r"Append (\%)",r"Del.\ 0.1/1\%"]
    cost_tex=[]
    for variant in ["B0","B1","B2R"]:
        app=one(head,mutation="append",variant=variant);dele=one(h3rows,amount=1,variant=variant);dele1=one(h3rows,amount=10,variant=variant)
        cost_tex.append(([variant,fixed(app["cert_bytes_median"],1),fixed(app["val_us_median"]),fixed(app["coverage_pct"]),fixed(dele["coverage_pct"])+"/"+fixed(dele1["coverage_pct"])],[app,dele,dele1]))
    tables["e11_certificates"]=tex_table("certificates","Guard cost and coverage on the 1M text-to-image snapshot. Append coverage and validation use 1,024 appends. Entry size is the median packed certificate payload.",
        header_tex,cost_tex)
    detail=[]
    mutations=[("append",n) for n in (16,256,1024,4096)]+[("soft_delete_permille",1),("soft_delete_permille",10),
                                                           ("filter_append1024_pct",50),("filter_append1024_pct",20)]
    for engine,scale,alias in (("hnswlib",100000,"T2I 100k"),("hnswlib",1000000,"T2I 1M"),("hnswlib-SIFT",100000,"SIFT 100k")):
        for variant in ("B0","B1","B2R"):
            source=[];values=[alias,variant]
            for mutation,amount in mutations:
                rr=select(cov,engine=engine,scale=scale,variant=variant,mutation=mutation,amount=amount)
                assert len(rr)==(1 if scale==1000000 else 3)
                p=[float(r["coverage_pct"]) for r in rr]
                lo,hi=f"{min(p):.1f}",f"{max(p):.1f}"
                values.append(lo if lo==hi else lo+"--"+hi);source.extend(rr)
            detail.append((values,source))
    tables["e11_full_coverage"]=tex_table("fullcov","Certificate coverage (\\%) on confirmation queries. At 100k, ranges span the three original builds. Filter columns follow 1,024 appends. All B2R entries use the upper quantization endpoint.",
         ["Dataset","Guard","+16","+256","+1024","+4096","Del. 0.1\\%","Del. 1\\%","Filter 50\\%","Filter 20\\%"],detail,double=True)
    snips["E11"]=[("III-C, after Theorem 3; RQ4, Table certcost; Discussion, external validity",
        f"Narrowing eligibility checks to the entry and candidate-queue admissions raised coverage after 0.1% soft deletion from {fixed(original01['coverage_pct'])}% to {fixed(narrow01['coverage_pct'])}%. After 1% deletion it retained {narrow1['admitted']} of {narrow1['total']} answers, versus {original1['admitted']} under full eligibility checks.",refs(h3rows)),
        ("RQ4, Table certcost and supplementary Table fullcov",
         f"The repaired compact guard retained {repaired['admitted']} of {repaired['total']} answers after 1,024 appends on 1M vectors, compared with {full['admitted']} for the full guard. Median payload was {b} bytes. On the SIFT build with seed {sf0['seed']}, the compact policy retained {sfr['admitted']} answers versus {sf0['admitted']} at the same append count.",refs(full,repaired,sf0,sfr)),
        ("Implementation caveat after Theorem 3",f"Validating directly against a downward-rounded threshold yielded a false admission. In a native regression fixture, the first result changed from ID {key['cached_top1']} to {key['fresh_top1']}. The repaired implementation validates against the upper endpoint of the stored quantization bin.",refs(key))]
    gp=select(gate,check="P1_trace_pairs");gn=select(gate,check="P1_native_oracle")
    snips["E15"]=[("III-C, after P1–P4; Supplement, Certificate Measurements",
                   f"Across the two measured scales and three query conditions, {sum(int(r['events']) for r in gp):,} repeated search pairs matched in their full native traces, and all ordered results matched a separately compiled upstream oracle.",refs(gp,gn))]
    service_sections(root,hist,hypotheses,sections,snips,tables,recommend)
    methods="表中 CSV 路径从归档根目录起算，表头占第一行。证书验证时间包括早期拒绝，单位为微秒。在绑核的共享 WSL2 宿主上采样，早期验证与另一逻辑核上的开发 fuzz 同期。服务的配对墙钟加速以对照耗时除以策略耗时，区间由调度重采样得到。完整记录、运行命令和校验哈希见各实验目录。"
    pending=[e for e,path in [("E10","E10/paired.csv"),("E12","E12/tradeoff.csv"),("E13a","E13/coverage.csv"),("E13b","E13/paired.csv"),("E14","E14/paired.csv")] if not (root/"results"/path).is_file()]
    complete=[e for e in ("E10","E11","E12","E13a","E13b","E14","E15") if e not in pending]
    maintext=["# Ranking and Execution Contracts 第三轮补充实验",("本版已核验 "+"、".join(complete)+"。" + ("尚缺最终数据表的项目为 "+ "、".join(pending)+"。" if pending else "各实验最终结果表均已到位。")),
              "## 总体结论",recommend[0], "## 预注册 H1–H6",
              table(["假设","结论","观测或缺失原因","CSV 来源"],[[h,*hypotheses[h]] for h in sorted(hypotheses)]),
              "## 方法与数据",methods,
              "预期原文在 \u0060results/PREREGISTRATION.md\u0060。B2 的开发反例和确认前修订登记在 \u0060results/B2_AMENDMENT.md\u0060。策略名称 B2R 在全部报告中单列；原 B2 的停止状态见 \u0060results/E11/literal_blocked.csv\u0060。"]
    outage = root / "results/runtime_recovery/20261129_original_volume.json"
    restored = root / "results/runtime_recovery/original_volume_restored.json"
    if outage.is_file():
        maintext.append("原 Ubuntu 所在的 D 盘空间接近耗尽，Linux 文件系统进入只读应急状态。开发预检加载 Python mmap 扩展时发生 I/O 错误，查询执行前退出。"
                        "故障记录见 `results/E12/development_preflight/log.txt` 与 `results/runtime_recovery/20261129_original_volume.json`。")
    if restored.is_file():
        state=json.loads(restored.read_text(encoding="utf-8-sig"))
        if (state["distro"]!="Ubuntu-22.04" or not re.search(r"\brw\b",state["root"])
                or state["mmap_import_and_temp_fsync_readback"]!="passed"
                or not re.fullmatch(r"[0-9a-f]{64}",state["oracle_sha256"])):
            raise ValueError("Incomplete original-volume restoration receipt")
        maintext.append("原 Ubuntu 实例已恢复读写。mmap 导入、临时文件 fsync 后读回和原生 oracle 模块 SHA-256 核验均已通过。"
                        "服务性能与漂移的结果仍须分别通过正式调度核验。恢复凭据见 \u0060results/runtime_recovery/original_volume_restored.json\u0060。")
    refs_csv = root / "results/E12/exhaustive_reference/references.csv"
    if refs_csv.is_file():
        truth = rows(root, "results/E12/exhaustive_reference/references.csv")
        assert len(truth) == 6 and all(int(r["epochs"]) == 16 and int(r["service_queries"]) == 4096 for r in truth)
        sections["E12"].append("离线穷举已覆盖两个规模、三种追加强度，每种组合包含全部 16 个状态和 4,096 个服务查询的 top-10。"
                               "这些文件用于核验各策略返回的 Recall@10。"+refs(truth))
    prefix_csv = root / "results/E13/source_prefix/prefix.csv"
    if prefix_csv.is_file():
        prefix = rows(root, "results/E13/source_prefix/prefix.csv")
        sections["E13"].append("已取得源文件前 "+format(int(prefix[0]["rows"]),",")+" 行，原始字节范围及完整 SHA-256 已校验。"+refs(prefix))
    recovery_file=root/"results/E13/build/recovery.json"
    if recovery_file.is_file():
        recovery=json.loads(recovery_file.read_text(encoding="utf-8-sig"))
        truth=json.loads((recovery_file.parent/"ground_truth.json").read_text(encoding="utf-8-sig"))
        if ((recovery["snapshot_sha256"],recovery["exact_sha256"],recovery["queries"],recovery["k"]) !=
                (truth["snapshot_sha256"],truth["npz_sha256"],truth["query_count"],truth["k"])):
            raise ValueError("10M exhaustive-reference recovery receipt mismatch")
        sections["E13"].append("穷举参照首次启动时子进程无法导入 torch。改用 E12 的 CUDA 环境后完成计算，"
            "写收据时又因重复传入 k 中止。修复后，按冻结的查询数、k、索引及参照哈希复核了原结果。"
            "记录见 `results/E13/build/recovery.json` 和 `results/E13/build/ground_truth.json`。")
    staging_file=root/"results/E13/service_input_staging.json"
    if staging_file.is_file():
        stage=json.loads(staging_file.read_text(encoding="utf-8-sig"))
        snapshot=json.loads((root/"results/E13/build/snapshot.json").read_text(encoding="utf-8-sig"))
        anchor=json.loads((root/"results/E10/runs/1000000/provenance.json").read_text(encoding="utf-8-sig"))
        if (stage["filesystem"]!="ext4" or stage["staging_in_timed_region"] or len(stage["files"])!=2 or
                {s["sha256"] for s in stage["files"]}!={snapshot["fbin_sha256"],snapshot["snapshot_sha256"]} or
                any(s["source"]==s["staged"] or s["bytes"]<=0 for s in stage["files"]) or
                stage["queries"]["sha256"]!=anchor["inputs"][stage["queries"]["path"]]):
            raise ValueError("10M service staging or query provenance mismatch")
        sections["E13"].append("10M 覆盖率在原封存路径测量。服务测量开始前，索引与向量输入已复制到原 Ubuntu 的 ext4，"
            "并核对字节数与 SHA-256。各策略共用同一副本。复制耗时位于服务计时区间之外。见 `results/E13/service_input_staging.json`。")
    for e,title in [("E15","原生一致性"),("E11","紧凑证书与删除"),("E10","服务预算及更新强度"),("E12","非透明基线"),("E14","Zipf 请求"),("E13","千万级索引")]:
        maintext+=["## "+e+" · "+title]+sections[e]
    maintext+=["## 对论文的建议",*recommend[1:]]
    (root/"REPORT.md").write_text("\n\n".join(maintext)+"\n",encoding="utf-8")
    bullet=["# 论文替换片段","以下文字供作者写入指定位置。每段后的 CSV 路径从交付根目录起算，表头为第一行。"]
    for e in ("E15","E11","E10","E12","E14","E13"):
        for where,item,citation in snips[e]:bullet+=["## "+e+" · "+where,item,citation]
    bullet+=["## LaTeX 表",*["- \u0060paper_fill/"+name+".tex\u0060" for name in tables]]
    figures=[]
    for name,stage,csv_path,caption in (
        ("fig_budget_sweep","E10","results/E10/paired.csv","Paired wall-clock speedup over full-version invalidation at 1M vectors. Panels vary the number of appends per transaction. Bands are 95\\% schedule-bootstrap intervals against the common baseline. Direct comparisons with Flat use within-schedule wall-time ratios."),
        ("fig_tradeoff","E12","results/E12/tradeoff.csv","Median ordered-ID drift from fresh native search versus paired speedup over full-version invalidation. Each marker represents a budget and update configuration. The symmetric-log horizontal axis retains zero. Some markers coincide, including approximate policies with zero median drift.")):
        pdf=root/"figures"/(name+".pdf"); provenance_file=root/"figures"/(stage+"_provenance.json")
        if not pdf.exists():continue
        receipt=json.loads(provenance_file.read_text(encoding="utf-8-sig"))
        if (hashlib.sha256(pdf.read_bytes()).hexdigest()!=receipt["figure_sha256"] or
                hashlib.sha256((root/csv_path).read_bytes()).hexdigest()!=receipt["source_sha256"]):
            raise ValueError(stage+" figure or numerical source hash mismatch")
        source=refs([r for r in rows(root,csv_path) if r["status"]=="verified"])
        figures.append("% "+source.replace("\u0060","").replace("–","-")+"\n"+r"\begin{figure}[t]"+"\n"+r"\centering\includegraphics[width=\columnwidth]{figures/"+name+".pdf}\n"+
                       r"\caption{"+caption+"}\n"+r"\label{fig:r3"+stage.lower()+"}\n"+r"\end{figure}")
        bullet+=["## "+stage+" · 建议图注",caption.replace(r"\%","%"),source]
    if figures:
        (fill/"service_figures.tex").write_text("\n\n".join(figures)+"\n",encoding="utf-8")
        bullet.append("图环境在 \u0060paper_fill/service_figures.tex\u0060，采用归档中已核验的正式 PDF。")
    (fill/"text_snippets.md").write_text("\n\n".join(bullet)+"\n",encoding="utf-8")
    for filename,body in tables.items():(fill/(filename+".tex")).write_text(body,encoding="utf-8")
    write_csv(fill/"hypotheses.csv",[dict(hypothesis=h,decision=txt[0],finding=txt[1],evidence=txt[2]) for h,txt in sorted(hypotheses.items())])
    paths=set(re.findall(r"\u0060((?:results|paper_fill)/[\w./-]+\.csv)\u0060 L","\n".join(maintext+bullet)))
    paths.update(str(p.relative_to(root)).replace("\\","/") for p in (outage,restored,recovery_file,recovery_file.parent/"ground_truth.json",staging_file) if p.is_file())
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    scripts=Path(__file__).resolve().parent
    subprocess_git=subprocess.run(["git","-C",str(scripts),"rev-parse","HEAD"],text=True,capture_output=True)
    commit=subprocess_git.stdout.strip() if subprocess_git.returncode==0 else "standalone bundle"
    (fill/"cmd.txt").write_text("Commit "+commit+"\npython -B r3/reporting/report.py --bundle PATH_TO_R3_BUNDLE\n"
                    "python -B r3/reporting/audit.py PATH_TO_R3_BUNDLE --tex-scratch PRIVATE_BUILD_DIRECTORY\n",
                    encoding="utf-8")
    (fill/"provenance.json").write_text(json.dumps(dict(commit=commit,
                source_sha256={str(p):sha(root/p) for p in sorted(paths)},
                script_sha256={p.name:sha(p) for p in sorted(scripts.glob("*.py"))},
                phases_with_summary=[e for e in ("E10","E11","E12","E13a","E13b","E14","E15") if e not in pending]),
                indent=2,ensure_ascii=False)+"\n",encoding="utf-8")


if __name__=="__main__":main()
