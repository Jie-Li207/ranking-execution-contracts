from evidence import ci,fixed,one,refs,rows,select,table,tex_table
from scale_report import combined_comparisons,coverage_10m,service_10m
from collections import defaultdict
from itertools import product


def scored(row):
    return row.get("status","verified")=="verified" and int(row.get("schedules",0))>0


def good(row,key):
    try:return float(row[key])>1
    except (KeyError,TypeError,ValueError):return False


def ntext(row,key,n=2):
    return fixed(row[key],n) if row.get(key,"") not in {"","N/A"} else "N/A"

def verify_grid(root, exp, final):
    if not final:return
    exact={"none","global","footprint","beam_optimistic","compact_beam_optimistic"}
    policies=exact if exp!="E12" else exact|{"geometric","semantic95","semantic98","delta_merge"}
    if exp=="E10": cells=product([1000000],[16,64,256],[16,32,64,128],[None],policies)
    if exp=="E12": cells=[(n,u,b,None,p) for n in (100000,1000000) for u in (16,64,256)
                         for b in ((4,16) if n==100000 else (16,64)) for p in policies]
    if exp=="E14": cells=product([1000000],[16,64],[16,64],[.8,1.,1.2],policies)
    if exp=="E13": cells=product([10000000],[16,64],[64,128],[None],policies)
    def key(r):return (int(r["scale"]),int(r["append_per_txn"]),int(r["budget_mib"]),float(r["alpha"]) if r.get("alpha") else None,r["policy"])
    expected=set(cells)
    if len(final)!=len(expected) or {key(r) for r in final}!=expected:
        raise ValueError(exp+" incomplete grid; reporting output not released")
    schedules=rows(root,f"results/{exp}/schedules.csv")
    by=defaultdict(list)
    for s in schedules:by[key(s)].append(s)
    if set(by)!=expected:raise ValueError((exp,"unexpected or missing schedule groups"))
    counts={int(r["schedules"]) for r in final if scored(r)}
    if len(counts)!=1:raise ValueError((exp,"missing or inconsistent paired schedule counts"))
    planned=counts.pop()
    if planned!=20 and not(exp=="E13" and 5<=planned<=20):raise ValueError((exp,"schedule count outside protocol",planned))
    seeds=set(range(20261031,20261031+planned))
    for r in final:
        group=by[key(r)]
        if len(group)!=planned or {int(x["seed"]) for x in group}!=seeds:raise ValueError((exp,"planned schedule seeds",r))
        if r.get("status")=="N/A":
            if (int(r["schedules"])!=0 or not r.get("reason") or
                    any(x["status"]!="N/A" or x["reason"]!=r["reason"] for x in group)):
                raise ValueError((exp,"bad N/A",r))
            continue
        if not scored(r) or int(r["schedules"])!=planned:raise ValueError((exp,"unsigned schedules",r))
        if any(x["status"]!="verified" for x in group):raise ValueError((exp,"unverified schedule"))
        if r["policy"] in exact and any(float(x[k])!=0 for x in group for k in ("id_drift_pct","distance_drift_pct","join_err_pct")):
            raise ValueError((exp,"blocking exact drift",r))

def service_sections(root,hist,h,sec,snip,tex,rec):
    e10=rows(root,"results/E10/paired.csv")
    e12=rows(root,"results/E12/tradeoff.csv")
    e14=rows(root,"results/E14/paired.csv")
    coverage=rows(root,"results/E13/coverage.csv");service=rows(root,"results/E13/paired.csv")
    for experiment,group in [("E10",e10),("E12",e12),("E14",e14),("E13",service)]:
        verify_grid(root,experiment,group)
    bnames=("beam_optimistic","compact_beam_optimistic")
    labels={"beam_optimistic":"B0","compact_beam_optimistic":"B2R","footprint":"Flat","global":"全局版本","none":"无缓存"}
    for exp in ("E10","E12","E13","E14"):
        sec[exp]=[];snip[exp]=[]
    for key,message in [("H1","E10 尚缺目标格的配对墙钟区间。"),("H4","E12 尚缺完整非透明基线漂移核验。"),
                        ("H5","E13a 尚缺 10M 同一快照上的 Flat 与 B0 覆盖率。"),("H6","E14 尚缺指定 Zipf 配置的配对墙钟结果。")]:
        h[key]=("无法判定",message,"—")
    hist_rows=[[r["append_per_txn"],labels.get(r["policy"],r["policy"]),f"{fixed(r['median_vs_none'])} [{fixed(r['lo'])}, {fixed(r['hi'])}]",refs(r)] for r in hist]
    sec["E10"]+=["上一轮的 1M、16 MiB 服务对照如下。原始 CSV 文件名、行号与哈希保存在同一份随附索引中。",
                table(["每事务追加","策略","上一轮相对无缓存的加速 [95% 区间]","来源"],hist_rows)]
    if e10:
        beam=[r for r in e10 if r["policy"] in bnames]
        schedule=rows(root,"results/E10/schedules.csv"); measured=[r for r in schedule if scored_schedule(r)]
        count=sum(int(r["requests"]) for r in measured)
        groups={(r["scale"],r["append_per_txn"],r["budget_mib"],r["seed"]) for r in measured}
        sec["E10"].append(f"共有 {len(groups):,} 组同配置配对调度，完成 {len(measured):,} 次单策略运行和 {count:,} 次请求。"
            "所有已计时策略的经核验调度记录均为零有序 ID 漂移、零距离位漂移、零 join 错误。"+refs(measured))
        target=[r for r in beam if int(r["append_per_txn"])==64 and int(r["budget_mib"])==64]
        checks=[r for r in target if scored(r)]
        winning=[r for r in checks if good(r,"ci_fp_lo")]
        if winning or len(checks)==2:
            h["H1"]=("成立" if winning else "不成立","；".join(labels[r["policy"]]+" 对 Flat "+ci(r,"flat") for r in checks),refs(checks))
        elif target: h["H1"]=("无法判定","目标配置存在 N/A；已核验策略未建立显著优势。",refs(target))
        md=[];paper=[]
        for r in sorted(beam,key=lambda x:(int(x["append_per_txn"]),int(x["budget_mib"]),x["policy"])):
            if not scored(r):
                md.append([r["append_per_txn"],r["budget_mib"],labels[r["policy"]],"N/A","N/A","N/A",r.get("reason",""),refs(r)]);continue
            md.append([r["append_per_txn"],r["budget_mib"],labels[r["policy"]],ci(r,"flat"),ci(r,"global"),ntext(r,"hit_pct"),r["schedules"],refs(r)])
            if r in target:paper.append(([labels[r["policy"]],ci(r,"none"),ci(r,"global"),ci(r,"flat")],[r]))
        sec["E10"].append(table(["追加","MiB","策略","相对 Flat [95%]","相对全局 [95%]","命中率 %","调度数 / 原因","来源"],md))
        jointly=[r for r in beam if scored(r) and good(r,"ci_fp_lo") and good(r,"ci_full_lo")]
        point=[r for r in beam if scored(r) and good(r,"speedup_vs_footprint") and good(r,"speedup_vs_full")]
        unresolved=[r for r in beam if not scored(r)]
        sec["E10"].append(f"从配对中位数看，{len(point)} 个 Beam 策略配置同时快于 Flat 和全局失效；相对两者的区间下限都大于 1 的有 {len(jointly)} 个。各区间按单个配置计算。"+refs(beam))
        if jointly:
            best=max(jointly,key=lambda r:float(r["speedup_vs_footprint"]))
            summary=(f"预算扫描中有 {len(jointly)} 个策略与配置组合，其相对 Flat 和全局失效的两个配对区间下限都大于 1。"
                     f"其中相对 Flat 点估计最高的是 {labels[best['policy']]}，每事务追加 {best['append_per_txn']}、{best['budget_mib']} MiB；"
                     f"相对 Flat 为 {ci(best,'flat')} 倍，相对全局为 {ci(best,'global')} 倍。此项为全网格描述，预注册主检验单列于 H1。{refs(beam)}")
        else:
            summary=(f"在已核验的 {sum(scored(r) for r in beam)} 个 Beam 策略与配置组合中，未观察到相对 Flat 与全局版本均满足区间下限大于 1 的组合。"
                     +("另有预算不可行格。" if unresolved else "")+refs(beam))
        heavy=sorted((r for r in beam if r["policy"]=="compact_beam_optimistic" and int(r["append_per_txn"])==256 and scored(r)),key=lambda r:int(r["budget_mib"]))
        if heavy and all(good(r,"speedup_vs_footprint") and float(r["ci_fp_lo"])<=1<=float(r["ci_fp_hi"]) for r in heavy):
            v=[float(r["speedup_vs_footprint"]) for r in heavy]
            summary+=(f" 每事务追加 256 时，B2R 在 {len(heavy)} 个预算上的配对中位数均略快于 Flat（{min(v):.3f}–{max(v):.3f} 倍），"
                      "各区间均跨 1。"+refs(heavy))
        rec.append(summary)
        decomp=rows(root,"results/E10/beam_decomposition.csv")
        if decomp:
            body=[]
            anchor_diff=one(decomp,scale=1000000,append_per_txn=64,budget_mib=64)
            high_diff=one(decomp,scale=1000000,append_per_txn=256,budget_mib=64)
            if anchor_diff.get("B2R_status")=="verified" and high_diff.get("B2R_status")=="verified":
                def delta(r,field,precision):return f"{float(r['B2R_'+field+'_paired_minus_footprint']):+.{precision}f}"
                sec["E10"].append(f"在 H1 的 64 MiB、每事务追加 64 个向量条件下，相对 Flat，B2R 的配对中位命中差为 {delta(anchor_diff,'hits',0)} 次，"
                    f"总校验时间差 {delta(anchor_diff,'validation_seconds',3)} 秒，记录时间差 {delta(anchor_diff,'recording_seconds',3)} 秒，驱逐差 {delta(anchor_diff,'evictions',0)} 次。"
                    f"同预算追加量提高到 256 后，命中差变为 {delta(high_diff,'hits',0)} 次，记录时间差为 {delta(high_diff,'recording_seconds',3)} 秒，校验时间差仍为 {delta(high_diff,'validation_seconds',3)} 秒。"
                    "该服务还会更新 SQL 属性，乐观 Beam 路径保守地通知资格变更。纯追加查询覆盖率不能直接换算成服务命中率。"+refs(anchor_diff,high_diff))
            for d in decomp:
                for tag in ("B0","B2R"):
                    if d.get(tag+"_status")!="verified":continue
                    body.append([d["append_per_txn"],d["budget_mib"],tag,ntext(d,tag+"_hits_paired_minus_footprint",1),
                                 ntext(d,tag+"_validation_seconds_paired_minus_footprint",4),
                                 ntext(d,tag+"_recording_seconds_paired_minus_footprint",4),
                                 ntext(d,tag+"_evictions_paired_minus_footprint",1),refs(d)])
            sec["E10"]+=["每项分解使用同调度 Beam 减 Flat 后的中位差值。命中或驱逐按请求 / 条目计数，校验和记录按总秒数计。各时间项覆盖的操作不同，不能直接加总为请求墙钟差。",table(["追加","MiB","策略","Δ 命中","Δ 校验 s","Δ 记录 s","Δ 驱逐","来源"],body)]
        anchor=rows(root,"results/E10/anchor_comparison.csv")
        if anchor:
            sec["E10"].append(table(["追加","策略","R2 倍数","R3 倍数 [95%]","点估计落在旧区间","两区间交叠","来源"],
                        [[r["append_per_txn"],labels.get(r["policy"],r["policy"]),fixed(r["old_speedup"]),
                        f"{fixed(r['new_speedup'])} [{fixed(r['new_ci_lo'])}, {fixed(r['new_ci_hi'])}]",
                        r["new_median_in_old_interval"],r["intervals_overlap"],refs(r)] for r in anchor]))
            outside=[r for r in anchor if r["new_median_in_old_interval"].lower()!="true"]
            if outside:sec["E10"].append("出现超出旧区间的锚点，表中同时列出两区间是否重叠。墙钟值依赖每次实验的宿主调度与执行环境；目前的对照不能独立分离这些因素。"+refs(outside))
        if paper:tex["e10_budget"]=tex_table("budget","Paired median speedups at 1M, 64 appends per transaction and 64 MiB. Brackets give the schedule-bootstrap 95\\% interval.",
                                              ["Guard","vs. none","vs. global","vs. Flat"],paper)
        if checks:
            snip["E10"].append(("RQ5, discussion below Table servicephase; place fig_budget_sweep alongside",
                            "At the preregistered 1M, 64-append, 64-MiB configuration, paired speedups over the footprint policy were "+
                            " and ".join(f"{ci(r,'flat')} for {labels[r['policy']]}" for r in checks)+".",refs(checks)))
    else:
        rec.append("当前可确认收窄资格检查提高了软删除覆盖率，修正后的紧凑编码在 1M text-to-image 追加条件下保留了完整 Beam 的绝大部分准入。服务预算扫描尚未给出配对墙钟表，Beam 能否同时快于 Flat 和全局版本仍待测。"+refs(rows(root,"results/E11/headline.csv")))
        sec["E10"].append("R3 的 \u0060results/E10/paired.csv\u0060 尚未生成。H1、跨预算收益和命中 / 记录 / 驱逐分解均待配对调度核验。")
        snip["E10"].append(("RQ5，Table servicephase 之后","等待配对结果后替换有关大预算收益的段落。保留现有 R2 数字的实验批次。",""))
    if e12:
        s12=rows(root,"results/E12/schedules.csv")
        summaries=[r for r in e12 if scored(r) and r["policy"] in {"geometric","delta_merge","semantic95","semantic98"}]
        controls=[r for r in summaries if int(r["append_per_txn"])==256]
        def candidates(r):
            return select(s12,scale=r["scale"],append_per_txn=r["append_per_txn"],budget_mib=r["budget_mib"],policy=r["policy"],status="verified")
        defs=[]
        for r in summaries:
            ss=candidates(r)
            if not ss:continue
            pos=[s for s in ss if float(s["id_drift_pct"])>0]
            defs.append((r,ss,pos))
        semantic=[d for d in defs if d[0]["policy"].startswith("semantic")]
        exotic=[d for d in defs if d[0]["policy"] in {"geometric","delta_merge"} and int(d[0]["append_per_txn"])==256]
        semantics_ok=len(semantic)==24 and all(p for _,_,p in semantic)
        novel_ok=all(any(r["policy"]==name and p for r,ss,p in exotic) for name in ("geometric","delta_merge"))
        definitive_failure=any(not p for _,_,p in semantic) or (len(exotic)==8 and not novel_ok)
        if semantics_ok and novel_ok or definitive_failure:
            ev=[s for _,ss,pos in semantic+exotic for s in (pos[:1] or ss)]
            h["H4"]=("成立" if semantics_ok and novel_ok else "不成立",
                f"至少一个已核验调度有 ID 漂移的语义缓存策略格为 {sum(bool(p) for _,_,p in semantic)}/{len(semantic)}；"
                +"在每事务追加 256 时，观察到漂移的对照为 "+("、".join(sorted({r['policy'] for r,ss,p in exotic if p})) or "无")+"。",refs(ev))
        if s12:
            completed=[r for r in s12 if scored_schedule(r)]
            sec["E12"].append(f"正式核验覆盖 {len(completed):,} 次策略运行，包括 {sum(int(r['requests']) for r in completed):,} 个请求。"+refs(completed))
        def drift_count(r):
            estimate=float(r["id_drift_pct"])*int(r["requests"])/100
            count=round(estimate)
            if abs(estimate-count)>1e-7:raise ValueError("Observed drift count is not integral")
            return count
        semantic_zero=[(r,ss,pos) for r,ss,pos in semantic if float(r["id_drift_pct"])==0 and pos]
        if semantic_zero:
            sec["E12"].append("下列配置的调度中位 ID 漂移为零，但各自仍有请求返回不同的有序 ID。总漂移请求由逐调度漂移率与请求数还原。相同种子下不同预算共享请求序列，不能当作独立样本叠加。")
            sec["E12"].append(table(["规模","追加","MiB","策略","出现漂移的调度","漂移请求 / 总请求","来源"],
                [[r["scale"],r["append_per_txn"],r["budget_mib"],r["policy"],f"{len(pos)}/{len(ss)}",
                  f"{sum(drift_count(s) for s in ss):,}/{sum(int(s['requests']) for s in ss):,}",refs(r,ss)] for r,ss,pos in semantic_zero]))
        body=[[r["scale"],r["budget_mib"],r["policy"],ci(r,"global"),ntext(r,"id_drift_pct",3),ntext(r,"set_drift_pct",3),ntext(r,"join_err_pct",3),ntext(r,"recall10_exact",4),ntext(r,"p95_ms",3),refs(r)] for r in controls]
        sec["E12"].append("下表展示更新最强条件。ID 漂移对比当前索引的有序原生返回，集合漂移忽略次序，Recall@10 单独以当前快照穷举结果为参照。表内比例是调度中位数，H4 的“出现”逐调度核验。")
        sec["E12"].append(table(["规模","MiB","策略，u=256","对全局 [95%]","ID 漂移 %","集合 %","Join %","精确 Recall@10","p95 ms","来源"],body))
        exact=[r for r in e12 if scored(r) and r["policy"] not in {"geometric","delta_merge","semantic95","semantic98"}]
        exact_raw=[r for r in s12 if scored_schedule(r) and r["policy"] not in {"geometric","delta_merge","semantic95","semantic98"}]
        if exact_raw:
            if any(float(r.get(k,0))!=0 for r in exact_raw for k in ("id_drift_pct","distance_drift_pct","join_err_pct")):raise ValueError("E12 exact drift")
            sec["E12"].append(f"透明策略的逐调度核验均无 ID、距离位或 join 漂移。中位数、峰值辅助内存和延迟分布与全部预算见正式结果表。{refs(exact)}")
        scale_refs=select(e12,scale=1000000,append_per_txn=256,budget_mib=64)
        if scale_refs:
            tex_labels={"beam_optimistic":"Beam B0","compact_beam_optimistic":"Compact B2R","delta_merge":"Delta merge",
                        "footprint":"Footprint","global":"Global","none":"No cache","geometric":"Geometric","semantic95":"Semantic95","semantic98":"Semantic98"}
            tex["e12_tradeoff"]=tex_table("tradeoff","Transparent policies and nontransparent controls at 1M vectors, 64 MiB and 256 appends per transaction. Intervals use paired schedules. Drift and recall compare with fresh native and exact exhaustive results, respectively.",
                ["Policy","vs. global","ID drift (\\%)","Set drift (\\%)","Join err. (\\%)","Recall@10","p95 (ms)","Aux. (MiB)"],
                [([tex_labels[r["policy"]],ci(r,"global"),ntext(r,"id_drift_pct",3),ntext(r,"set_drift_pct",3),ntext(r,"join_err_pct",3),
                   ntext(r,"recall10_exact",5),ntext(r,"p95_ms",3),ntext(r,"peak_aux_mib",2)],[r]) for r in scale_refs],double=True)
            delta=one(scale_refs,policy="delta_merge");fresh=one(scale_refs,policy="none")
            sec["E12"].append(f"1M、64 MiB、每事务追加 256 个向量时，delta merge 相对全局失效的配对加速为 {ci(delta,'global')} 倍。"
                f"有序 ID 漂移的调度中位数为 {ntext(delta,'id_drift_pct',3)}%，join 错误为 {ntext(delta,'join_err_pct',3)}%。"
                f"精确 Recall@10 则为 {ntext(delta,'recall10_exact',5)}，新鲜原生搜索为 {ntext(fresh,'recall10_exact',5)}。"
                "相近的召回率与请求级返回结果的差异同时出现。"+refs(delta,fresh))
            snip["E12"].append(("RQ5, substitute the nontransparent baseline paragraph; use fig_tradeoff",
                f"At 1M vectors, 64 MiB and 256 appends per transaction, delta merge achieved a paired speedup of {ci(delta,'global')} over full-version invalidation. "
                f"Its median ordered-ID drift was {ntext(delta,'id_drift_pct',3)}% and its join error was {ntext(delta,'join_err_pct',3)}%. Exact Recall@10 was "
                f"{ntext(delta,'recall10_exact',5)}, compared with {ntext(fresh,'recall10_exact',5)} for fresh native search.",refs(delta,fresh)))
    else:
        sec["E12"].append("尚缺 \u0060results/E12/tradeoff.csv\u0060。开发预检记录与正式服务调度分别保留；墙钟、漂移和各策略的 Recall@10 待正式结果表核验。")
        snip["E12"].append(("RQ5，非透明基线段落和 fig_tradeoff","等待语义缓存向量化实现、geometric、delta merge 与透明策略在同一服务负载的核验结果。",""))
    if e14:
        runs=[s for s in rows(root,"results/E14/schedules.csv") if scored_schedule(s)]
        sec["E14"].append(f"Zipf 请求共完成 {len(runs):,} 次已核验策略运行、{sum(int(s['requests']) for s in runs):,} 个服务请求。所有透明策略逐调度检查有序 ID、距离位和 join，均无漂移。"+refs(runs))
        fp=[r for r in e14 if r["policy"]=="footprint" and scored(r)]
        hit=[r for r in fp if float(r["alpha"])==1 and int(r["append_per_txn"])==16 and int(r["budget_mib"])==16]
        if hit:
            r=hit[0];h["H6"]=("成立" if float(r["speedup_vs_full"])>=1.10 else "不成立","Flat 相对全局版本的配对中位加速为 "+ci(r,"global")+" 倍，实际重复率为 "+ntext(r,"realized_repeat_pct",3)+"%。",refs(r))
        zrows=[]
        for r in fp:
            group=select(e14,alpha=r["alpha"],append_per_txn=r["append_per_txn"],budget_mib=r["budget_mib"])
            compact=one(group,policy="compact_beam_optimistic")
            zrows.append([r["alpha"],r["append_per_txn"],r["budget_mib"],ntext(r,"realized_repeat_pct"),
                          ci(r,"global"),ci(compact,"global"),ci(compact,"flat"),r["schedules"],refs(r,compact)])
        sec["E14"].append(table(["Zipf α","追加","预算 MiB","实际重复 %","Flat 对全局 [95%]","B2R 对全局 [95%]","B2R 对 Flat [95%]","调度数","来源"],zrows))
        if hit:
            rr=hit[0]; comparable=select(e14,alpha=rr["alpha"],append_per_txn=rr["append_per_txn"],budget_mib=rr["budget_mib"])
            epoch=one(comparable,policy="global");compact=one(comparable,policy="compact_beam_optimistic")
            sec["E14"].append(f"在 H6 指定条件下，Flat 的命中率为 {ntext(rr,'hit_pct',2)}%，全局失效为 {ntext(epoch,'hit_pct',2)}%。"
                f"B2R 相对全局版本为 {ci(compact,'global')} 倍，相对 Flat 为 {ci(compact,'flat')} 倍。"+refs(rr,epoch,compact))
            snip["E14"].append(("RQ5, extend the repetition workload paragraph",
                "For Zipf exponent 1.0 with 16 appends per transaction and a 16-MiB cache, the median realized repeat rate was "+ntext(rr,"realized_repeat_pct",3)+"%. Footprint caching achieved a paired speedup of "+ci(rr,"global")+" over full-version invalidation.",refs(hit)))
            tex["e14_zipf"]=tex_table("zipf","Footprint caching under Zipf workloads, 16 appends per transaction and 16 MiB.",
                 [r"$\alpha$","Repeat (\\%)","vs. global","p95 (ms)"],[
                ([r["alpha"],ntext(r,"realized_repeat_pct"),ci(r,"global"),ntext(r,"p95_ms",3)],[r]) for r in fp if int(r["append_per_txn"])==16 and int(r["budget_mib"])==16])
    else:
        sec["E14"].append("尚缺 \u0060results/E14/paired.csv\u0060。Zipf 下的实际重复率、命中和相对全局版本加速均待测。")
        snip["E14"].append(("RQ5，重复率与外部效度","等待 Zipf 配对数据后报告实际重复比例和速度，生产流量的外推仍应单独讨论。",""))
    if coverage:
        coverage_10m(root,coverage,h,sec["E13"],snip["E13"],tex)
    else:
        sec["E13"].append("尚缺千万级同一快照的 \u0060coverage.csv\u0060 和更新前 Recall@10。确定性属性、删除样本预处理见 \u0060results/E13/input_preparation.json\u0060；这些文件不提供查询覆盖率。")
        snip["E13"].append(("RQ4、补充 Table fullcov、外部效度","等待完整的 10M 索引与原生对照数据后再更新最大规模和覆盖率结论。",""))
    if service:
        service_10m(root,service,labels,sec["E13"],snip["E13"],tex)
    else:sec["E13"].append("10M 服务尚缺 \u0060results/E13/paired.csv\u0060，调度数和墙钟收益未知。")
    for exp,data in [("E10",e10),("E12",e12),("E14",e14),("E13",service)]:
        na=[r for r in data if r.get("status")=="N/A"]
        if na:sec[exp].append(table(["不可行配置","MiB","追加","策略","所需共享字节","原因","来源"],
            [[r["scale"],r["budget_mib"],r["append_per_txn"],r["policy"],r.get("required_bytes") or "—",r["reason"],refs(r)] for r in na]))
    comparative=combined_comparisons([("E10",e10),("E12",e12),("E14",e14),("E13b",service)],labels)
    if comparative:
        rec[0]=comparative[0]+"\n\n"+comparative[1]+"\n\n"+rec[0]
    if h["H1"][0]=="成立" and h["H4"][0]=="成立":
        rec.append("可以把“对新鲜原生执行透明的 ANN 缓存”作为系统实验的主线。预注册配置已有配对墙钟收益，非透明对照也测出了需要权衡的漂移。正文应写清有效预算、更新强度和索引规模；保留跨任务的输出契约框架来解释何种漂移会破坏下游接口。"+h["H1"][2]+"；"+h["H4"][2])
    else:
        rec.append("保留全文以输出契约为主线。ANN 缓存一节可集中讨论“对新鲜原生执行透明的缓存”，把收窄资格检查和可验证的紧凑表示作为实现贡献。现有证书覆盖率证据尚不足以单独支撑普遍的端到端加速。")
    rec.append("在定理 3 后加入 B1 的实测删除结果和 FP16 端点反例；更新正文 \u0060tab:certcost\u0060、补充 \u0060tab:fullcov\u0060 和外部效度中的 1% 删除结论。SIFT 覆盖率表明紧凑证书的保真程度受距离尺度影响。服务段落应把 R2 的基线、R3 的配对预算扫描和 Zipf 结果分别标记。")
    if not e10 or not e12 or not e14 or not coverage:rec.append("尚无实测数值的图表保留为待补。吞吐结论需要服务墙钟和置信区间，生产适用性还需要真实到达流量。")


def scored_schedule(row):
    return row.get("status")=="verified"
