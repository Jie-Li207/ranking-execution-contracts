"""Report the 10M experiment and within-schedule comparisons across workloads."""
import json
import math
from itertools import product

from evidence import ci, fixed, one, refs, rows, select, table, tex_table


def coverage_10m(root, coverage, hypotheses, section, snippets, tables):
    if not coverage:
        return
    directory = root / "results/E13"
    metadata = json.loads((directory / "coverage_provenance.json").read_text(encoding="utf-8-sig"))
    selected = metadata["selected_variant"]
    guards = ["Flat", "Tiered", "B0", selected]
    cases = [("append", n, f"+{n:,}") for n in (16, 256, 1024, 4096, 16384)]
    cases += [("soft_delete_permille", 1, "Delete 0.1%"), ("soft_delete_permille", 10, "Delete 1%"),
              ("filter_append1024_pct", 50, "Filter 50%"), ("filter_append1024_pct", 20, "Filter 20%")]
    scope = rows(root, "results/E13/contract_scope.csv")
    recall = one(rows(root, "results/E13/recall.csv"))
    per_query = rows(root, "results/E13/recall_per_query.csv")
    k = int(recall["k"])
    n = int(recall["queries"])
    if (selected, int(metadata["confirmation_queries"]), n, k, int(recall["ef"])) != ("B2R", 2048, 2048, 10, 128):
        raise ValueError("10M confirmation protocol mismatch")
    ordinals = {int(r["query_ordinal"]) for r in per_query}
    if len(coverage) != len(cases)*len(guards) or len(scope) != 8 or len(per_query) != n or ordinals != set(range(n)):
        raise ValueError("Incomplete 10M coverage/recall grid")
    overlap = 0
    for r in per_query:
        native, exact = (set(map(int, r[key].split())) for key in ("native_labels", "exact_labels"))
        hits = len(native & exact)
        if len(native) != k or len(exact) != k or hits != int(r["overlap_at_10"]):
            raise ValueError(("10M recall label mismatch", r.line))
        overlap += hits
    if (int(recall["total_overlap"]), int(recall["total_labels"])) != (overlap, n*k) or not math.isclose(float(recall["recall_at_10"]), overlap/(n*k), abs_tol=1e-12):
        raise ValueError("10M recall denominator or numerator mismatch")
    section.append(f"构建种子 {recall['seed']}，k={k}、ef={recall['ef']}。更新前原生 Recall@10 为 "
                   f"{fixed(recall['recall_at_10'],5)}（{overlap:,}/{n*k:,} 个标签，{n:,} 个确认查询）。"
                   "分子由逐查询原生与穷举前十标签的集合交集还原。"+refs(recall, per_query))
    lines, paper = [], []
    accepted = 0
    evaluated = 0
    for mutation, amount, display in cases:
        counts, percentages, sources = [], [], []
        for guard in guards:
            r = one(coverage, mutation=mutation, amount=amount, variant=guard, seed=recall["seed"], scale=10000000)
            sources.append(r)
            if mutation != "append" and guard in ("Flat","Tiered"):
                reason = one(scope, variant=guard, mutation=mutation, amount=amount)
                if not reason["reason"] or any(r[key] != "N/A" for key in ("admitted","total","coverage_pct","false_adm")):
                    raise ValueError(("Invalid contract-scope row", r.line))
                counts.append("N/A")
                percentages.append("N/A")
                sources.append(reason)
            else:
                a, total = int(r["admitted"]), int(r["total"])
                if not (0 <= a <= total == n and int(r["false_adm"]) == 0 and
                        math.isclose(float(r["coverage_pct"]), 100*a/total, abs_tol=1e-10)):
                    raise ValueError(("Invalid coverage or exactness", r.line))
                accepted += a
                evaluated += total
                counts.append(f"{a:,}/{total:,} ({float(r['coverage_pct']):.2f}%)")
                percentages.append(f"{float(r['coverage_pct']):.2f}")
        lines.append([display, *counts, refs(sources)])
        paper.append(([display.replace("%",r"\%"), *percentages], sources))
    section.append(table(["变更",*guards,"来源"],lines))
    section.append(f"表中计量单位为策略、变更和查询的组合。可用格进行了 {evaluated:,} 次判断，"
                   f"其中 {accepted:,} 次准入全部通过原生有序 ID 和距离位核验。Flat、Tiered 各有四个 N/A 格，"
                   "其原始契约适用于未过滤的纯追加，未定义软删除和过滤验证。"+refs(coverage,scope))
    flat, b0 = [one(coverage,mutation="append",amount=1024,variant=x) for x in ("Flat","B0")]
    desc = f"B0 为 {int(b0['admitted']):,}/{n:,}（{fixed(b0['coverage_pct'])}%），Flat 为 {int(flat['admitted']):,}/{n:,}（{fixed(flat['coverage_pct'])}%）。"
    passed = int(b0["admitted"])*100 >= 80*n and int(flat["admitted"])*100 >= 50*n
    hypotheses["H5"] = ("成立" if passed else "不成立",desc,refs(flat,b0))
    anchor = one(rows(root,"results/E11/headline.csv"),variant="B0",mutation="append",amount=1024)
    diff = float(b0["coverage_pct"])-float(anchor["coverage_pct"])
    section.append(f"相同追加量下，完整 Beam 在 1M 的覆盖率为 {fixed(anchor['coverage_pct'])}%，"
                   f"在 10M 为 {fixed(b0['coverage_pct'])}%（差 {diff:+.2f} 个百分点）。两个规模分别使用各自的冻结索引。"+refs(anchor,b0))
    text = (f"On the 10M index after 1,024 appends, full Beam admitted {int(b0['admitted']):,} of {n:,} confirmation queries "
            f"({fixed(b0['coverage_pct'])}%) and Flat admitted {int(flat['admitted']):,} ({fixed(flat['coverage_pct'])}%). "
            f"Pre-update native Recall@10 against exhaustive search was {fixed(recall['recall_at_10'],5)} "
            f"({overlap:,}/{n*k:,} labels).")
    snippets.append(("RQ4, expand coverage and supplement Table fullcov; Discussion, external validity",text,refs(flat,b0,recall)))
    tables["e13_coverage"] = tex_table("scalecoverage","10M certificate coverage (\\%) on 2,048 confirmation queries. "
        "Filter rows follow 1,024 appends. N/A denotes a change outside the unfiltered append-only contract.",
        ["Change",*guards],paper)


def service_10m(root, service, labels, section, snippets, tables):
    schedules = rows(root,"results/E13/schedules.csv")
    valid = [r for r in schedules if r["status"]=="verified"]
    seeds = sorted({int(r["seed"]) for r in schedules})
    count = sum(int(r["requests"]) for r in valid)
    section.append(f"10M 服务使用 {len(seeds)} 个配对调度种子（{seeds[0]} 至 {seeds[-1]}），"
                   f"共完成 {len(valid):,} 次策略运行，核验 {count:,} 个请求。各可计时策略均无有序 ID、距离位或 join 漂移。"+refs(schedules))
    if len(seeds)!=20:
        schedule_note=json.loads((root/"results/E13/service_schedules.json").read_text(encoding="utf-8-sig"))
        if schedule_note["schedules"]!=len(seeds) or not schedule_note["reason"]:
            raise ValueError("Missing reason for shortened 10M service schedule")
        section.append("缩短配对调度的实际原因见 `results/E13/service_schedules.json`。"+schedule_note["reason"])
    section.append(table(["每事务追加","MiB","策略","对全局 [95%]","对 Flat [95%]","p95 ms","调度数","状态","来源"],
        [[r["append_per_txn"],r["budget_mib"],labels[r["policy"]],ci(r,"global"),ci(r,"flat"),
          fixed(r["p95_ms"],3) if r.get("p95_ms") else "N/A",r["schedules"],r["status"],refs(r)] for r in service]))
    paper=[]
    for u,b in product((16,64),(64,128)):
        flat,b0,compact=[one(service,append_per_txn=u,budget_mib=b,policy=p) for p in ("footprint","beam_optimistic","compact_beam_optimistic")]
        paper.append(([u,b,ci(flat,"global"),ci(b0,"global"),ci(compact,"global"),ci(b0,"flat"),ci(compact,"flat")],[flat,b0,compact]))
    tables["e13_service"]=tex_table("scaleservice","10M paired speedups [95\\% schedule-bootstrap intervals]. "
        "N/A denotes an unavailable policy or comparison. The full service table records each policy and its budget.",
        ["Appends","MiB","Flat/global","B0/global","B2R/global","B0/Flat","B2R/Flat"],paper,double=True)
    na=[r for r in service if r["status"]=="N/A"]
    flat_na=[r for r in na if r["policy"]=="footprint" and r.get("required_bytes")]
    if flat_na:
        offline=one(rows(root,"results/E13/coverage.csv"),variant="Flat",mutation="append",amount=1024)
        section.append("离线覆盖率与服务预算使用各自原有实现。10M 离线 Flat 的共享版本状态为 "
                       f"{int(offline['shared_bytes']):,} B。服务中 Flat 的版本状态在 "
                       +"、".join(sorted({r["budget_mib"]+" MiB" for r in flat_na}))+" 超出预算，"
                       "该格可比较其他策略与全局失效，相对 Flat 的墙钟倍数缺失。各格所需字节见不可行配置表。"+refs(offline,flat_na))
    snippets.append(("RQ5, after Table servicephase, 10M scale",
        f"The 10M service completed {len(valid):,} policy-schedule runs and verified {count:,} requests. "
        f"Of the {len(service)} policy configurations, {len(na)} were unavailable and "
        f"{len(service)-len(na)} were measured. Ordered results, distance bits and joined revisions matched the fresh oracle in every measured run.",
        refs(service,valid)))
    excerpt=[]
    comparison_rows=[]
    for budget in (64,128):
        compact=one(service,append_per_txn=16,budget_mib=budget,policy="compact_beam_optimistic")
        flat=one(service,append_per_txn=16,budget_mib=budget,policy="footprint")
        comparison_rows.extend([compact,flat])
        if compact["status"]!="verified":
            excerpt.append(f"At {budget} MiB, compact Beam was unavailable.")
        else:
            text=f"At {budget} MiB, compact Beam achieved a paired speedup of {ci(compact,'global')} over global invalidation"
            if flat["status"]=="verified":
                text+=f" and {ci(compact,'flat')} over Flat."
            elif flat.get("required_bytes"):
                text+=f". Flat required {int(flat['required_bytes']):,} shared bytes before caching any entries."
            else:
                text+=". The Flat comparison was unavailable."
            excerpt.append(text)
    snippets.append(("RQ5, 10M anchor, Table servicephase","With 16 appends per transaction on the 10M index, the cache budget determined which comparisons were feasible. "
                     +" ".join(excerpt),refs(comparison_rows)))


def combined_comparisons(grids, labels):
    summaries, winners, covered = [], [], []
    all_policy_rows = []
    for experiment, grid in grids:
        if not grid:
            continue
        beam = [r for r in grid if r["policy"] in ("beam_optimistic","compact_beam_optimistic")]
        paired = [r for r in beam if r["status"]=="verified" and all(r.get(col,"") not in ("N/A","") for col in
                  ("ci_fp_lo","ci_full_lo","speedup_vs_footprint","speedup_vs_full"))]
        pt = [r for r in paired if float(r["speedup_vs_footprint"])>1 and float(r["speedup_vs_full"])>1]
        both = [r for r in paired if float(r["ci_fp_lo"])>1 and float(r["ci_full_lo"])>1]
        summaries.append([experiment,len(beam),len(paired),len(pt),len(both),refs(beam)])
        all_policy_rows.extend(beam)
        winners.extend((experiment,r) for r in both)
        covered.append(experiment)
    if not summaries:
        return None
    judged = sum(r[2] for r in summaries)
    planned = sum(r[1] for r in summaries)
    points = sum(r[3] for r in summaries)
    scope = "、".join(covered)
    text = (f"对 {scope} 各自的调度作配对比较，{planned} 个 Beam 策略与配置组合中有 {judged} 个可同时对照 Flat 和全局失效。"
            f"两个加速比点估计均大于 1 的有 {points} 个，两个逐配置 95% 区间下限均大于 1 的有 {len(winners)} 个。"
            "实验间重复使用的配置分别计数；此描述性扫描未校正多重比较。"+refs(all_policy_rows))
    body = table(["实验","Beam 策略配置","两个对照均可测","两个点估计均 >1","两个区间下限均 >1","来源"],summaries)
    if winners:
        body+="\n\n"+table(["实验","规模","追加","MiB","Zipf α","策略","相对 Flat [95%]","相对全局 [95%]","来源"],
                [[e,r["scale"],r["append_per_txn"],r["budget_mib"],r.get("alpha","—"),labels[r["policy"]],ci(r,"flat"),ci(r,"global"),refs(r)] for e,r in winners])
    return text,body
