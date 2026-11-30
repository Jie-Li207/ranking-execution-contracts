"""Evaluate H7–H14 only from sealed result tables and cite their data lines."""
from aggregate import csvrows

PASS="成立"
FAIL="不成立"
UNKNOWN="无法判定"

def load(root,exp,file):
    p=root/exp/file
    if not p.exists(): return []
    rows=csvrows(p)
    for i,r in enumerate(rows,2):
        r["_ref"]=f"results/{exp}/{file} L{i}"
    return rows

def metric(r,name):
    value=r.get(name)
    return None if value in ("",None) else float(value)

def verdict(flags,expected):
    if False in flags: return FAIL
    if len(flags)==expected and all(x is True for x in flags):return PASS
    return UNKNOWN

def find(rows,u,b,p,c=None):
    return next((r for r in rows if (int(r["append_per_txn"]),int(r["budget_mib"]),r["policy"])==(u,b,p)
                 and (c is None or r["guard_capacity"]==c) and r["status"]=="verified"),None)

def evaluate(root):
    tables={e:load(root,e,"paired.csv") for e in ("E16","E17","E18","E19")}
    out=[]
    def add(h,v,scope,d,refs):
        out.append(dict(hypothesis=h,verdict=v,scope=scope,evidence="。".join(d) if d else "目前没有符合该判定所需的完整数据。",
                        csv_rows=" | ".join(dict.fromkeys(refs))))
    flags=[]; detail=[]; refs=[]
    for u,b in ((16,64),(16,128),(64,128)):
        rr=[find(tables["E19"],u,b,p) for p in ("flatSo","flat32o","compact")]
        if any(r is None for r in rr): continue
        s,d,c=rr; small=metric(s,"state_total_bytes");dense=metric(d,"state_versions_bytes"); guard=metric(c,"state_total_bytes")
        flags.append(small<=4*2**20 and dense==40065536 and guard>=5*small)
        detail.append(f"u={u}，{b} MiB，稀疏 {small:,.0f} B、稠密版本 {dense:,.0f} B、guard {guard:,.0f} B（{guard/small:.2f} 倍）")
        refs.extend(r["_ref"] for r in rr)
    add("H7",verdict(flags,3),"10M，全部三个预算/更新格，compact sized",detail,refs)
    h8=load(root,"E16","h8.csv"); flags=[];detail=[];refs=[]
    for u,b in ((16,16),(16,64),(64,64),(256,64)):
        rr=[r for r in h8 if (int(r["append_per_txn"]),int(r["budget_mib"]))==(u,b)]
        if not rr: continue
        refs.extend([rr[0]["_ref"],rr[-1]["_ref"]])
        if any(r["eligible"]!="True" for r in rr):
            detail.append(f"u={u}，{b} MiB，至少一个策略存在淘汰，未纳入 H8")
            continue
        mismatches=sum(r["mask_equal"]!="True" or r["admissions_equal"]!="True" for r in rr)
        flags.append(len(rr)==20 and mismatches==0);detail.append(f"u={u}，{b} MiB，差异调度 {mismatches}/{len(rr)}")
    if (root/"E16/H8_blocking_witness.csv").is_file():
        flags.append(False);refs.append("results/E16/H8_blocking_witness.csv L2");detail.append("二次核验保存了阻断性差异见证")
    add("H8",verdict(flags,len(flags)) if flags else UNKNOWN,"三个读写锁 Flat 均无淘汰的格。逐请求掩码及跨更新准入计数",detail,refs)
    rr=[find(tables["E16"],u,64,"flat32o") for u in (16,64,256)]
    actual=[r for r in rr if r is not None and metric(r,"speedup_vs_flat32g") is not None]
    flags=[metric(r,"speedup_vs_flat32g")>=1 for r in actual]
    decision=FAIL if False in flags else (PASS if any(metric(r,"ci_flat32g_lo")>1 for r in actual) else FAIL) if len(actual)==3 else UNKNOWN
    add("H9",decision,"1M/64 MiB，flat32o 相对同证书 flat32g 的配对速度",
        [f"u={r['append_per_txn']} 为 {metric(r,'speedup_vs_flat32g'):.3f} [{metric(r,'ci_flat32g_lo'):.3f}, {metric(r,'ci_flat32g_hi'):.3f}]" for r in actual],
        [r["_ref"] for r in actual])
    flags=[];detail=[];refs=[]
    for u,b in ((16,16),(16,64),(64,64),(256,64)):
        for cap in ("default","sized"):
            a=find(tables["E16"],u,b,"compactNT",cap);base=find(tables["E16"],u,b,"compact",cap);flat=find(tables["E16"],u,b,"flatSo")
            if not all((a,base,flat)):continue
            off,on,f=[metric(r,"hit_pct") for r in (a,base,flat)]
            flags.append(off>on and (u!=256 or off>=f))
            detail.append(f"u={u}，{b} MiB，{cap}，touch 关/开 {off:.2f}/{on:.2f}%"+(f"，flatSo {f:.2f}%" if u==256 else ""))
            refs.extend(r["_ref"] for r in (a,base,flat))
    add("H10",verdict(flags,8),"按相同容量配对，分别检验 default 和 sized。u=256 两者另与 flatSo 对照",detail,refs)
    valid=[];detail=[];refs=[]
    for e in ("E16","E17"):
        for r in tables[e]:
            if r["policy"]!="compactNT" or r["guard_capacity"]!="sized" or metric(r,"ci_flatSo_lo") is None:continue
            lower=metric(r,"ci_flatSo_lo")
            valid.append(lower>1)
            detail.append(f"{e} u={r['append_per_txn']}，{r['budget_mib']} MiB，{metric(r,'speedup_vs_flatSo'):.3f} [{lower:.3f}, {metric(r,'ci_flatSo_hi'):.3f}]")
            refs.append(r["_ref"])
            if lower>1:
                flat=find(tables[e],int(r["append_per_txn"]),int(r["budget_mib"]),"flatSo")
                detail.append(f"在此阳性格，compactNT/flatSo 的写事务占比分别为 {metric(r,'writer_wall_pct'):.2f}/{metric(flat,'writer_wall_pct'):.2f}%，读者 p95 分别为 {metric(r,'p95_ms'):.3f}/{metric(flat,'p95_ms'):.3f} ms")
                refs.append(flat["_ref"])
    add("H11",PASS if any(valid) else FAIL if len(valid)==6 else UNKNOWN,"主终点，1M 的 E16/E17。compactNT sized 相对 flatSo，区间下界严格大于 1",detail,refs)
    flags=[];detail=[];refs=[]
    for u in (1024,4096):
        compact=find(tables["E17"],u,128,"compactNT","sized"); flat=find(tables["E17"],u,128,"flatSo")
        if not compact or not flat:continue
        flags.append(metric(compact,"hit_pct")>metric(flat,"hit_pct"))
        detail.append(f"u={u}，compactNT/flatSo 命中 {metric(compact,'hit_pct'):.2f}/{metric(flat,'hit_pct'):.2f}%，读者 p95 {metric(compact,'p95_ms'):.3f}/{metric(flat,'p95_ms'):.3f} ms，写事务墙钟占比 {metric(compact,'writer_wall_pct'):.1f}/{metric(flat,'writer_wall_pct'):.1f}%")
        refs.extend([compact["_ref"],flat["_ref"]])
    add("H12",verdict(flags,2),"1M/128 MiB。写者占比超过 50% 的策略用命中率及读者 p95 描述",detail,refs)
    all_s=load(root,"E16","schedules.csv"); flags=[];detail=[];refs=[]
    for u,b in ((16,16),(16,64),(64,64),(256,64)):
        for p in ("compact","beam","compactNT"):
            d=find(tables["E16"],u,b,p,"default");s=find(tables["E16"],u,b,p,"sized")
            if not d or not s:
                if p=="beam" and b==64: detail.append(f"u={u}，64 MiB 的 beam 未列入 E16 策略表")
                continue
            sched=[r for r in all_s if r["policy"]==p and (int(r["append_per_txn"]),int(r["budget_mib"]))==(u,b) and r["status"]=="verified"]
            a=[int(float(r["guard_resets"])) for r in sched if r["guard_capacity"]=="default"]
            z=[int(float(r["guard_resets"])) for r in sched if r["guard_capacity"]=="sized"]
            correct=(min(a)>=1 if u==256 else max(a)==0) if p!="compactNT" else True
            flags.append(len(a)==len(z)==20 and max(z)==0 and correct and metric(s,"hit_pct")>=metric(d,"hit_pct"))
            detail.append(f"u={u}，{b} MiB，{p} 默认/公式容量重置范围 {min(a)}–{max(a)}/{min(z)}–{max(z)}，命中率变化 {metric(s,'hit_pct')-metric(d,'hit_pct'):+.2f} 个百分点")
            refs.extend([d["_ref"],s["_ref"],sched[0]["_ref"],sched[-1]["_ref"]])
    # At u=64 and 256 the registered grid lacks beam. A measured contradiction can still falsify H13.
    add("H13",FAIL if False in flags else UNKNOWN,"E16 容量消融。预注册的 beam 更新量条件部分未测",detail,refs)
    replay=load(root,"E20","replay.csv");flags=[];detail=[];refs=[]
    for r in replay:
        if r["condition"] not in ("plain","delete_1pct","attr_lt_5"):continue
        good=int(r["scale"])==100000 and int(r["queries"])==2048 and int(r["events_compared"])>0 and int(r["mismatches"])==int(r["p4_path_mismatches"])==0
        flags.append(good);detail.append(f"{r['condition']} 比较 {r['events_compared']} 个事件，规格不匹配 {r['mismatches']}，平局 {r['tie_events']}，P4 路径差异 {r['p4_path_mismatches']}")
        refs.append(r["_ref"])
    add("H14",verdict(flags,3),"100k / 三种条件。距离平局集合等价另行计数",detail,refs)
    by_stage={"H7":("E19",),"H8":("E16",),"H9":("E16",),"H10":("E16",),
              "H11":("E16","E17"),"H12":("E17",),"H13":("E16",)}
    for h in out:
        if h["verdict"]!=UNKNOWN or h["csv_rows"]:continue
        unavailable=[r for stage in by_stage.get(h["hypothesis"],()) for r in tables[stage] if r.get("status")=="N/A"]
        if unavailable:
            h["csv_rows"]=" | ".join(r["_ref"] for r in unavailable)
            h["evidence"]="已记录无法运行的策略格，缺少假设需要的对照。"+"。".join(
                f"u={r['append_per_txn']}、{r['budget_mib']} MiB 的 {r['policy']} 为 N/A（{r['reason']}）" for r in unavailable)
    return out
