"""Independent P1–P4 model. Oracle: unchanged R2 list search; recorder: heap."""
import argparse
import csv
import heapq
import importlib.util
import json
import math
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
source = ROOT / "outputs/reference_check/check.py"
spec = importlib.util.spec_from_file_location("r2_reference", source)
model = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = model
spec.loader.exec_module(model)


def bits16(number):
    try:
        return int.from_bytes(struct.pack(">e", number), "big")
    except OverflowError:
        return 0xfc00 if number < 0 else 0x7c00


def half(h):
    return struct.unpack(">e", h.to_bytes(2, "big"))[0]


def down(number):
    h = bits16(number)
    if half(h) > number:
        h = (0x8001 if h == 0 else h + 1 if h & 0x8000 else h - 1)
    return h


def up(h):
    return h if h == 0x7c00 else (1 if h == 0x8000 else h - 1 if h & 0x8000 else h + 1)


def record(g, req):
    t = original_record(g, req)
    b = max(req.k, req.ef)
    ok = g.allowed(t.e0, req.select)
    first = g.d(req.q, t.e0) if ok else math.inf
    frontier = [(first, t.e0)]
    best = [(-first, -t.e0)] if ok else []
    visited = {t.e0}
    t.pushed = {t.e0: g.elig_v[t.e0]}
    while frontier:
        distance, u = heapq.heappop(frontier)
        if len(best) == b and distance > -best[0][0]:
            break
        for v in g.layers[0].get(u, ()):
            if v in visited:
                continue
            visited.add(v)
            d = g.d(req.q, v)
            if len(best) == b and d >= -best[0][0]:
                continue
            heapq.heappush(frontier, (d, v))
            t.pushed[v] = g.elig_v[v]
            if g.allowed(v, req.select):
                heapq.heappush(best, (-d, -v))
                if len(best) > b:
                    heapq.heappop(best)
    assert t.answer == tuple(sorted((-dd, -v) for dd, v in best)[:req.k])
    return t


original_record = model.record
original_decision = model.decision


def decision(policy, g, trace, req):
    if policy == "B0":
        return original_decision("beam", g, trace, req)
    if req != trace.req:
        return "key"
    if model.phase1(g, req.q)[0] != trace.e0:
        return "entry"
    for u, (version, prune, tau) in trace.scans.items():
        if prune != g.prune_v[u]:
            return "rewrite"
        if version == g.base_v[u]:
            continue
        if policy != "B1":
            h = down(tau)
            tau = half(up(h) if policy == "B2R" and math.isfinite(half(h)) else h)
        if not math.isfinite(tau):
            return "unfilled"
        for ver, v in g.logs[u]:
            if ver > version and g.d(req.q, v) < tau:
                return "near_tail"
    return "eligibility" if any(g.elig_v[u] != ver for u, ver in trace.pushed.items()) else "admit"


def witness(out):
    # P1: deterministic total queue order. P2: strict bound and stopping.
    # P3: one appended new id at a single old adjacency tail. P4: fixed upper lists.
    g = model.Graph([(0.12468,)] * 4096)
    g.d = lambda q, u: struct.unpack("f", struct.pack("f", 1 - g.points[u][0]))[0]
    g.layers[0][0] = list(range(1, 128))
    req = model.Request((1.0,), 10, 128)
    t = record(g, req)
    e0, before = model.fresh(g, req)
    assert (e0, before) == (t.e0, t.answer)
    new = g.insert((0.12485,), [])
    g.tail(1, new)
    fresh_e0, after = model.fresh(g, req)
    decisions = {p: decision(p, g, t, req) for p in ("B0", "B1", "B2_literal", "B2R")}
    assert decisions == {"B0": "near_tail", "B1": "near_tail", "B2_literal": "admit", "B2R": "near_tail"}
    assert fresh_e0 == e0 and before != after and after[0][1] == new
    result = dict(base_n=4096, k=req.k, ef=req.ef, e0=e0, fresh_e0=fresh_e0,
                  changed_list=1, added_id=new, cached_prune=t.scans[1][1], fresh_prune=g.prune_v[1],
                  full_tau=t.scans[1][2], floor_half=half(down(t.scans[1][2])), new_distance=g.d(req.q,new),
                  cached_top1=before[0][1], fresh_top1=after[0][1], **decisions)
    model.save_csv(out / "reference_witness.csv", [result])


def validate(out):
    model.record, model.decision = record, decision
    model.POLICIES = ("B0", "B1", "B2R")
    rows = []
    for mixed in (False, True):
        rows.extend(model.fuzz(160, mixed))
    for a, b, c in zip(rows[::3], rows[1::3], rows[2::3]):
        assert (a["decision"] != "admit" and c["decision"] != "admit") or b["decision"] == "admit"
    fixture = model.fixture()
    trace = record(fixture, model.Request((0,), 2, 2))
    fixture.toggle_deleted(3)
    assert decision("B0", fixture, trace, trace.req) == "eligibility"
    assert decision("B1", fixture, trace, trace.req) == "admit"
    assert decision("B2R", fixture, trace, trace.req) == "admit"
    assert model.fresh(fixture, trace.req) == (trace.e0, trace.answer)
    model.save_csv(out / "reference_fuzz.csv", rows)
    summary = [dict(policy=p, checks=sum(r["policy"] == p for r in rows),
                    admissions=sum(r["policy"] == p and r["decision"] == "admit" for r in rows),
                    false_adm=sum(r["policy"] == p and r["decision"] == "admit" and not r["answer_equal"] for r in rows))
               for p in model.POLICIES]
    model.save_csv(out / "reference_summary.csv", summary)

def scripted(out):
    model.record = record
    model.POLICIES = ("flat","tiered","beam")
    observed=[]
    def inspect(policy, g, t, req):
        baseline=original_decision(policy,g,t,req)
        if policy=="beam":
            _,answer=model.fresh(g,req)
            actual={k:decision(k,g,t,req) for k in ("B0","B1","B2R")}
            assert actual["B0"]==baseline
            assert actual["B1"]=="admit" or all(actual[k]!="admit" for k in ("B0","B2R"))
            assert answer==t.answer or "admit" not in actual.values()
            observed.append(actual)
        return baseline
    model.decision=inspect
    cases=model.scenarios()
    assert len(cases)==len(observed)
    model.save_csv(out/"reference_scripted.csv",[
        {"case":case["case"],"base_n":case["base_n"],"final_n":case["final_n"],
         "answer_equal":case["answer_equal"],**decisions}
        for case,decisions in zip(cases,observed)])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=("witness", "validate", "scripted"))
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    {"witness":witness,"validate":validate,"scripted":scripted}[args.mode](args.out)
