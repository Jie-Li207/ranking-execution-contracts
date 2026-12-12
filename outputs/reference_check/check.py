"""Executable small-graph model for TKDE v2. Python 3.10+, standard library."""
import argparse
import csv
import hashlib
import heapq
import json
import math
import random
from bisect import insort
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

SEED = 20261030
POLICIES = ("flat", "tiered", "beam")


class Graph:
    def __init__(self, points):
        self.points = list(points)
        self.layers = [{} for _ in range(3)]
        self.entry = 0
        self.all_v = Counter()
        self.base_v = Counter()
        self.prune_v = Counter()
        self.logs = {}
        self.elig_v = Counter()
        self.elig_epoch = 0
        self.deleted = set()
        self.attr = [u % 10 for u in range(len(points))]

    def d(self, q, u):
        return sum((a - b) ** 2 for a, b in zip(q, self.points[u]))

    def allowed(self, u, select):
        return u not in self.deleted and self.attr[u] < select

    def insert(self, point, neighbors):
        u = len(self.points)
        self.points.append(point)
        self.attr.append(u % 10)
        self.layers[0][u] = list(neighbors)
        return u

    def tail(self, u, new_id):
        self.layers[0].setdefault(u, []).append(new_id)
        self.all_v[u] += 1
        self.base_v[u] += 1
        self.logs.setdefault(u, []).append((self.base_v[u], new_id))

    def rewrite(self, level, u, neighbors):
        if self.layers[level].get(u, []) == neighbors:
            return
        self.layers[level][u] = list(neighbors)
        self.all_v[u] += 1
        if level == 0:
            self.base_v[u] += 1
            self.prune_v[u] += 1
            self.logs[u] = []

    def toggle_deleted(self, u):
        if u in self.deleted:
            self.deleted.remove(u)
        else:
            self.deleted.add(u)
        self.elig_v[u] += 1
        self.elig_epoch += 1

    def change_attr(self, u):
        self.attr[u] = (self.attr[u] + 5) % 10
        self.elig_v[u] += 1
        self.elig_epoch += 1


def phase1(g, q):
    u = g.entry
    reads = set()
    for level in reversed(g.layers[1:]):
        while True:
            previous = u
            reads.add(u)
            for v in level.get(u, []):
                if g.d(q, v) < g.d(q, u):
                    u = v
            if u == previous:
                break
    return u, reads


@dataclass(frozen=True)
class Request:
    q: tuple
    k: int
    ef: int
    select: int = 10


@dataclass
class Trace:
    req: Request
    header: tuple
    e0: int
    all_v: dict
    scans: dict
    elig_v: dict
    elig_epoch: int
    has_deleted: bool
    answer: tuple


def record(g, req):
    q, b = req.q, max(req.k, req.ef)
    e0, upper = phase1(g, q)
    ok = g.allowed(e0, req.select)
    first = g.d(q, e0) if ok else math.inf
    frontier = [(first, e0)]
    best = [(-first, -e0)] if ok else []
    visited = {e0}
    scans = {}
    while frontier:
        distance, u = heapq.heappop(frontier)
        if len(best) == b and distance > -best[0][0]:
            break
        bound = -best[0][0] if len(best) == b else math.inf
        scans[u] = (g.base_v[u], g.prune_v[u], bound)
        for v in g.layers[0].get(u, []):
            if v in visited:
                continue
            visited.add(v)
            dv = g.d(q, v)
            if len(best) == b and dv >= -best[0][0]:
                continue
            heapq.heappush(frontier, (dv, v))
            if g.allowed(v, req.select):
                heapq.heappush(best, (-dv, -v))
                if len(best) > b:
                    heapq.heappop(best)
    answer = tuple(sorted((-d, -u) for d, u in best)[:req.k])
    return Trace(req, (g.entry, len(g.layers)), e0,
                 {u: g.all_v[u] for u in upper.union(scans)}, scans,
                 {u: g.elig_v[u] for u in visited}, g.elig_epoch,
                 bool(g.deleted), answer)


def fresh(g, req):
    """Independent list-based traversal. Reads no recording or validator metadata."""
    u = g.entry
    for level in range(len(g.layers) - 1, 0, -1):
        while True:
            options = [u] + g.layers[level].get(u, [])
            target = min(options, key=lambda v: g.d(req.q, v))
            if target == u:
                break
            u = target
    e0 = u
    eligible = g.allowed(u, req.select)
    result = [(g.d(req.q, u), u)] if eligible else []
    pending = result.copy() if eligible else [(math.inf, u)]
    seen = {u}
    capacity = max(req.k, req.ef)
    while pending:
        nearest, node = pending.pop(0)
        if len(result) == capacity and nearest > result[-1][0]:
            break
        for v in g.layers[0].get(node, []):
            if v in seen:
                continue
            seen.add(v)
            pair = (g.d(req.q, v), v)
            if len(result) < capacity or pair[0] < result[-1][0]:
                insort(pending, pair)
                if g.allowed(v, req.select):
                    insort(result, pair)
                    del result[capacity:]
    return e0, tuple(result[:req.k])


def decision(policy, g, t, req):
    if req != t.req:
        return "key"
    if policy != "beam" and (req.select != 10 or t.has_deleted
                             or t.elig_epoch != g.elig_epoch):
        return "unsupported"
    if policy == "flat":
        if t.header != (g.entry, len(g.layers)):
            return "header"
        return "all_version" if any(g.all_v[u] != v for u, v in t.all_v.items()) else "admit"
    if phase1(g, req.q)[0] != t.e0:
        return "entry"
    if policy == "tiered":
        return "base_version" if any(g.base_v[u] != v for u, (v, _, _) in t.scans.items()) else "admit"
    if any(g.prune_v[u] != pv for u, (_, pv, _) in t.scans.items()):
        return "rewrite"
    for u, (version, _, bound) in t.scans.items():
        if version == g.base_v[u]:
            continue
        if bound == math.inf:
            return "unfilled"
        if any(g.d(req.q, v) < bound for newer, v in g.logs[u] if newer > version):
            return "near_tail"
    if any(g.elig_v[u] != ver for u, ver in t.elig_v.items()):
        return "eligibility"
    return "admit"


def fixture():
    g = Graph([(x,) for x in [4, 1, 2, 3] + list(range(4, 4096))])
    g.layers[0][0] = [1, 2, 3]
    return g


def scenarios():
    rows = []

    def test(name, mutate, expected, same, req=Request((0,), 2, 2), new_req=None,
             setup=None):
        g = fixture()
        if setup:
            setup(g)
        t = record(g, req)
        assert fresh(g, req) == (t.e0, t.answer), name
        mutate(g)
        check_req = new_req or req
        decisions = tuple(decision(p, g, t, check_req) for p in POLICIES)
        e0, current = fresh(g, check_req)
        assert phase1(g, check_req.q)[0] == e0, name
        assert decisions == expected and (t.answer == current) == same, (name, decisions, t.answer, current)
        if "admit" in decisions:
            assert current == t.answer, name
        rows.append(dict(case=name, flat=decisions[0], tiered=decisions[1],
                         beam=decisions[2], recorded=t.answer, fresh=current,
                         answer_equal=same, base_n=4096, final_n=len(g.points)))

    def tail_at(u, x):
        return lambda g: g.tail(u, g.insert((x,), []))

    test("unchanged", lambda g: None, ("admit", "admit", "admit"), True)
    test("upper_change_same_entry", lambda g: g.rewrite(2, 0, [g.insert((90,), [])]),
         ("all_version", "admit", "admit"), True)
    test("upper_change_new_entry", lambda g: g.rewrite(2, 0, [g.insert((0,), [])]),
         ("all_version", "entry", "entry"), False)
    test("equal_bound_tail", tail_at(1, 2), ("all_version", "base_version", "admit"), True)
    test("far_tail", tail_at(1, 9), ("all_version", "base_version", "admit"), True)
    test("near_tail", tail_at(1, 0), ("all_version", "base_version", "near_tail"), False)
    test("unfilled_pre_scan", tail_at(0, 9), ("all_version", "base_version", "unfilled"), True)
    test("rewrite_removes_winner", lambda g: g.rewrite(0, 0, [2, 3]),
         ("all_version", "base_version", "rewrite"), False)
    test("deleted_winner", lambda g: g.toggle_deleted(1),
         ("unsupported", "unsupported", "eligibility"), False)
    test("delete_unseen", lambda g: g.toggle_deleted(900),
         ("unsupported", "unsupported", "admit"), True)
    test("restore_ineligible_entry", lambda g: g.toggle_deleted(0),
         ("unsupported", "unsupported", "eligibility"), False, Request((4,), 1, 2),
         setup=lambda g: g.toggle_deleted(0))
    test("evaluated_loser_deleted", lambda g: g.toggle_deleted(3),
         ("unsupported", "unsupported", "eligibility"), True)
    def far_rewrite(g):
        new = g.insert((50,), [0])
        g.rewrite(0, 0, [2, 3, new])
    test("far_vector_rewrite_changes_old_ids", far_rewrite,
         ("all_version", "base_version", "rewrite"), False)
    test("metadata_flip", lambda g: g.change_attr(1),
         ("unsupported", "unsupported", "eligibility"), False, Request((0,), 2, 2, 5))
    test("predicate_key_change", lambda g: None, ("key", "key", "key"), False,
         new_req=Request((0,), 2, 2, 2))
    test("changed_budget_key", lambda g: None, ("key", "key", "key"), True,
         new_req=Request((0,), 2, 3))
    test("filtered_bridge", lambda g: g.change_attr(1000),
         ("unsupported", "unsupported", "admit"), True, Request((0,), 1, 1, 2),
         setup=lambda g: (g.layers[0].update({0: [3], 3: [1]}), g.toggle_deleted(0)))
    assert rows[-1]["fresh"] == ((1, 1),)
    return rows


def random_graph(rng):
    n = 4096
    g = Graph([tuple(rng.randrange(256) for _ in range(4)) for _ in range(n)])
    for level, stride in enumerate((1, 16, 256)):
        for u in range(0, n, stride):
            choices = [(u + stride) % n, (u - stride) % n]
            choices += [stride * rng.randrange(n // stride) for _ in range(6)]
            g.layers[level][u] = list(dict.fromkeys(v for v in choices if v != u))
    return g


def fuzz(epochs, mixed):
    rng = random.Random(SEED + int(mixed))
    g = random_graph(rng)
    pending = []
    rows = []
    for epoch in range(epochs):
        for threshold in ((10, 5, 2) if mixed else (10, 10, 10)):
            req = Request(tuple(rng.randrange(256) for _ in range(4)), 5,
                          rng.choice((3, 12, 24)), threshold)
            t = record(g, req)
            assert (t.e0, t.answer) == fresh(g, req)
            pending.append(t)
        pending = pending[-12:]
        # Use both targeted and uniform mutations, and retain traces across edits.
        target = rng.choice(pending)
        if epoch % 2:
            u = rng.choice(list(target.scans))
        else:
            u = rng.randrange(len(g.points))
        actions = ["tail", "rewrite", "upper", "none"]
        if mixed:
            actions.extend(["attr", "soft_delete"])
        action = rng.choice(actions)
        if action in ("tail", "rewrite"):
            v = g.insert(tuple(rng.randrange(256) for _ in range(4)), [u])
            if action == "tail":
                g.tail(u, v)
            else:
                g.rewrite(0, u, [v] + g.layers[0].get(u, [])[:4])
        elif action == "attr":
            g.change_attr(u)
        elif action == "soft_delete":
            g.toggle_deleted(u)
        elif action == "upper":
            hub = rng.choice(list(g.layers[1]))
            neighbors = list(reversed(g.layers[1][hub]))
            g.rewrite(1, hub, neighbors)
        for i, t in enumerate(pending):
            e0, actual = fresh(g, t.req)
            assert phase1(g, t.req.q)[0] == e0
            for policy in POLICIES:
                result = decision(policy, g, t, t.req)
                same = t.answer == actual
                rows.append(dict(regime="mixed" if mixed else "append_only",
                                 epoch=epoch, trace_slot=i, action=action, node=u,
                                 select=t.req.select, policy=policy, decision=result,
                                 answer_equal=int(same), base_n=4096, final_n=len(g.points)))
                assert result != "admit" or same, (epoch, t.req, actual, t.answer)
    return rows


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    args.out.mkdir(exist_ok=True, parents=True)
    cases = scenarios()
    appends = fuzz(args.epochs, False)
    mixed = fuzz(args.epochs, True)
    rows = appends + mixed
    save_csv(args.out / "cases.csv", cases)
    save_csv(args.out / "fuzz.csv", rows)
    summary = dict(append_only_seed=SEED, mixed_seed=SEED + 1,
                   epochs_per_regime=args.epochs, scripted_cases=len(cases),
                   recorded_requests=args.epochs * 6, fuzz_policy_checks=len(rows),
                   model_admissions={p: sum(r["decision"] == "admit" and r["policy"] == p
                                            for r in rows) for p in POLICIES},
                   model_false_admissions=sum(r["decision"] == "admit" and not r["answer_equal"]
                                              for r in rows),
                   base_n=4096, append_only_final_n=appends[-1]["final_n"],
                   mixed_final_n=mixed[-1]["final_n"],
                   script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
