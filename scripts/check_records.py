"""Read-only consistency checks on the published R3/R4 summaries. Requires NumPy."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "reporting"))
from aggregate import BASELINES, paired, require


def rows(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def published_hashes():
    manifest = rows("archive_manifest.csv")
    for r in manifest:
        path = ROOT / r["repository_path"]
        data = path.read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha256(data).hexdigest() == r["repository_sha256"], str(path))
    inputs = rows("G0/inputs/input_hashes.csv")
    require(len(inputs) == 36 and all(r["expected_sha256"] == r["measured_sha256"]
                                     and r["status"] == "matched" for r in inputs), "G0 inputs")
    for suffix, count in [("", 49), ("deployed_guards/", 14)]:
        records = rows("G0/header_audit/" + suffix + "header_sha256.csv")
        require(len(records) == count and all(r["audited_sha256"] == r["regenerated_sha256"]
                                               for r in records), "Header seals")
    source = RESULTS / "G0/header_audit/legacy_provenance.json"
    for name, info in json.loads(source.read_text(encoding="utf8"))["generating_sources"].items():
        actual = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha256(actual).hexdigest() == info["git_sha256"], name)
    print(f"{len(manifest)} published records verified. G0 has 36 matched input hashes and 63 header comparisons.")


def service(exp):
    # Within each cell, pair the baseline and target by schedule seed.
    def key(r):
        return tuple(r.get(k, "") for k in
                     ("scale", "append_per_txn", "budget_mib", "alpha", "policy", "guard_capacity"))

    groups = defaultdict(list)
    for r in rows(f"{exp}/schedules.csv"):
        groups[key(r)].append(r)
    for group in groups.values():
        group.sort(key=lambda r: int(r["seed"]))
        require([int(r["seed"]) for r in group] == list(range(20261031, 20261051)), exp)
    filename = "tradeoff" if exp == "E12" else "paired"
    summaries = rows(f"{exp}/{filename}.csv")
    require(len(summaries) == len(groups) and set(groups) == {key(s) for s in summaries}, exp)
    refs = dict(BASELINES)
    if exp in ("E10", "E12", "E13", "E14"):
        refs["footprint"] = ("speedup_vs_footprint", "ci_fp_lo", "ci_fp_hi")
    verified = 0
    for s in summaries:
        k = key(s)
        group = groups[k]
        require({r["status"] for r in group} == {s["status"]}, str(k))
        if s["status"] == "N/A":
            require(int(s["schedules"]) == 0 and bool(s["reason"]), str(k))
            continue
        require(s["status"] == "verified" and int(s["schedules"]) == 20, str(k))
        verified += len(group)
        for metric in ("wall_seconds", "p95_ms", "hit_pct", "writer_wall_pct",
                       "state_total_bytes", "recall10_exact"):
            if s.get(metric):
                np.testing.assert_allclose(np.median([float(r[metric]) for r in group]),
                                           float(s[metric]), rtol=1e-12, err_msg=str(k))
        for policy, columns in refs.items():
            if not s.get(columns[0]):
                continue
            baseline, = [g for j, g in groups.items() if j[:4] == k[:4] and j[4] == policy]
            ratios = [float(a["wall_seconds"]) / float(b["wall_seconds"])
                      for a, b in zip(baseline, group)]
            np.testing.assert_allclose(paired(ratios), [float(s[c]) for c in columns],
                                       rtol=1e-12, err_msg=str(k))
    print(f"{exp} verified {verified} runs across {len(groups)} planned cells.")
    return groups


def ablations(groups):
    records = rows("E18/ablation.csv")
    require(len(records) == 12, "E18 contrasts")
    for r in records:
        cell = ("1000000", r["append_per_txn"], r["budget_mib"], "")
        lhs = groups[cell + (r["reference_policy"], r["reference_capacity"])]
        rhs = groups[cell + (r["target_policy"], r["target_capacity"])]
        times = [float(a["wall_seconds"]) / float(b["wall_seconds"]) for a, b in zip(lhs, rhs)]
        delta = np.median([float(b["hit_pct"]) - float(a["hit_pct"]) for a, b in zip(lhs, rhs)])
        np.testing.assert_allclose((*paired(times), delta),
                                   [float(r[c]) for c in ("speedup", "ci_lo", "ci_hi", "hit_delta_pp")],
                                   rtol=1e-12, err_msg=str(cell))
        if r["append_per_txn"] == "256" and r["contrast"] == "both changes vs sparse Flat":
            print(f"E18 paired median hit-rate difference {delta:+.2f} pp.")


def native_checks():
    for exp in ("E11", "E13"):
        for r in rows(f"{exp}/coverage.csv"):
            if r["coverage_pct"] != "N/A":
                require(int(r["false_adm"]) == 0, str(r))
                np.testing.assert_allclose(float(r["coverage_pct"]), 100 * int(r["admitted"]) / int(r["total"]))
    overlap = [len(set(r["native_labels"].split()) & set(r["exact_labels"].split()))
               for r in rows("E13/recall_per_query.csv")]
    recall, = rows("E13/recall.csv")
    require(len(overlap) == 2048 and sum(overlap) == int(recall["total_overlap"]) == 17661, "10M recall")
    checks = rows("E15/conformance.csv")
    require(len(checks) == 108 and all(int(r["violations"]) == 0 for r in checks), "E15 checks")
    queries = rows("E20/query_checks.csv")
    for s in rows("E20/replay.csv"):
        group = [q for q in queries if q["condition"] == s["condition"]]
        require(len(group) == int(s["queries"]) == 2048, s["condition"])
        for name in ("events_compared", "tie_events", "operational_mismatches", "p4_path_mismatches"):
            require(sum(int(q[name]) for q in group) == int(s[name]), name)
        require(sum(int(q["literal_terminal_pop_gap"]) for q in group) ==
                int(s["literal_terminal_pop_gaps"]) == int(s["mismatches"]), s["condition"])
    print(f"E13 native 10M Recall@10 {sum(overlap)/(10*len(overlap)):.5f}. E15 and E20 records agree.")


if __name__ == "__main__":
    published_hashes()
    native_checks()
    for experiment in ("E10", "E12", "E13", "E14", "E16", "E17", "E18", "E19"):
        schedules = service(experiment)
        if experiment == "E18":
            ablations(schedules)
