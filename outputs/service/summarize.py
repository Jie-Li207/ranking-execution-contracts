"""Aggregate paired schedules, preserving the two baselines and request-level evidence."""
import csv
import json
from collections import defaultdict

import numpy as np


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, verified, out):
    audit = {r["label"]: r for r in verified}
    blocks = defaultdict(dict)
    schedule_rows = []
    for row in rows:
        c = row["config"]
        group = blocks[(row["scale"], c["name"])]
        key = (row["seed"], row["policy"])
        if key in group:
            raise ValueError("Duplicate schedule")
        group[key] = row
        a = audit[row["label"]]
        unit = 100.0 / a["requests"]
        schedule_rows.append(dict(scale=row["scale"],regime=c["name"],policy=row["policy"],
            readers=c["clients"],schedule=row["seed"],wall_s=row["wall_seconds"],
            qps=row["throughput"],p50_ms=row["p50_ms"],p95_ms=row["p95_ms"],p99_ms=row["p99_ms"],
            hit_pct=row["hits"]*unit,id_drift_pct=a["wrong_ids"]*unit,
            distance_err_pct=a["wrong_distance_bits"]*unit,join_err_pct=a["wrong_join_values"]*unit,
            joined_row_err_pct=a["wrong_join_rows"]*unit,
            aux_mib=row["peak_auxiliary_payload_bytes"]/2**20,measurement_class=row["measurement_class"]))
    save(out / "schedules.csv", schedule_rows)
    stats = []
    for (scale, name), by in blocks.items():
        seeds = sorted({s for s, _ in by})
        policies = sorted({p for _, p in by})
        kind = next(iter(by.values()))["measurement_class"]
        expected_n = 20 if kind in ("server_candidate","wsl_paired_20") else 1
        if seeds != list(range(20261031, 20261031+expected_n)) or len(by) != len(seeds)*len(policies):
            raise ValueError("Incomplete paired block")
        for s in seeds:
            with np.load(out / (by[s,"none"]["label"]+".npz")) as f:
                original = f["trace"]
            for p in policies:
                with np.load(out / (by[s,p]["label"]+".npz")) as f:
                    if not np.array_equal(original,f["trace"]):
                        raise ValueError("Unpaired trace")
        for policy in policies:
            durations = [by[s,policy]["wall_seconds"] for s in seeds]
            result = dict(scale=scale,regime=name,policy=policy,schedules=len(seeds),measurement_class=kind)
            for field in ("wall_seconds","throughput","p50_ms","p95_ms","p99_ms"):
                series = [by[s,policy][field] for s in seeds]
                for q, tag in ((.25,"q25"),(.5,"median"),(.75,"q75"),(.95,"p95"),(.99,"p99")):
                    result[f"{field}_{tag}"] = float(np.quantile(series,q))
            for baseline in ("none","global"):
                ratio = np.array([by[s,baseline]["wall_seconds"] for s in seeds]) / durations
                result[f"paired_vs_{baseline}"] = float(np.median(ratio))
                lo, hi = "", ""
                if len(seeds) == 20:
                    rng = np.random.default_rng(20261030)
                    bootstrap = np.median(ratio[rng.integers(0,len(seeds),(2000,len(seeds)))],axis=1)
                    lo, hi = np.quantile(bootstrap,[.025,.975])
                result[f"ci95_lo_{baseline}"], result[f"ci95_hi_{baseline}"] = lo, hi
            stats.append(result)
    save(out / "paired.csv",stats)
