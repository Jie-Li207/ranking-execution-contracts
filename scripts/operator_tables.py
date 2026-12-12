"""Rebuild Tables II–IV and S1 summaries directly from the archived operator records."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import numpy as np

ARCHIVE_SHA256 = "c003c03940626a03e8d8f9e8b6dfb3d6ba25fd67354ef3934f2be1ca88ea50e3"


def transfer(read, archive):
    changes = []
    for mode in ["text", "multimodal"]:
        q = read(f"results/rev3/superglobal_{mode}_test_queries.json")
        before = {r["qi"] for r in q if r["gold"] in r["initial"][:5]}
        after = {r["qi"] for r in q if r["gold"] in r["full"][:5]}
        changes.append(dict(mode=mode, n=len(q), lost=len(before-after), gained=len(after-before),
                            delta_pp=100*(len(after)-len(before))/len(q)))
    clean = read("results/rev4/image_quality_audit.json")["clean_metrics"]
    crossed = {r["representation"]: next(x["delta_pp"] for x in r["reranking"] if x["operator"] == "SG0")
               for r in read("rev10/factorial_summary.json")}
    checks = [{k: r[k] for k in ("mode", "M", "final_beta_values", "final_beta_outputs_equal")}
              | {"identity_top20_changes": r["identity_comparison"]["ordered_changes"]}
              for r in read("rev7/neutralization_checks.json")]
    diffusion = []
    for row in read("results/rev3/common_rank_depth.json"):
        dataset = row["dataset"]
        with np.load(io.BytesIO(archive.read(f"visual/{dataset}.npz")), allow_pickle=False) as data:
            a, b = data["full"], data["partition"]
            diffusion.append(dict(dataset=dataset, queries=len(a), full_map_pct=100*row["joint_full"]["1000"],
                                  split_map_pct=100*row["joint_partition"]["1000"],
                                  gallery_map_pct=100*row["gallery_only"]["1000"],
                                  top1_changes=int((a[:, 0] != b[:, 0]).sum()),
                                  set10_changes=sum(set(x[:10]) != set(y[:10]) for x, y in zip(a, b))))
    latency = []
    scale = read("timing/scale_132460_timings.json")
    for backend in ["direct", "blas"]:
        for plan in ["eager_batch_native", "prefix_batch_flat"]:
            ms = [r["ms"] for r in scale if r["backend"] == backend and r["B"] == 5 and r["plan"] == plan]
            assert len(ms) == 64 * 3
            latency.append(dict(dataset="WikiDiverse", backend=backend, plan=plan, median_ms=median(ms)))
    for ds in ["WikiMEL", "RichpediaMEL"]:
        timings = read(f"repeat_20261029/native_strict/{ds}/timings.json")
        for plan in ["native_eager", "compiled_prefix"]:
            ms = [r["ms"] for r in timings if r["primary"] and r["plan"] == plan]
            assert len(ms) == 128 * 3
            latency.append(dict(dataset=ds, backend="native", plan=plan, median_ms=median(ms)))
    return dict(superglobal=changes, clean=clean, SG0_delta_pp=crossed,
                beta_checks=checks, diffusion=diffusion, latency=latency)


def cohorts(read):
    joined = {r["lambda"]: r["joined_type_changes"] for r in read("rev7/consumer_summary.json")["rows"]}
    rows = read("rev7/cohort_controls_summary.json")["rows"]
    result = []
    for lam, count in joined.items():
        pair = {r["batch"]: r for r in rows
                if r["lambda"] == lam and not r["reverse"] and r["seed"] is None}
        split = pair[64]
        result.append(dict(threshold=lam, full_R5_pct=100*pair[1024]["R5"], split_R5_pct=100*split["R5"],
                           top1_changes=split["top1_changes"], top10_set_changes=split["top10_set_changes"],
                           joined_type_changes=count))
    return result


def objectives(read, archive):
    stats = read("statistics/objective_statistics.json")
    rows = []
    for ds, n in [("WikiMEL", 5169), ("RichpediaMEL", 3562)]:
        for budget in [5, 10]:
            row = next(r for r in stats if r["run"] == f"{ds}_author3_t0.6_nall" and r["B"] == budget)
            assert row["n_exact"] == n
            for metric in ["root_hit", "opt_hit"]:
                rows.append(dict(dataset=ds, B=budget, method=metric, n=n, recall_pct=100*row[metric]["mean"],
                                 exclusion_pct=100*row["strict_first_exclusion"]["mean"]
                                 if metric == "opt_hit" and budget == 5 else None))
        for suffix in ["query_results", "joint_query_results"]:
            grouped = {}
            with archive.open(f"controls/{ds}_{suffix}.csv") as f:
                for r in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")):
                    if (r["partition"] != "evaluate" or r.get("K", "10") != "10" or
                        (r["method"], r["param"]) not in {("attenuated", ""), ("clipped", ""),
                                                        ("pagerank", "0.85"), ("joint_calibrated", "1")}):
                        continue
                    counts = grouped.setdefault((r["method"], int(r["B"])), [0, 0, 0])
                    counts[0] += 1
                    counts[1] += r["hit"] == "True"
                    counts[2] += r["strict"] == "True"
            for (method, budget), (total, hits, excluded) in grouped.items():
                assert total == n
                rows.append(dict(dataset=ds, B=budget, method=method, n=n, recall_pct=100*hits/n,
                                 exclusion_pct=100*excluded/n if budget == 5 and method != "pagerank" else None))
    slices = [r for r in read("statistics/confirmatory_slices.json") if r["run"] == "WikiMEL_author3_t0.6_nall"
              and r["B"] == 5 and r["slice"] in {"no_train_dev_image_overlap", "gold_QID_unseen_train"}]
    fast = {r["run"]: 100*r["opt_minus_root_hit"]["mean"] for r in stats
            if r["B"] == 5 and r["run"].startswith("wikidiverse_fast128_s")}
    assert len(rows) == 24 and len(slices) == 2 and len(fast) == 3
    return dict(objectives=rows, slices=slices, fast128_B5_delta_pp=fast)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="retrieval-contracts-operator-results.zip")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "evidence/operator")
    args = parser.parse_args()
    h = hashlib.sha256()
    with args.archive.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    if h.hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Unexpected operator archive SHA-256")
    with ZipFile(args.archive) as archive:
        def read(name):
            return json.loads(archive.read(name))
        reports = {"transfer": transfer(read, archive), "cohorts": cohorts(read),
                   "objectives": objectives(read, archive), "figure1_certificate": read("figures/figure1_certificate.json")}
    args.out.mkdir(exist_ok=True, parents=True)
    for name, values in reports.items():
        (args.out / f"{name}.json").write_bytes((json.dumps(values, indent=2, ensure_ascii=False)+"\n").encode())
        print(f"Exported {name}.json")


if __name__ == "__main__":
    main()
