"""Table VIII 100k bfloat16 coverage against the E11 FP16 runs. Emit a CSV on stdout."""
import csv
import sys

from scripts.table_viii import NQ, ROOT, experiment, false_admissions, read_queries


ENGINES = {"SIFT": "hnswlib-SIFT", "T2I": "hnswlib"}
SEEDS = (20261030, 20261031, 20261032)
AMOUNTS = (16, 256, 1024, 4096)


def grid():
    for ds in ENGINES:
        for seed in SEEDS:
            for amount in AMOUNTS:
                yield (f"out_{ds}_{seed}_{amount}", ds, 100000, seed, "append", amount, 1)


def summarize(base):
    with (ROOT / "results/E11/coverage.csv").open(newline="") as f:
        baseline = {(r["engine"], int(r["seed"]), int(r["amount"]), r["variant"]): r
                    for r in csv.DictReader(f) if r["scale"] == "100000" and r["mutation"] == "append"}
    for ds, engine in ENGINES.items():
        for amount in AMOUNTS:
            narrow, fp16, bf16 = [], [], []
            errors = 0
            for seed in SEEDS:
                path = base / f"out_{ds}_{seed}_{amount}" / "queries.csv"
                queries = read_queries(path, ("B0", "B1", "B2R"))
                errors += sum(false_admissions(rows) for rows in queries.values())
                # In bf16_check the compact encoder in the B2R slot uses bfloat16.
                b1 = sum(int(r["admit"]) for r in queries["B1"].values())
                bf16.append(sum(int(r["admit"]) for r in queries["B2R"].values()))
                for policy, counts in (("B1", narrow), ("B2R", fp16)):
                    row = baseline[engine, seed, amount, policy]
                    if int(row["total"]) != NQ:
                        raise ValueError(f"invalid E11 baseline for {path}")
                    errors += int(row["false_adm"])
                    counts.append(int(row["admitted"]))
                if b1 != narrow[-1]:
                    raise ValueError(f"narrow counts differ from E11 for {path}")
            result = [ds, 100000, amount, ";".join(map(str, SEEDS))]
            for counts in (narrow, fp16, bf16):
                result.extend((counts, f"{100*sum(counts)/(NQ*len(SEEDS)):.4f}"))
            yield [*result, errors]


if __name__ == "__main__":
    directory = experiment(__doc__, "bf16_check", grid())
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["dataset", "scale", "append_amount", "seeds", "B1_exact_admits_per_seed",
                     "B1_mean_coverage_pct", "FP16_B2R_admits_per_seed", "FP16_mean_coverage_pct",
                     "BF16_admits_per_seed", "BF16_mean_coverage_pct", "total_false_admissions"])
    writer.writerows(summarize(directory))
