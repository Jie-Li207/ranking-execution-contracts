"""Table VIII T2I deletion, append and filter experiments. Emit a CSV on stdout."""
import csv
from statistics import median
import sys

from scripts.table_viii import NQ, experiment, false_admissions, read_queries


VARIANTS = ("B0", "B1", "B2R", "B2R_BIT", "B2R_BF16")


def grid():
    for n in (100000, 1000000):
        for amount in (1, 10):
            yield (f"out_T2I_{n}_del_{amount}", "T2I", n, 20261030, "soft_delete_permille", amount, 20)
    for amount in (256, 1024, 4096):
        yield (f"out_T2I_1000000_append_{amount}", "T2I", 1000000, 20261030, "append", amount, 5)
    for amount in (50, 20):
        yield (f"out_T2I_1000000_filter_{amount}", "T2I", 1000000, 20261030, "filter_append1024_pct", amount, 5)


def summarize(path, schedules):
    queries = read_queries(path / "queries.csv", VARIANTS)
    for q in range(NQ):
        if queries["B2R"][q]["admit"] != queries["B2R_BIT"][q]["admit"]:
            raise ValueError(f"log and bitmap disagree for {path.name} query {q}")
    times = {v: [{} for _ in range(NQ)] for v in VARIANTS}
    with (path / "timings.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            q, s = int(row["query_ordinal"]), int(row["schedule"])
            if not (0 <= q < NQ and 1 <= s <= schedules):
                raise ValueError(f"invalid timing ordinal in {path}")
            by_schedule = times[row["variant"]][q]
            if s in by_schedule:
                raise ValueError(f"duplicate timing in {path}")
            by_schedule[s] = int(row["ns"])
    for variant, rows in queries.items():
        admitted = sum(int(r["admit"]) for r in rows.values())
        cert = median(int(r["cert_bytes"]) for r in rows.values())
        shared, = {int(r["shared_bytes"]) for r in rows.values()}
        samples = times[variant]
        if any(len(t) != schedules for t in samples):
            raise ValueError(f"incomplete schedules in {path}")
        qmed = median(median(t.values()) / 1000 for t in samples)
        pooled = median(ns / 1000 for t in samples for ns in t.values())
        yield ["exp_1m_bitset", path.name, variant, admitted, NQ, f"{100*admitted/NQ:.4f}",
               false_admissions(rows), cert, shared, f"{shared/2**20:.4f}", f"{qmed:.2f}", f"{pooled:.2f}"]


if __name__ == "__main__":
    base = experiment(__doc__, "exp_1m_bitset", grid())
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["source_group", "condition", "variant", "admitted_queries", "total_queries",
                     "coverage_pct", "false_admissions", "median_cert_bytes", "shared_state_bytes",
                     "shared_state_mib", "validation_median_qmed_us", "validation_median_all_us"])
    for name, *_, schedules in sorted(grid()):
        writer.writerows(summarize(base / name, schedules))
