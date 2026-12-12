"""Native Table VIII harness and IEEE FP16 lower-endpoint regression test."""
import argparse
import csv
import io
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
COMPACT = ROOT / "r3/compact"
NQ = 2048


def build(work, upstream, source, sift=False):
    """Compile an unmodified hnswlib oracle and a separate instrumented binary."""
    if not (work / "observed").exists():
        subprocess.run([sys.executable, COMPACT / "instrument.py", ROOT / "outputs/native",
                        upstream / "hnswlib", work], check=True)
    binaries = []
    for observed in (False, True):
        flags = ["-std=c++17", "-O3", "-march=native", "-pthread", "-I", work / "native"]
        if sift:
            flags.append("-DSIFT")
        if observed:
            flags.append("-DOBSERVE")
        headers = work / "observed" if observed else upstream
        name = ("sift" if sift else "t2i") + ("_observer" if observed else "_oracle")
        binary = work / name
        subprocess.run(["g++", *flags, "-I", headers, source, "-o", binary], check=True)
        binaries.append(binary)
    return binaries


def regression(upstream):
    """Replay the deterministic development fixture without benchmark files."""
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        original, observer = build(work, upstream, COMPACT / "witness.cpp")
        index = work / "development.index"
        subprocess.run([original, index, "build", "0"], check=True)
        native = subprocess.run([original, index, "native", "3"], capture_output=True,
                                text=True, check=True)
        replay = subprocess.run([observer, index, "native", "3"], capture_output=True,
                                text=True, check=True)
        if native.stdout != replay.stdout:
            raise ValueError("instrumentation changed the native answer")
        top = [(r["state"], r["id"]) for r in csv.DictReader(io.StringIO(native.stdout))
               if r["rank"] == "0"]
        if top != [("before", "26"), ("after", "1024")]:
            raise ValueError(f"unexpected rank-one change: {top}")
        expected = ("B1=0 B2=1 B2R=0 answer_equal=0", "changed_read source=67",
                    "tau=0.875320076942 floor=0.875 append_distance=0.875150024891")
        if not all(token in replay.stderr for token in expected):
            raise ValueError(replay.stderr)
        print(replay.stderr.strip())
        print("PASS: literal FP16 admitted the stale result, upper-bin FP16 rejected it.")


def experiment(description, source_dir, cases):
    """Run the full grid or reuse local CSV files for aggregation only."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--hnswlib", type=Path, help="unpacked hnswlib 0.8.0 root")
    parser.add_argument("--inputs", type=Path, help="prepared E11 data/ and sift/ parent")
    parser.add_argument("--out", type=Path, help="new directory for raw CSVs")
    parser.add_argument("--summarize", type=Path, help="reuse raw CSVs under this directory")
    args = parser.parse_args()
    if args.summarize:
        if args.hnswlib or args.inputs or args.out:
            parser.error("--summarize is a separate mode")
        return args.summarize
    if not (args.hnswlib and args.inputs and args.out):
        parser.error("provide --hnswlib, --inputs and --out, or --summarize")
    args.out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        binaries = {}
        for name, dataset, n, seed, mutation, amount, schedules in cases:
            if dataset not in binaries:
                binaries[dataset] = build(Path(tmp), args.hnswlib, ROOT / source_dir / "coverage.cpp",
                                          sift=dataset == "SIFT")
            data = args.inputs / ("sift" if dataset == "SIFT" else "data")
            dest = args.out / name
            argv = [data / f"{n}_{seed}.index", data / "base.fbin", data / "confirm.raw",
                    data / "attr.raw", data / f"del{n}.raw", str(n), str(seed), mutation,
                    str(amount), str(NQ), str(schedules), dest]
            for binary in binaries[dataset]:
                subprocess.run([binary, *argv], check=True)
            (dest / "oracle.bin").unlink()
    return args.out


def read_queries(path, variants):
    queries = {v: {} for v in variants}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            by_id = queries[row["variant"]]
            q = int(row["query_ordinal"])
            if q in by_id or q < 0 or q >= NQ:
                raise ValueError(f"invalid or duplicate query in {path}")
            if any(row[k] not in ("0", "1") for k in ("admit", "answer_equal")):
                raise ValueError(f"invalid decision in {path} at query {q}")
            by_id[q] = row
    if any(len(by_id) != NQ for by_id in queries.values()):
        raise ValueError(f"incomplete grid in {path}")
    return queries


def false_admissions(rows):
    return sum(row["admit"] == "1" and row["answer_equal"] == "0" for row in rows.values())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=regression.__doc__)
    cli.add_argument("--hnswlib", required=True, type=Path, help="unpacked hnswlib 0.8.0 root")
    regression(cli.parse_args().hnswlib)
