"""Archive exhaustive E12 references independently of timed service outputs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np


def digest(path):
    with path.open("rb") as file:
        result = hashlib.sha256()
        for block in iter(lambda: file.read(4 << 20), b""):
            result.update(block)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    args = parser.parse_args()
    session = args.session.resolve()
    source = session / "work/r3_exact"
    results = session / "outputs/RankingContracts_R3/results"
    dest = results / "E12/exhaustive_reference"
    dest.mkdir(exist_ok=True, parents=True)
    code = Path(__file__).resolve().with_name("exact_top10.py")
    git = subprocess.check_output(
        ["git", "-C", str(code.parent), "log", "-1", "--format=%H", "--", code.name], text=True
    ).strip()
    prior = session / "outputs/service/service.py"
    with (results / "input_audit.csv").open(encoding="utf-8-sig", newline="") as f:
        files = {Path(r["path"]).name: r for r in csv.DictReader(f) if r["artifact"] == "source prefix"}
    inputs = {}
    for name in ("base.fbin", "queries.fbin"):
        path = Path(files[name]["path"])
        actual = digest(path)
        assert actual == files[name]["expected"]
        inputs[str(path)] = actual
    emitted = []
    commands = []
    query_file = Path(files["queries.fbin"]["path"])
    query_bytes = np.memmap(query_file, mode="r", dtype="u1", offset=8,
                            shape=((query_file.stat().st_size - 8) // 800, 800))
    sort_order = sorted(range(len(query_bytes)), key=lambda i: hashlib.sha256(str(i).encode()).digest())
    seen = {query_bytes[i].tobytes() for i in sort_order[:2304]}
    expected_rows = []
    for row in sort_order[2304:]:
        value = query_bytes[row].tobytes()
        if value not in seen:
            seen.add(value)
            expected_rows.append(row)
            if len(expected_rows) == 4096:
                break
    for scale in (100000, 1000000):
        cmd = [args.python, "-B", code, "--phase", "service", "--base", files["base.fbin"]["path"],
               "--queries", files["queries.fbin"]["path"], "--prior-service", prior, "--scale",
               str(scale), "--out", source]
        commands.append(subprocess.list2cmdline([str(x) for x in cmd]))
        for update in (16, 64, 256):
            stem = f"service_{scale}_u{update}"
            metadata = json.loads((source / f"{stem}.json").read_text())
            assert metadata["implementation_sha256"] == digest(code)
            with np.load(source / f"{stem}.npz", allow_pickle=False) as archive:
                assert np.array_equal(archive["query_ids"], expected_rows)
                ref = archive["top10"]
                assert ref.shape == (16, 4096, 10)
                assert np.all(ref >= 0)
                for epoch, ids in enumerate(ref):
                    assert np.all(ids < scale + epoch * update)
                    assert np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0)
            for ext in ("npz", "json"):
                file = source / f"{stem}.{ext}"
                target = dest / file.name
                shutil.copyfile(file, target)
                assert digest(file) == digest(target)
            emitted.append((scale, update, *ref.shape, digest(dest / f"{stem}.npz")))
    with (dest / "references.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(("scale", "append_per_txn", "epochs", "service_queries", "k", "npz_sha256"))
        writer.writerows(emitted)
    (dest / "cmd.txt").write_text("source commit " + git + "\n" + "\n".join(commands) + "\n", encoding="utf8")
    (dest / "provenance.json").write_text(json.dumps(dict(inputs=inputs, partition_source_sha256=digest(prior),
        implementation_sha256=digest(code), git=git, executable=str(args.python),
        executable_sha256=digest(args.python), purpose="offline reference; no service timings"), indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
