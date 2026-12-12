"""Ship the exact native responses and SQLite revision states used to verify formal service trials."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(4 << 20), b""):
            h.update(data)
    return h.hexdigest()


def archive_oracles(session, bundle):
    results = bundle / "results"
    source_dir = session / "work/r3_service_oracles"
    native_inputs = {}
    commands = []
    records = []
    references = {}
    for experiment in ("E10", "E12", "E14", "E13"):
        directory = "service_runs" if experiment == "E13" else "runs"
        for completed in sorted((results / experiment / directory).glob("*/completed.json")):
            root = completed.parent
            plan = json.loads((root / "provenance.json").read_text(encoding="utf8"))
            completion = json.loads(completed.read_text(encoding="utf8"))
            commands.append((root / "cmd.txt").read_text(encoding="utf8"))
            native_inputs[root.relative_to(bundle).as_posix()] = {
                "input_files": plan["inputs"], "native_binaries": plan["native"],
                "reference_code_sha256": next(v for k, v in plan["sources"].items() if k.endswith("/verify.py")),
                "service_query_order_file_sha256": digest(root / "query_ids.npy"),
                "completed_receipts_sha256": digest(completed),
            }
            per_update = {}
            for name, expected in completion["receipts"].items():
                receipt = root / "raw" / name
                data = receipt.read_bytes()
                if hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError(f"Changed trial receipt {receipt}")
                row = json.loads(data)
                key = int(row["config"]["update"])
                sha, trials = per_update.get(key, (row["oracle_sha256"], 0))
                if sha != row["oracle_sha256"]:
                    raise ValueError(f"Different reference for {root}, update {key}")
                per_update[key] = (sha, trials + 1)
            for update, (sha, trials) in sorted(per_update.items()):
                references[sha] = None
                records.append((experiment, int(root.name), update, trials, sha, root.relative_to(bundle).as_posix()))
    if not records:
        return
    dest = results / "service_references"
    dest.mkdir(exist_ok=True)
    available = {}
    for meta in source_dir.glob("native_*.json"):
        row = json.loads(meta.read_text(encoding="utf8"))
        available[row["sha256"]] = meta
    for sha in references:
        meta = available[sha]
        source = meta.with_suffix(".npz")
        target = dest / source.name
        if not target.exists():
            temp = target.with_suffix(".partial")
            shutil.copyfile(source, temp)
            if digest(temp) != sha:
                raise ValueError(f"Source reference hash differs: {source}")
            temp.replace(target)
        elif digest(target) != sha:
            raise ValueError(f"Archived reference hash differs: {target}")
        shutil.copyfile(meta, dest / meta.name)
        references[sha] = target.name
    with (dest / "index.csv").open("w", newline="", encoding="utf8") as file:
        writer = csv.writer(file)
        writer.writerow(("experiment", "scale", "append_per_txn", "policy_trials", "oracle_sha256", "run", "oracle_npz"))
        writer.writerows((*row, references[row[4]]) for row in records)
    (dest / "cmd.txt").write_text("\n".join(commands), encoding="utf8")
    (dest / "provenance.json").write_text(json.dumps(native_inputs, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("session", type=Path)
    args = parser.parse_args()
    session = args.session.resolve()
    archive_oracles(session, session / "outputs/RankingContracts_R3")
