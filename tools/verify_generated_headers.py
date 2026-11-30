"""Run the frozen header auditor on generated and historical source trees."""
import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CHECK_SHA = "f1abb49e97a8780994bfd4224f07ca5120e386b69b6a2abb38e0e336c1f34ec1"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assignments(values):
    pairs = {}
    for value in values:
        name, sep, location = value.partition("=")
        if not sep or not re.fullmatch(r"[a-z][a-z0-9_]*", name) or name in pairs:
            raise ValueError(f"Invalid variant argument: {name}")
        pairs[name] = Path(location).resolve()
    return pairs


def audit(args):
    checker = ROOT / "tools/header_diff_check.py"
    if digest(checker) != CHECK_SHA:
        raise ValueError("Frozen header auditor digest mismatch")
    service = ROOT / "baselines/service/instrument.py"
    specs = next(ast.literal_eval(s.value) for s in ast.parse(service.read_text()).body
                 if isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Name)
                 and s.targets[0].id == "manifest")
    actual = assignments(args.variant)
    regenerated = assignments(args.regenerated)
    if not set(regenerated) <= set(actual):
        raise ValueError("Regeneration specified for an unknown variant")
    for filename, sealed in specs.items():
        if digest(args.upstream / filename) != sealed:
            raise ValueError(f"Upstream seal mismatch: {filename}")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    records, commands = [], []
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        (scratch / "original").mkdir()
        shutil.copyfile(args.upstream / "hnswalg.h", scratch / "original/hnswalg.h")
        for name, tree in actual.items():
            (scratch / name).mkdir()
            for filename, sealed in sorted(specs.items()):
                target = tree / filename
                sha = digest(target)
                if filename != "hnswalg.h" and sha != sealed:
                    raise ValueError(f"Unexpected instrumented header change in {name}/{filename}")
                again = digest(regenerated[name] / filename) if name in regenerated else ""
                if again and sha != again:
                    raise ValueError(f"Regeneration mismatch in {name}/{filename}")
                records.append([name, filename, sealed, sha, again, target.stat().st_size])
            shutil.copyfile(tree / "hnswalg.h", scratch / name / "hnswalg.h")
            cmd = [sys.executable, "-I", checker, "original/hnswalg.h", f"{name}/hnswalg.h",
                   out / f"{name}.md"]
            proc = subprocess.run(cmd, cwd=scratch, text=True, capture_output=True)
            commands.append({"variant": name, "exit": proc.returncode,
                             "stdout": proc.stdout.strip(), "stderr": proc.stderr.strip()})
            (out / "checker_runs.json").write_text(json.dumps(commands, indent=2) + "\n")
            if proc.returncode:
                raise SystemExit(f"Header audit stopped at {name}; see preserved diff and witness")
    with (out / "header_sha256.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["variant","header","official_sha256","audited_sha256",
                         "regenerated_sha256","audited_bytes"])
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--variant", action="append", required=True)
    parser.add_argument("--regenerated", action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    audit(parser.parse_args())
