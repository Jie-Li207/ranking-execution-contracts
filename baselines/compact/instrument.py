"""Build E11 recorder from the pinned native generator; only observe native pushes."""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def edit(path, old, new):
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError((path, old))
    path.write_text(text.replace(old, new))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("old_native", type=Path)
    parser.add_argument("upstream_headers", type=Path)
    parser.add_argument("build", type=Path)
    args = parser.parse_args()
    dest = args.build / "observed/hnswlib"
    subprocess.run([sys.executable, args.old_native / "instrument.py", args.upstream_headers, dest], check=True)
    native = args.build / "native"
    native.mkdir(exist_ok=True)
    for name in ("native_common.hpp", "guards.hpp", "metric.hpp"):
        shutil.copyfile(args.old_native / name, native / name)
    push = "                        candidate_set.emplace(-dist, candidate_id);"
    edit(dest / "hnswalg.h", push, push + "\n                        if (audit && audit->trace) audit->trace->pushed.push_back(candidate_id);")
    g = native / "guards.hpp"
    edit(g, "all, evaluated;", "all, evaluated, pushed;")
    edit(g, "flat, eligibility;", "flat, eligibility, admitted_eligibility;")
    edit(g, "e0=node; evaluated.push_back(node);", "e0=node; evaluated.push_back(node); pushed.push_back(node);")
    edit(g, "pack(c.evaluated,eligibility,c.eligibility);", "pack(c.evaluated,eligibility,c.eligibility); pack(c.pushed,eligibility,c.admitted_eligibility);")


if __name__ == "__main__":
    main()
