"""Check every downloaded byte in E13's public source prefix and archive its receipts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from acquire_prefix import OLD_HASH, OLD_SIZE, URL


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    base = args.base.resolve()
    receipt = base.with_suffix(".download.json")
    ledger = base.with_suffix(".progress.jsonl")
    expected = json.loads(receipt.read_text())
    assert expected["bytes"] == base.stat().st_size == 8 + 10016384 * 800
    assert expected["rows"] == 10016384 and expected["url"] == URL
    assert expected["existing_prefix"] == OLD_HASH
    spans = {}
    for line in ledger.read_text().splitlines():
        r = json.loads(line)
        if r["start"] in spans:
            assert spans[r["start"]] == r
        spans[r["start"]] = r
    whole = hashlib.sha256()
    with base.open("rb") as f:
        pos = 0
        while pos < OLD_SIZE:
            block = f.read(min(4 << 20, OLD_SIZE - pos))
            assert block
            whole.update(block)
            pos += len(block)
        assert whole.hexdigest() == OLD_HASH
        for start, r in sorted(spans.items()):
            assert pos == start < r["stop"] <= expected["bytes"]
            block = f.read(r["stop"] - start)
            assert len(block) == r["stop"] - start and hashlib.sha256(block).hexdigest() == r["sha256"]
            whole.update(block)
            pos = r["stop"]
        assert pos == expected["bytes"] and not f.read(1)
    assert whole.hexdigest() == expected["sha256"]
    out = args.dest.resolve()
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(receipt, out / "download.json")
    shutil.copyfile(ledger, out / "ranges.jsonl")
    with (out / "prefix.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(("rows", "dimension", "bytes", "source_sha256", "verified_preexisting_bytes", "verified_new_ranges"))
        w.writerow((expected["rows"], 200, pos, whole.hexdigest(), OLD_SIZE, len(spans)))
    here = Path(__file__).resolve()
    commit = subprocess.check_output(["git", "-C", str(here.parent), "rev-parse", "HEAD"], text=True).strip()
    command = ("python -B r3/acquire_prefix.py work/data/base.fbin "
               + str(base) + " 10016384")
    verify = subprocess.list2cmdline(["python", "-B", str(here), str(base), str(out)])
    (out / "cmd.txt").write_text(command+"\n"+command+" --workers 16\n"+verify+"\nGit "+commit+"\n", encoding="utf8")
    (out / "provenance.json").write_text(json.dumps(dict(git=commit, url=URL, original_prefix=OLD_HASH,
        bytes=pos, prefix_sha256=whole.hexdigest(), downloader_sha256=hashlib.sha256(here.with_name("acquire_prefix.py").read_bytes()).hexdigest(),
        verifier_sha256=hashlib.sha256(here.read_bytes()).hexdigest(),
        ledger_sha256=hashlib.sha256(ledger.read_bytes()).hexdigest(), native_snapshot_built_by_this_step=False), indent=2), encoding="utf8")
    print(whole.hexdigest(), len(spans), pos)


if __name__ == "__main__":
    main()
