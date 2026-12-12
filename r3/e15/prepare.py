"""Recompute seals, query selection, attributes and random delete IDs before E15."""
import array
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

data, base, out = map(Path, sys.argv[1:])
repo = Path(__file__).resolve().parents[2]
def digest(path, limit=None):
    h = hashlib.sha256()
    with path.open("rb") as f:
        remaining = path.stat().st_size if limit is None else limit
        while remaining:
            buf = f.read(min(8 << 20, remaining))
            if not buf:
                raise EOFError(path)
            h.update(buf)
            remaining -= len(buf)
    return h.hexdigest()

def key(i):
    return hashlib.sha256(str(i).encode("ascii")).digest()

seals = {r["file"]: r["sha256"] for r in json.loads((data/"download.json").read_text())}
with (repo/"outputs/results/oracle_check.csv").open() as f:
    for r in csv.DictReader(f):
        if r["dataset"] == "t2i" and r["seed"] == "20261030":
            seals[f"{r['scale']}_20261030.index"] = r["index_sha256"]
found = {}
for name, expected in seals.items():
    actual = digest(data/name)
    assert actual == expected, name
    found[str(data/name)] = actual
assert digest(base, (data/"base.fbin").stat().st_size) == seals["base.fbin"]
assert base.stat().st_size >= 8 + 1010000*800
assert digest(base) == "c067480a72555ce7a6f5eb95ee4955c932a424219324293d5fc76f3861e1913f"
found[str(base)] = digest(base)
ordered = sorted(range(100000), key=key)
with (data/"queries.fbin").open("rb") as q:
    for part, ids in [("dev", ordered[:256]), ("confirm", ordered[256:2304])]:
        idfile, raw = data/f"{part}_ids.txt", data/f"{part}.raw"
        assert list(map(int, idfile.read_text().split())) == ids
        with raw.open("rb") as f:
            for row in ids:
                q.seek(8 + row*800)
                assert f.read(800) == q.read(800)
            assert not f.read(1)
        found[str(raw)] = digest(raw)
        found[str(idfile)] = digest(idfile)
attr = data/"attr.raw"
assert attr.read_bytes() == bytes(int.from_bytes(key(i), "big") % 10 for i in range(attr.stat().st_size))
found[str(attr)] = digest(attr)
for n in (100000, 1000000):
    p = data/f"del{n}.raw"
    assert array.array("I",random.Random(20261030).sample(range(n),n//100)).tobytes() == p.read_bytes()
    found[str(p)] = digest(p)
assert len(found) == 12
out.mkdir(exist_ok=True, parents=True)
(out/"input_sha256.json").write_text(json.dumps(found, indent=2)+"\n")
