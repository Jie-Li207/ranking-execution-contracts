"""Acquire a specified contiguous Yandex prefix, checking every requested byte range."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import time
import urllib.request

URL = "https://storage.yandexcloud.net/yandex-research/ann-datasets/T2I/base.1B.fbin"
OLD_HASH = "ea9d07246273aaf1ee255894ccab314e14f6a276fb53b4c697611d003fa3b67b"
OLD_SIZE = 8 + 800 * 1004096
CHUNK = 8 << 20

def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
        return h.hexdigest()

def download(span):
    start, stop = span
    for attempt in range(6):
        try:
            request = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{stop-1}", "Accept-Encoding":"identity"})
            with urllib.request.urlopen(request, timeout=90) as response:
                assert response.status == 206 and response.headers["Content-Range"] == f"bytes {start}-{stop-1}/800000000008"
                data = response.read()
            assert len(data) == stop - start
            return start, data
        except Exception:
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("old", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("rows", type=int)
    p.add_argument("--workers", type=int, choices=range(1, 25), default=5)
    args = p.parse_args()
    size = 8 + 800 * args.rows
    args.dest.parent.mkdir(parents=True, exist_ok=True)
    ledger = args.dest.with_suffix(".progress.jsonl")
    assert args.old.stat().st_size == OLD_SIZE and digest(args.old) == OLD_HASH
    if not args.dest.exists():
        with args.old.open("rb") as src, args.dest.open("xb") as dst:
            shutil.copyfileobj(src, dst, 4 << 20)
    known = {}
    if ledger.exists():
        known = {r["start"]:r for r in map(json.loads,ledger.read_text().splitlines())}
    with args.dest.open("r+b") as dst:
        assert struct.unpack("<II", dst.read(8)) == (1000000000, 200)
        dst.seek(0)
        h = hashlib.sha256()
        left = OLD_SIZE
        while left:
            b = dst.read(min(left, 4 << 20))
            assert b
            h.update(b)
            left -= len(b)
        assert h.hexdigest() == OLD_HASH
        pending = []
        for start in range(OLD_SIZE, size, CHUNK):
            stop = min(start + CHUNK, size)
            if start in known and known[start]["stop"] == stop:
                dst.seek(start)
                if hashlib.sha256(dst.read(stop-start)).hexdigest() == known[start]["sha256"]:
                    continue
            pending.append((start,stop))
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool, ledger.open("a") as log:
            intervals = iter(pending)
            in_flight = {pool.submit(download, span) for _, span in zip(range(args.workers), intervals)}
            while in_flight:
                done, in_flight = concurrent.futures.wait(in_flight, return_when=concurrent.futures.FIRST_COMPLETED)
                for job in done:
                    start, data = job.result()
                    dst.seek(start)
                    dst.write(data)
                    dst.flush()
                    os.fsync(dst.fileno())
                    print(json.dumps(dict(start=start,stop=start+len(data),sha256=hashlib.sha256(data).hexdigest())),file=log,flush=True)
                    span = next(intervals, None)
                    if span is not None:
                        in_flight.add(pool.submit(download, span))
        assert dst.seek(0,2) == size
    record = dict(url=URL,rows=args.rows,bytes=size,sha256=digest(args.dest),existing_prefix=OLD_HASH)
    args.dest.with_suffix(".download.json").write_text(json.dumps(record,indent=2))
    print(record,flush=True)

if __name__ == "__main__":
    main()
