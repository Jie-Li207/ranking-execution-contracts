"""Untimed preparation and resumable per-trial commits for Linux service runs."""
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    tmp = path.with_name("." + path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def lock_run(path):
    import fcntl
    handle = path.open("a+b")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise RuntimeError(f"A process already owns this run: {path.parent}")
    return handle


def prepare_database(folder, scale):
    import fcntl
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"records_{scale}_v1.sqlite"
    with (folder/f"records_{scale}_v1.lock").open("a+b") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if not target.exists():
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                source = Path(tmp)/"base.sqlite"
                with sqlite3.connect(source) as db:
                    db.execute("pragma journal_mode=WAL")
                    db.execute("create table record(id integer primary key,revision integer not null)")
                    db.executemany("insert into record values(?,0)",((i,) for i in range(scale)))
                    db.commit()
                    db.execute("pragma wal_checkpoint(truncate)")
                db.close()
                os.replace(source,target)
        with sqlite3.connect(f"file:{target}?mode=ro",uri=True) as db:
            signature = db.execute("select count(*),min(id),max(id),min(revision),max(revision) from record").fetchone()
            if signature != (scale,0,scale-1,0,0):
                raise ValueError(f"Initial SQLite template has changed: {target}")
    return target


def completed_trial(target, npz, identity):
    row = json.loads(target.read_text(encoding="utf-8"))
    for name, expected in identity.items():
        if row.get(name) != expected:
            raise ValueError(f"Completed trial identity mismatch in {target}: {name}")
    if not npz.is_file() or row.get("npz_sha256") != file_hash(npz):
        raise ValueError(f"Changed or missing request evidence for {target}")
    return row
