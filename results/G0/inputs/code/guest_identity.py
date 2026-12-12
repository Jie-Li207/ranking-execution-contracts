"""Inspect the original Python environment and SQLite files without writes."""
import base64
import csv
import hashlib
import importlib
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import sqlite3
import sys

def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(4 << 20),b""):
            h.update(b)
    return h.hexdigest()

request=json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig"))
native={}
for path,seal in request["native"].items():
    path=Path(path)
    observed=digest(path)
    if observed!=seal: raise ValueError("Mismatch before native import: "+str(path))
    modname=path.name.split(".")[0]
    sys.path.insert(0,str(path.parent))
    mod=importlib.import_module(modname)
    if Path(mod.__file__).resolve()!=path.resolve(): raise ValueError("Implicitly selected wrong module: "+modname)
    native[modname]=dict(path=str(path),sha256=observed,variant=getattr(mod,"variant",None))
if native["tkde_compact_service"]["variant"]!="B2R": raise ValueError("Incorrect compact binary")
sqlite={}
for n,path in request["sqlite"].items():
    db=sqlite3.connect(Path(path).resolve().as_uri()+"?immutable=1&mode=ro",uri=True)
    with db:
        schema=db.execute("SELECT sql FROM sqlite_schema WHERE type='table' AND name='record'").fetchone()[0]
        signature=db.execute("SELECT count(*),min(id),max(id),min(revision),max(revision) FROM record").fetchone()
        sqlite_source=db.execute("SELECT sqlite_source_id()").fetchone()[0]
    db.close()
    if signature!=(int(n),0,int(n)-1,0,0): raise ValueError("SQLite initialization mismatch: "+path)
    sqlite[n]=dict(path=path,columns=["count","min_id","max_id","min_revision","max_revision"],
                   signature=signature,create_sql=schema,mode="read-only immutable")
import numpy
import numpy.version
import pybind11
print(json.dumps(dict(executable=sys.executable,python=sys.version,python_git=getattr(sys,"_git",None),
    system_python=platform.python_implementation(),numpy=numpy.__version__,numpy_git=numpy.version.git_revision,
    pybind11=pybind11.__version__,pybind11_include=pybind11.get_include(),hnswlib=metadata.version("hnswlib"),
    sqlite=sqlite3.sqlite_version,sqlite_source_id=sqlite_source,modules=native,sqlite_template_checks=sqlite),indent=2))
