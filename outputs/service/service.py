"""Run matched HNSW/SQLite experiments against an existing real T2I snapshot."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
from storage import atomic_json, lock_run, prepare_database
import struct
import subprocess
import sys

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

EXACT = ("none", "global", "footprint")
CONTROLS = EXACT + ("geometric", "semantic98", "semantic95")


def configs(artifact, scale, experiment):
    source = (artifact / "work/prepare_updates.py").read_text(encoding="utf-8")
    literal = next(node.value for node in ast.parse(source).body
                   if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                   and node.targets[0].id == "protocols")
    name = "service_confirmation_protocol.json" if scale == 100000 else "service_scale_protocol.json"
    protocol = ast.literal_eval(literal)[name]
    regimes = protocol["configurations"]
    if len(regimes) != 11 or len({r["name"] for r in regimes}) != 11:
        raise ValueError("Unexpected configuration set")
    if experiment == "E4":
        return regimes, EXACT
    anchor = next(r for r in regimes if r["name"] == "anchor")
    readers = [1, 4] if experiment.startswith("E2") else [1, 2, 4, 8]
    policies = CONTROLS if experiment.startswith("E2") else EXACT
    if experiment.endswith("-pinned"):
        policies = (*policies, "beam_pinned")
    if experiment in ("E2","E3"):
        policies = (*policies, "beam_optimistic")
    return [dict(anchor, name=f"anchor_r{r}", clients=r, join_slots=1) for r in readers], policies


def fbin(path, minimum):
    with path.open("rb") as handle:
        header_rows, dim = struct.unpack("<II", handle.read(8))
    size = path.stat().st_size - 8
    if dim != 200 or size % (dim * 4) or min(header_rows, size // (dim * 4)) < minimum:
        raise ValueError(f"Invalid 200-dimensional input prefix: {path}")
    return np.memmap(path, dtype="<f4", offset=8, mode="r", shape=(size // (dim * 4), dim))


def partitions(queries):
    order = sorted(range(len(queries)), key=lambda i: hashlib.sha256(str(i).encode()).digest())
    seen = {hashlib.sha256(queries[i].tobytes()).digest() for i in order[:2304]}
    service = []
    for i in order[2304:]:
        key = hashlib.sha256(queries[i].tobytes()).digest()
        if key not in seen:
            seen.add(key)
            service.append(i)
            if len(service) == 4096:
                break
    if len(service) != 4096:
        raise ValueError("Official query pool incomplete")
    return np.array(order[:256]), np.array(service)


def verify_cpus(cpus, configs):
    if not cpus:
        return
    demand = max(c["clients"] + c["join_slots"] + 1 for c in configs)
    if len(cpus) < demand or not set(cpus).issubset(os.sched_getaffinity(0)):
        raise ValueError(f"Need {demand} allowed logical CPUs")
    table = subprocess.check_output(["lscpu", "-p=CPU,CORE,SOCKET,NODE"], text=True)
    topology = {int(k): (core, socket, node) for k, core, socket, node in
                (line.split(",") for line in table.splitlines() if not line.startswith("#"))}
    selected = [topology[c] for c in cpus]
    if len({r[2] for r in selected}) != 1 or len({r[:2] for r in selected}) != len(cpus):
        raise ValueError("CPUs must be distinct physical cores within one NUMA node")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as inp:
        for block in iter(lambda: inp.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def run_service():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("artifact", "snapshot", "gallery", "queries", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--scale", type=int, choices=(100000, 1000000), required=True)
    parser.add_argument("--experiment", choices=("E4", "E2-controls", "E3-controls","E2-pinned","E3-pinned","E2","E3"), required=True)
    parser.add_argument("--mode", choices=("development", "correctness","server","wsl20"), default="development")
    parser.add_argument("--resume", action="store_true", help="Reuse hash-verified trials from this exact plan")
    parser.add_argument("--scratch", type=Path, default=Path("work/runtime/scratch"))
    parser.add_argument("--cpus", help="Reader, writer, then SQL worker cores; comma-separated")
    args = parser.parse_args()
    args.artifact = args.artifact.resolve()
    sys.path.insert(0, str(args.artifact / "work"))
    from audit_updates import native, canonical
    from matched_runner import run
    from verify import verify_all
    from summarize import summarize
    regimes, policies = configs(args.artifact, args.scale, args.experiment)
    args.cpus = list(map(int, args.cpus.split(","))) if args.cpus else []
    paired = args.mode in ("server","wsl20")
    if paired and not args.cpus:
        parser.error("Specify core placement for a paired timing run")
    if args.mode == "wsl20" and "microsoft" not in os.uname().release.lower():
        parser.error("wsl20 is reserved for the WSL kernel")
    verify_cpus(args.cpus, regimes)
    args.out.mkdir(parents=True, exist_ok=True)
    guard = lock_run(args.out/".run.lock")
    if not args.resume and any(p.name != ".run.lock" for p in args.out.iterdir()):
        parser.error("Output directory already contains files; use a fresh directory")
    if args.resume and not (args.out/"provenance.json").exists() and any(
        p.name not in (".run.lock",".provenance.json.tmp") for p in args.out.iterdir()):
        parser.error("Cannot resume files without an initialized plan")
    args.measurement_class = {"server":"server_candidate","development":"development_smoke",
                              "correctness":"service_correctness_only","wsl20":"wsl_paired_20"}[args.mode]
    args.dataset, args.wrapper = "t2i", "matched"
    args.requests = 512 if args.mode == "development" else 4096
    schedules = 20 if paired else 1
    args.scratch = args.scratch.resolve()
    args.db_template = prepare_database(args.scratch, args.scale)
    import hnswlib, hnsw_observer
    native_libs = [Path(m.__file__) for m in (hnswlib, hnsw_observer)]
    if "beam_pinned" in policies:
        import tkde_optimistic
        native_libs.append(Path(tkde_optimistic.__file__))
    if "beam_optimistic" in policies:
        import tkde_snapshot
        native_libs.append(Path(tkde_snapshot.__file__))
    provenance = {
        "command": [sys.executable, *sys.argv], "measurement_class": args.measurement_class,
        "kernel": os.uname().release, "python": sys.version, "numpy": np.__version__,
        "artifact_commit": subprocess.check_output(["git", "-C", str(args.artifact), "rev-parse", "HEAD"], text=True).strip(),
        "inputs": {str(p): digest(p) for p in (args.snapshot, args.gallery, args.queries, *native_libs)},
        "scripts": {name: digest(Path(__file__).with_name(name)) for name in
                    ("service.py","matched_runner.py","controls.py","verify.py","summarize.py","storage.py")},
        "cpu_list": args.cpus, "regimes": regimes, "schedules": schedules,
        "requests": args.requests, "order": {}, "experiment": args.experiment,
        "native_slots": 2, "warmup_development_queries": 32,
        "scratch": str(args.scratch), "sqlite_base_sha256": digest(args.db_template),
        "cpu_scope": "WSL guest topology and affinity" if "microsoft" in os.uname().release.lower() else "Linux topology and affinity",
        "lscpu": subprocess.check_output(["lscpu"],text=True),
    }
    for c in regimes:
        for seed in range(20261031,20261031+schedules):
            order = list(policies)
            np.random.default_rng(seed).shuffle(order)
            provenance["order"][f'{c["name"]}_{seed}'] = order
    plan = args.out/"provenance.json"
    if plan.exists():
        original = json.loads(plan.read_text())
        # Frequency and utilization from lscpu may change between invocations.
        for name in set(provenance) - {"command", "lscpu"}:
            if original.get(name) != provenance[name]:
                raise ValueError(f"Resume plan differs in {name}; use a new directory")
    else:
        atomic_json(plan,provenance)
    args.gallery = fbin(args.gallery, args.scale + 1024)
    official = fbin(args.queries, 100000)
    if len(official) != 100000:
        raise ValueError("Unexpected query source length")
    dev, service = partitions(official)
    args.warm_queries = np.asarray(official[dev[:32]])
    take = dev if args.mode == "development" else service
    ids_file = args.out / "query_ids.npy"
    if ids_file.exists():
        if not np.array_equal(np.load(ids_file),take):
            raise ValueError("Stored query partition no longer matches this plan")
    else:
        np.save(ids_file, take)
    queries = np.asarray(official[take])
    extra = args.gallery[args.scale:args.scale + 1024]
    rows = []
    for c in regimes:
        for s in range(1, schedules + 1):
            seed = 20261030 + s
            order = provenance["order"][f'{c["name"]}_{seed}']
            for policy in order:
                row = run(args,c,seed,policy,queries,extra,args.snapshot,"ip",200,args.out)
                rows.append(row)
    marker = args.out/"completed.json"
    if marker.exists():
        saved = json.loads(marker.read_text())
        if saved["trials"] != len(rows) or any(digest(args.out/n) != h for n,h in saved["outputs"].items()):
            raise ValueError("Modified completed evidence, see completed.json")
        return
    atomic_json(args.out / "summary.json",rows)
    verified = verify_all(args, rows, queries, extra, native, canonical)
    summarize(rows, verified, args.out)
    evid = [*args.out.glob("oracle_update*.npz")]
    evid += [args.out/n for n in ("summary.json","verification.json","query_ids.npy","schedules.csv","paired.csv","provenance.json")]
    atomic_json(marker,{"trials":len(rows),"requests":sum(r["requests"] for r in rows),
                        "outputs":{p.name:digest(p) for p in evid}})
    guard.close()


if __name__ == "__main__":
    run_service()
