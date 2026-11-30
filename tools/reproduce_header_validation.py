"""Regenerate pinned legacy instrumenters offline and compare with the actual baseline builds."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE = "7b0c1f6348c6277c304cab671d3280970b734e39"
PUBLIC_DEPENDENCY_TREE = "08bd7e76687b214e523adbc3b98ed928a8f1ba7b"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(script, *parameters, env=None):
    subprocess.run([sys.executable, "-I", script, *parameters], check=True, env=env)


def reproduce(a):
    r3 = a.baseline_build
    work = a.scratch.resolve()
    work.mkdir(parents=True,exist_ok=False)
    a.output.mkdir(parents=True,exist_ok=True)
    files = ["baselines/service/instrument.py","baselines/compact/instrument.py","baselines/traversal/instrument.py",
             "outputs/native/instrument.py","outputs/native/guards.hpp","outputs/native/metric.hpp",
             "outputs/native/native_common.hpp","work/prepare_observer.py"]
    sources = {}
    # The first public commit seals the generating sources under their public paths.
    # Historical build receipts below still identify the original measured outputs.
    source_ref = PUBLIC_DEPENDENCY_TREE
    for name in files:
        blob = subprocess.check_output(["git","-C",ROOT,"show",source_ref+":"+name])
        local = (ROOT/name).read_bytes()
        if blob != local.replace(b"\r\n",b"\n"):
            raise ValueError(f"Pinned generating source changed: {name}")
        sources[name] = {"git_sha256":sha(blob), "working_sha256":sha(local)}
    upstream = a.upstream.resolve()
    if sha(a.license.read_bytes()) != "b40930bbcf80744c86c46a12bc9da056641d722716c378f5659b9e555ef833e1":
        raise ValueError("Pinned offline license mismatch")
    evidence = {}
    def receipt(name):
        data = (a.baseline_results / name).read_bytes()
        evidence[name] = sha(data)
        return json.loads(data)
    service = receipt("E10/runs/1000000/provenance.json")["compact_build"]
    compact = receipt("E11/provenance.json")
    e15 = receipt("E15/provenance.json")["sources_and_binaries_sha256"]
    originals = compact["upstream_headers"]
    e15_hash = {Path(k).name:v for k,v in e15.items() if "/observed/hnswlib/" in k}
    svc_hash = {Path(k).name:v for k,v in service["instrumented_headers"].items()}
    archived = {
        "r3_service":r3/"r3_service_rebuild/hnswlib",
        "r3_compact":r3/"r3_build/compact/observed/hnswlib",
        "r3_e15":r3/"r3_e15/observed/hnswlib",
        "r3_e13":r3/"r3_build/e13/observed/hnswlib",
        "r2_coverage_adapter":a.coverage, "r2_flat_observer":a.observer,
        "r4_flat":a.flat}
    for variant, tree, sealed in [
            ("official",upstream,originals),("r3_service",archived["r3_service"],svc_hash),
            ("r3_compact",archived["r3_compact"],compact["e11_headers"]),
            ("r3_e15",archived["r3_e15"],e15_hash)]:
        if set(sealed)!=set(originals) or len(originals)!=7:
            raise ValueError(f"Incomplete historical header manifest: {variant}")
        for filename, expected in sealed.items():
            if sha((tree/filename).read_bytes()) != expected:
                raise ValueError(f"Historical header seal mismatch: {variant}/{filename}")
    generated = {k:work/k for k in archived}
    native = ROOT/"outputs/native"
    run(ROOT/"baselines/service/instrument.py",upstream,generated["r3_service"])
    run(ROOT/"baselines/compact/instrument.py",native,upstream,work/"compact")
    generated["r3_compact"]=work/"compact/observed/hnswlib"
    generated["r3_e13"]=generated["r3_compact"]
    run(ROOT/"baselines/traversal/instrument.py",upstream,generated["r3_e15"])
    run(native/"instrument.py",upstream,generated["r2_coverage_adapter"])
    flat8_sources=work/"flat8/sources"
    flat8_sources.mkdir(parents=True)
    for name in originals:
        shutil.copyfile(upstream/name,flat8_sources/name)
    shutil.copyfile(a.license,flat8_sources/"hnswlib_LICENSE.txt")
    run(ROOT/"work/prepare_observer.py",env={**os.environ,"ICDE_UPDATE_ROOT":str(work/"flat8")})
    generated["r2_flat_observer"]=work/"flat8/work/native_observer/hnswlib"
    run(ROOT/"flat/instrument.py",upstream,generated["r4_flat"])
    cli = ["--upstream",upstream,"--output",a.output]
    for name in archived:
        cli.extend(["--variant",f"{name}={archived[name]}","--regenerated",f"{name}={generated[name]}"])
    run(ROOT/"tools/verify_generated_headers.py",*cli)
    lf = (archived["r3_service"]/"hnswalg.h").read_bytes()
    prior = "a031e4f0f78ff14b9c2294208a51f063aecef28f29fb153f7d14e0189c1266fd"
    if b"\r" in lf or sha(lf.replace(b"\n",b"\r\n")) != prior:
        raise ValueError("Packed prior audit differs by more than LF/CRLF")
    out = dict(historical_source_commit=BASE, generating_source_ref=source_ref, generating_sources=sources, historical_receipts=evidence,
               r3_service_lf=sha(lf),prior_audit_crlf=prior,
               verified_header_comparisons=len(archived)*len(originals))
    (a.output/"legacy_provenance.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    for key in ("upstream","license","baseline-build","baseline-results","coverage","observer",
                "flat","scratch","output"):
        cli.add_argument("--"+key,type=Path,required=True)
    reproduce(cli.parse_args())
