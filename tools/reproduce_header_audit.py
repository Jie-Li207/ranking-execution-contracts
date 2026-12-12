"""Regenerate pinned legacy instrumenters offline and compare with the actual R3 builds."""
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
PUBLIC_MANIFEST = ROOT / "results/G0/header_audit/legacy_provenance.json"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(script, *parameters, env=None):
    subprocess.run([sys.executable, "-I", script, *parameters], check=True, env=env)


def reproduce(a):
    r3 = a.r3_build
    work = a.scratch.resolve()
    work.mkdir(parents=True,exist_ok=False)
    a.output.mkdir(parents=True,exist_ok=True)
    files = ["r3/service/instrument.py","r3/compact/instrument.py","r3/e15/instrument.py",
             "outputs/native/instrument.py","outputs/native/guards.hpp","outputs/native/metric.hpp",
             "outputs/native/native_common.hpp","work/prepare_observer.py"]
    sources = {}
    # Compare against the original Git blob hashes even in a source-only checkout.
    sealed_sources = json.loads(PUBLIC_MANIFEST.read_text(encoding="utf8"))["generating_sources"]
    source_ref = BASE
    for name in files:
        local = (ROOT/name).read_bytes()
        expected = sealed_sources[name]["git_sha256"]
        if sha(local.replace(b"\r\n", b"\n")) != expected:
            raise ValueError(f"Pinned generating source changed: {name}")
        sources[name] = {"git_sha256": expected, "working_sha256": sha(local)}
    upstream = a.upstream.resolve()
    if sha(a.license.read_bytes()) != "b40930bbcf80744c86c46a12bc9da056641d722716c378f5659b9e555ef833e1":
        raise ValueError("Pinned offline license mismatch")
    evidence = {}
    def receipt(name):
        data = (a.r3_results / name).read_bytes()
        evidence[name] = sha(data)
        return json.loads(data)
    if (a.r3_results / "E10/runs/1000000/provenance.json").exists():
        service = receipt("E10/runs/1000000/provenance.json")["compact_build"]
    else:
        service, = [p["compact_build"] for p in receipt("E10/provenance.json")["run_plans"]]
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
        "r2_coverage_adapter":a.r2_coverage, "r2_flat_observer":a.r2_observer,
        "r4_flat":a.r4_flat}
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
    run(ROOT/"r3/service/instrument.py",upstream,generated["r3_service"])
    run(ROOT/"r3/compact/instrument.py",native,upstream,work/"compact")
    generated["r3_compact"]=work/"compact/observed/hnswlib"
    generated["r3_e13"]=generated["r3_compact"]
    run(ROOT/"r3/e15/instrument.py",upstream,generated["r3_e15"])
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
    run(ROOT/"tools/audit_generated_headers.py",*cli)
    lf = (archived["r3_service"]/"hnswalg.h").read_bytes()
    prior = "a031e4f0f78ff14b9c2294208a51f063aecef28f29fb153f7d14e0189c1266fd"
    if b"\r" in lf or sha(lf.replace(b"\n",b"\r\n")) != prior:
        raise ValueError("Packed prior audit differs by more than LF/CRLF")
    out = dict(r3_commit=BASE, generating_source_ref=source_ref, generating_sources=sources, historical_receipts=evidence,
               r3_service_lf=sha(lf),prior_audit_crlf=prior,
               verified_header_comparisons=len(archived)*len(originals))
    (a.output/"legacy_provenance.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    for key in ("upstream","license","r3-build","r3-results","r2-coverage","r2-observer",
                "r4-flat","scratch","output"):
        cli.add_argument("--"+key,type=Path,required=True)
    reproduce(cli.parse_args())
