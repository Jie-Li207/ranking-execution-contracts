#!/usr/bin/env bash
set -euo pipefail
repo=$(realpath "$(dirname "$0")/..")
workspace=$(dirname "$repo")
history=$(realpath "$workspace/../new-chat/work")
runtime=/var/tmp/tkde-r4-prod
recovered=/var/tmp/r3-recovered-20261129
inputs=/var/tmp/tkde-service-inputs
python=/var/tmp/tkde-service-py/bin/python
anchor="$repo/results/G0/anchor/run"
out="$repo/results/G0/parity"
base_commit=$(git -C "$repo" rev-parse HEAD)
test -s "$repo/results/PREREGISTRATION.md"
test -s "$repo/results/G0/header_audit/legacy_provenance.json"
test -s "$repo/results/G0/header_audit/flat_build.json"
test -s "$repo/results/G0/flat_development/development_parity.json"
test -s "$anchor/completed.json"
test -z "$(find "$repo/results" \( -name verification_failed.json -o -name BLOCKING_MISMATCH.json \) -print -quit)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=20261030 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$runtime/scratch"
export PYTHONPATH="$runtime/native:$workspace/work/r4_header_audit/native:$recovered/native:$history/service_env/work/native_observer:$history/semantics/beam"
mkdir -p "$out"
cd "$workspace"
"$python" -IB "$repo/service/build_guards.py" "$history/hnswlib-0.8.0/hnswlib" "$runtime/native"
"$python" -I "$repo/tools/verify_generated_headers.py" --upstream "$history/hnswlib-0.8.0/hnswlib" \
    --variant "contract_guard_beam=$runtime/native/beam/hnswlib" \
    --regenerated "contract_guard_beam=$workspace/work/r4_header_audit/sealed_regeneration/r2_coverage_adapter" \
    --variant "contract_guard_compact=$runtime/native/compact/hnswlib" \
    --regenerated "contract_guard_compact=$workspace/work/r4_header_audit/sealed_regeneration/r3_service" \
    --output "$repo/results/G0/header_audit/deployed_guards"
"$python" -B - "$anchor" "$repo/results/G0/header_audit/flat_build.json" "$out" <<'PY'
import hashlib, json, sys
from pathlib import Path
import tkde_flat
anchor, build, out = map(Path, sys.argv[1:])
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
record = json.loads((anchor/"completed.json").read_text())
if record["schedules"] != 20 or record["requests_per_trial"] != 4096 or len(record["receipts"]) != 100:
    raise ValueError("Anchor did not complete its full paired scope")
for name, checksum in record["receipts"].items():
    if sha(anchor/"raw"/name) != checksum:
        raise ValueError(f"Changed anchor receipt: {name}")
lib = Path(tkde_flat.__file__)
if json.loads(build.read_text())["binary_sha256"][lib.name] != sha(lib):
    raise ValueError("Runtime Flat binary differs from its verified build")
if (out/"verified.json").exists():
    raise FileExistsError("A completed parity run already exists")
PY
exec "$python" -B "$repo/service/gate.py" --mode confirmation --n 1000000 \
    --gallery "$inputs/base.fbin" --queries "$inputs/queries.fbin" \
    --snapshot "$inputs/1000000_20261030.index" --header-provenance "$runtime/native/guard_build.json" \
    --flat-provenance "$repo/results/G0/header_audit/flat_build.json" --out "$out" --commit "$base_commit"
