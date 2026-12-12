#!/usr/bin/env bash
set -euo pipefail
repo=$(realpath "$(dirname "$0")/..")
workspace="$repo"
history=$(realpath "$workspace/work")
runtime="${R4_RUNTIME:-$repo/work/runtime-r4}"
old="${R3_RUNTIME:-$repo/work/runtime}"
out="$repo/results/G0/service_development"
test -s "$repo/results/G0/parity/verified.json"
mkdir -p "$out"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=20261030 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$runtime/native:$workspace/work/r4_header_audit/native:$old/native:$history/service_env/work/native_observer:$history/semantics/beam"
exec "${R4_PYTHON:-python3}" -B "$repo/service/dev_smoke.py" --inputs "${R4_INPUTS:-$repo/work/data}" \
    --out "$out" --template "$old/scratch/records_100000_v1.sqlite" --scratch "$runtime/scratch"
