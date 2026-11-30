#!/usr/bin/env bash
set -euo pipefail
repo=$(realpath "$(dirname "$0")/..")
workspace=$(dirname "$repo")
history=$(realpath "$workspace/../new-chat/work")
runtime=/var/tmp/tkde-r4-prod
old=/var/tmp/r3-recovered-20261129
out="$repo/results/G0/service_development"
test -s "$repo/results/G0/parity/verified.json"
mkdir -p "$out"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=20261030 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$runtime/native:$workspace/work/r4_header_audit/native:$old/native:$history/service_env/work/native_observer:$history/semantics/beam"
exec /var/tmp/tkde-service-py/bin/python -B "$repo/service/dev_smoke.py" --inputs /var/tmp/tkde-service-inputs \
    --out "$out" --template "$old/scratch/records_100000_v1.sqlite" --scratch "$runtime/scratch"
