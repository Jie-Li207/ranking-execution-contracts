#!/usr/bin/env bash
set -euo pipefail
repo=$(realpath "$(dirname "$0")/..")
history=$(realpath "$1")
runtime=$2
scratch=$3
dest=$4
inputs=$5
db_source=$6
expected_db=$7
mkdir -p "$scratch" "$dest"
db="$scratch/records_1000000_v1.sqlite"
[[ "$(sha256sum "$db_source" | cut -d' ' -f1)" == "$expected_db" ]]
if [[ ! -e "$db" ]]; then cp "$db_source" "$db"; fi
[[ "$(sha256sum "$db" | cut -d' ' -f1)" == "$expected_db" ]]
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=20261030
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TMPDIR="$scratch"
export PYTHONPATH="$runtime/native:$history/service_env/work/native_observer:$history/semantics/beam"
exec /var/tmp/tkde-service-py/bin/python -B "$repo/service/baseline_anchor.py" \
    --artifact "$repo" --experiment E10 --mode wsl20 --scale 1000000 --cpus 0,1,2 \
    --snapshot "$inputs/1000000_20261030.index" --gallery "$inputs/base.fbin" \
    --queries "$inputs/queries.fbin" --compact B2R --out "$dest" \
    --scratch "$scratch" --oracle-dir "$dest/oracles"
