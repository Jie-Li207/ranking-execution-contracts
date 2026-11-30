#!/usr/bin/env bash
# Run a single formal grid only after the replay evidence has passed verification.
set -euo pipefail
repo=$(realpath "$(dirname "$0")/..")
workspace=$(dirname "$repo")
history=$(realpath "$workspace/../new-chat/work")
runtime=/var/tmp/tkde-r4-prod
inputs=/var/tmp/tkde-service-inputs
recovered=/var/tmp/r3-recovered-20261129
stage=${1:?choose E16, E18, E17, or E19}
case "$stage" in
    E16) previous=G0/anchor/run;;
    E18) previous=E16/runs/1000000;;
    E17) previous=E18/runs/1000000;;
    E19) previous=E17/runs/1000000;;
    *) exit 2;;
esac
test -s "$repo/results/$previous/completed.json"
test -s "$repo/results/E20/verification.json"
test -s "$repo/results/G0/parity/verified.json"
test -z "$(find "$repo/results" \( -name verification_failed.json -o -name BLOCKING_MISMATCH.json \) -print -quit)"
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=20261030
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$runtime/scratch"
export PYTHONPATH="$runtime/native:$workspace/work/r4_header_audit/native:$recovered/native:$history/service_env/work/native_observer:$history/semantics/beam"
scale=1000000
gallery="$inputs/base.fbin"
snapshot="$inputs/1000000_20261030.index"
if [[ "$stage" == E17 || "$stage" == E19 ]]; then
    gallery="$recovered/e13_inputs/t2i_10016384.fbin"
fi
if [[ "$stage" == E19 ]]; then
    scale=10000000
    snapshot="$recovered/e13_inputs/t2i_10000000_20261030.index"
fi
dest="$repo/results/$stage/runs/$scale"
mkdir -p "$dest" "$TMPDIR"
cd "$workspace"
/var/tmp/tkde-service-py/bin/python -B "$repo/service/suite.py" --experiment "$stage" --mode wsl20 \
    --snapshot "$snapshot" --gallery "$gallery" --queries "$inputs/queries.fbin" \
    --db-template "$recovered/scratch/records_${scale}_v1.sqlite" --input-audit "$repo/results/G0/inputs/input_hashes.csv" \
    --scratch "$TMPDIR" --oracle-dir "$repo/results/$stage/oracles" --out "$dest" \
    --gate "$repo/results/G0/parity/verified.json" --touch-eligibility policy --schedules "${2:-20}" \
    2>&1 | tee -a "$dest/stdout.log"
