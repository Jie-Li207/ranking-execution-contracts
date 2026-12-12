#!/usr/bin/env bash
set -euo pipefail
repo=$(realpath "$(dirname "$0")/..")
state="${R4_RUNTIME:-$repo/work/runtime-r4}"
mkdir -p "$state"
exec 8>"$state/supervisor.lock"
flock -n 8 || { echo 'R4 supervisor is already running'; exit 2; }
echo "Waiting for checked E20 confirmation evidence, $(date -Is)"
while [[ ! -s "$repo/results/E20/review_release.json" ]]; do
    stop=$(find "$repo/results" \( -name verification_failed.json -o -name BLOCKING_MISMATCH.json \) -print -quit)
    if [[ -n "$stop" ]]; then echo "Blocking witness: $stop"; exit 3; fi
    sleep 10
done
test -s "$repo/results/G0/service_development/development_only.json"
bash "$repo/service/run_remaining.sh"
echo "All registered service grids and aggregates completed, $(date -Is)"
