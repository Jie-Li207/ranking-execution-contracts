#!/usr/bin/env bash
set -euo pipefail
repo=$(realpath "$(dirname "$0")/..")
workspace="$repo"
out="$repo/results/G0/anchor/run"
mkdir -p "$out"
bash "$repo/service/g0_anchor.sh" "$workspace/work" "${R3_RUNTIME:-$repo/work/runtime}" \
    "${R4_RUNTIME:-$repo/work/runtime-r4}"/scratch "$out" "${R4_INPUTS:-$repo/work/data}" \
    "${R3_RUNTIME:-$repo/work/runtime}"/scratch/records_1000000_v1.sqlite \
    c2f73a523a99ca8f931b3629efe2586e97b81477345453cdb5484e70ecdc1bc6 2>&1 | tee -a "$out/stdout.log"
