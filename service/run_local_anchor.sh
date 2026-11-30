#!/usr/bin/env bash
set -euo pipefail
repo=$(realpath "$(dirname "$0")/..")
workspace=$(dirname "$repo")
out="$repo/results/G0/anchor/run"
mkdir -p "$out"
bash "$repo/service/baseline_anchor.sh" "$workspace/../new-chat/work" /var/tmp/r3-recovered-20261129 \
    /var/tmp/tkde-r4-prod/scratch "$out" /var/tmp/tkde-service-inputs \
    /var/tmp/r3-recovered-20261129/scratch/records_1000000_v1.sqlite \
    c2f73a523a99ca8f931b3629efe2586e97b81477345453cdb5484e70ecdc1bc6 2>&1 | tee -a "$out/stdout.log"
