#!/usr/bin/env bash
set -euo pipefail
repo=$(realpath "$(dirname "$0")/..")
python="${R4_PYTHON:-python3}"
exec 7> "${R4_RUNTIME:-$repo/work/runtime-r4}"/controller.lock
flock -n 7 || { echo "An R4 controller is already active"; exit 1; }
"$python" -IB "$repo/service/release_replay.py" "$repo/results/E20"
for stage in E16 E18 E17 E19; do
    bash "$repo/service/run_registered.sh" "$stage"
    "$python" -B "$repo/reporting/aggregate.py" "$stage"
done
