#!/usr/bin/env bash
set -euo pipefail
repo=$(realpath "$(dirname "$0")/..")
python=/var/tmp/tkde-service-py/bin/python
exec 7> /var/tmp/tkde-r4-prod/controller.lock
flock -n 7 || { echo "An experiment controller is already active"; exit 1; }
"$python" -IB "$repo/service/release_replay.py" "$repo/results/E20"
for stage in E16 E18 E17 E19; do
    bash "$repo/service/run_registered.sh" "$stage"
    "$python" -B "$repo/reporting/aggregate.py" "$stage"
done
