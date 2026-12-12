#!/usr/bin/env bash
set -euo pipefail
if (( $# < 4 )); then
    echo 'Usage: bash launch.sh PYTHON PREVIOUS_WORK_DIRECTORY COMPACT_MODULE_DIRECTORY [service.py arguments...]' >&2
    exit 2
fi
py=$1
previous=$(realpath "$2")
compact=$(realpath "$3")
shift 3
here=$(dirname "$(realpath "$0")")
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=20261030 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$compact:$previous/service_env/work/native_observer:$previous/semantics/beam"
for (( i=1; i<=$#; ++i )); do
    if [[ ${!i} == --scratch ]]; then
        j=$((i+1))
        mkdir -p "${!j}"
        export TMPDIR
        TMPDIR=$(realpath "${!j}")
        break
    fi
done
exec "$py" "$here/service.py" "$@"
