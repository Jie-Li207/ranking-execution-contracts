#!/usr/bin/env bash
set -euo pipefail
if (( $# != 9 )); then
    echo 'Usage: bash run_matrix.sh PYTHON PREVIOUS_WORK COMPACT_MODULES INPUTS SCRATCH ORACLES EXACT_REFS RESULTS E10|E12|E14|all' >&2
    exit 2
fi
py=$1; previous=$(realpath "$2"); compact=$(realpath "$3"); inputs=$(realpath "$4")
mkdir -p "$5" "$6" "$8"
scratch=$(realpath "$5"); oracles=$(realpath "$6"); exact=$(realpath "$7"); results=$(realpath "$8")
stage=$9
here=$(dirname "$(realpath "$0")")
repo=$(realpath "$here/../..")
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$scratch"
case "$stage" in E10|E12|E14|all) ;; *) echo 'Unknown stage' >&2; exit 2 ;; esac
for experiment in E10 E12 E14; do
    [[ "$stage" == all || "$stage" == "$experiment" ]] || continue
    output="$results/$experiment"
    mkdir -p "$output"
    scales=(1000000)
    args=()
    aggregate=()
    if [[ "$experiment" == E12 ]]; then scales=(100000 1000000); args+=(--exact-dir "$exact"); fi
    if [[ "$experiment" == E10 ]]; then aggregate+=(--previous-service "$previous/../outputs/service"); fi
    runs=()
    for n in "${scales[@]}"; do
        sub="$output/runs/$n"
        runs+=("$sub")
        bash "$here/launch.sh" "$py" "$previous" "$compact" --artifact "$repo" --experiment "$experiment" --mode wsl20 --cpus 0,1,2 --compact B2R --scale "$n" --snapshot "$inputs/${n}_20261030.index" --gallery "$inputs/base.fbin" --queries "$inputs/queries.fbin" --scratch "$scratch" --oracle-dir "$oracles" --out "$sub" "${args[@]}" 2>&1 | tee -a "$output/run_${n}.log"
    done
    "$py" "$here/summarize.py" --experiment "$experiment" --runs "${runs[@]}" --dest "$output" "${aggregate[@]}"
done
