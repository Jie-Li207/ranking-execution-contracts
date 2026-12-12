#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
session="$repo"
build="$session/work/r3_build/e13"
upstream="$session/work/hnswlib-0.8.0"
compact="$repo/r3/compact"
mkdir -p "$build"
mkdir -p "$build/tmp"
export TMPDIR="$build/tmp" PYTHONDONTWRITEBYTECODE=1
receipt="$session/outputs/RankingContracts_R3/results/E13/coverage_provenance.json"
state=$(python3 "$here/verify_binaries.py" "$build" "$receipt")
if [[ $state == ready ]]; then exit 0; fi
python3 "$compact/instrument.py" "$repo/outputs/native" "$upstream/hnswlib" "$build"
flags=(-std=c++17 -O3 -march=native -pthread -I"$build/native" -I"$compact")
g++ "${flags[@]}" -I"$upstream" "$compact/coverage.cpp" -o "$build/coverage_oracle.new"
g++ "${flags[@]}" -DOBSERVE -I"$build/observed" "$compact/coverage.cpp" -o "$build/coverage_observer.new"
python3 "$here/verify_binaries.py" "$build" "$receipt" .new
mv "$build/coverage_oracle.new" "$build/coverage_oracle"
mv "$build/coverage_observer.new" "$build/coverage_observer"
