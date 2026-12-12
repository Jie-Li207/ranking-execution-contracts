#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
session="$repo"
build="$session/work/r3_build/compact"
source_headers="$session/work/hnswlib-0.8.0"
out="$session/outputs/RankingContracts_R3/results/E11/development"
mkdir -p "$build" "$out"
python3 "$here/instrument.py" "$repo/outputs/native" "$source_headers/hnswlib" "$build"
opts=(-std=c++17 -O3 -march=native -pthread -I"$build/native")
g++ "${opts[@]}" -I"$source_headers" "$here/witness.cpp" -o "$build/witness_original" &
compiler=$!
g++ "${opts[@]}" -DOBSERVE -I"$build/observed" "$here/witness.cpp" -o "$build/witness_observer"
wait "$compiler"
"$build/witness_original" "$build/development.index" build 0
"$build/witness_observer" "$build/development.index" search 0 > "$out/observed_answers.csv" 2> "$out/guard.log"
trial=$(sed -n '1s/^seed=\([0-9]*\) .*/\1/p' "$out/guard.log")
"$build/witness_original" "$build/development.index" native "$trial" > "$out/upstream_answers.csv"
cmp "$out/upstream_answers.csv" "$out/observed_answers.csv"
cat "$out/guard.log"
sha256sum "$source_headers/hnswlib/hnswalg.h" "$build/development.index" "$build/witness_original" "$build/witness_observer" "$out/"*csv
