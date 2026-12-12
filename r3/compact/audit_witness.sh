#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
session="$repo"
build="$session/work/r3_build/compact"
source_headers="$session/work/hnswlib-0.8.0"
out="$session/outputs/RankingContracts_R3/results/E11/development"
mkdir -p "$build/tmp"
export TMPDIR="$build/tmp"
g++ -std=c++17 -O3 -march=native -pthread -I"$build/native" -I"$source_headers" "$here/witness_structure.cpp" -o "$build/witness_structure"
"$build/witness_structure" "$build/development.index" 3 > "$out/changed_lists_upstream.csv"
python3 -B "$here/reference.py" witness "$out"
g++ -std=c++17 -O3 -march=native "$here/codec_audit.cpp" -o "$build/codec_audit"
"$build/codec_audit" > "$out/codec_audit.csv"
