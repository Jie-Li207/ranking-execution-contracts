#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
session="$repo"
build="$session/work/r3_build/compact"
src="$session/work/hnswlib-0.8.0"
mkdir -p "$build"
mkdir -p "$build/tmp"
export TMPDIR="$build/tmp"
compile () {
    local name="$1" source="$2" mode="$3" include="$4"
    shift 4
    local flags=(-std=c++17 -O3 -march=native -pthread -I"$build/native" -I"$here" -I"$include")
    if [[ $mode == observer ]]; then flags+=(-DOBSERVE); fi
    g++ "${flags[@]}" "$@" "$source" -o "$build/$name"
}
if [[ $* == "--sift-only" ]]; then
    compile coverage_oracle_sift "$here/coverage.cpp" oracle "$src" -DSIFT &
    p=$!
    compile coverage_observer_sift "$here/coverage.cpp" observer "$build/observed" -DSIFT
    wait "$p"
    exit
fi
python3 "$here/instrument.py" "$repo/outputs/native" "$src/hnswlib" "$build"
python3 "$here/prepare_fuzz.py" "$repo/outputs/native_fuzz/fuzz.cpp" "$build/fuzz.cpp"
compile coverage_oracle "$here/coverage.cpp" oracle "$src" &
p1=$!
compile fuzz_oracle "$build/fuzz.cpp" oracle "$src" &
p2=$!
compile coverage_observer "$here/coverage.cpp" observer "$build/observed" &
p3=$!
compile fuzz_observer "$build/fuzz.cpp" observer "$build/observed"
wait "$p1"; wait "$p2"; wait "$p3"
