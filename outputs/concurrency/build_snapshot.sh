#!/usr/bin/env bash
set -eu
# Usage: bash build_snapshot.sh PYTHON UPSTREAM_HNSWLIB_HEADERS OUTPUT_DIRECTORY
py=$1
src=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$3"
out=$(cd "$3" && pwd)
"$py" "$src/../native/instrument.py" "$2" "$out/hnswlib"
suffix=$("$py" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
g++ -std=c++17 -O3 -march=native -pthread -fvisibility=hidden -fPIC -shared -DTKDE_SNAPSHOT \
    $("$py" -m pybind11 --includes) -I"$out" "$src/beam_module.cpp" -o "$out/tkde_snapshot$suffix"
PYTHONPATH="$out" "$py" -c 'import tkde_snapshot as a; assert a.SeqClock().load()==0'
