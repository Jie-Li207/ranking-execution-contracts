#!/usr/bin/env bash
set -euo pipefail
py=$1
upstream=$2
out=$3
variant=$4
here=$(dirname "$(realpath "$0")")
mkdir -p "$out"
flags=()
case "$variant" in
  B1) flags+=(-DCOMPACT_B1);;
  B2R) ;;
  *) echo "Choose B1 or corrected B2R" >&2; exit 2;;
esac
"$py" "$here/instrument.py" "$upstream" "$out/hnswlib"
suffix=$("$py" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
g++ -std=c++17 -O3 -march=native -pthread -fvisibility=hidden -fPIC -shared -DTKDE_SNAPSHOT "${flags[@]}" $("$py" -m pybind11 --includes) -I"$out" "$here/beam_module.cpp" -o "$out/tkde_compact_service$suffix"
PYTHONPATH="$out" "$py" -c 'import tkde_compact_service as m,sys; assert m.variant == sys.argv[1] and m.SeqClock().load() == 0' "$variant"
"$py" "$here/record_build.py" "$out" "$upstream" "$variant"
