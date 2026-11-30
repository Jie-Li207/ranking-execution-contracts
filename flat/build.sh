#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
headers=${1:?upstream hnswlib 0.8.0 header directory}
build=${2:?private output directory}
python=${3:-/var/tmp/tkde-service-py/bin/python}
mkdir -p "$build"
"$python" -I "$here/instrument.py" "$headers" "$build/hnswlib"
read -ra includes <<< "$("$python" -m pybind11 --includes)"
extension=$("$python" -I -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
g++-11 -std=c++17 -O3 -march=native -pthread -fvisibility=hidden -fPIC -shared \
  "${includes[@]}" -I"$build" "$here/flat_module.cpp" -o "$build/tkde_flat$extension"
