#!/usr/bin/env bash
# Run INSIDE an independently authorized clean Ubuntu 22.04 task distro.
# This script never registers, imports, mounts, changes or starts a WSL distro.
set -euo pipefail
if (( $# != 4 )); then
    echo 'Usage: bash bootstrap_ubuntu.sh TASK_DISTRO_NAME STAGE_DIR PREVIOUS_WORK NEW_RUNTIME_DIR' >&2
    exit 2
fi
if [[ -z ${WSL_DISTRO_NAME:-} || "$WSL_DISTRO_NAME" != "$1" || "$1" == "Ubuntu-22.04" ]]; then
    echo 'Select the newly authorized task distro; original Ubuntu-22.04 is excluded.' >&2
    exit 2
fi
. /etc/os-release
[[ "$ID" == ubuntu && "$VERSION_ID" == 22.04 && "$(uname -m)" == x86_64 ]]
stage=$(realpath "$2")
previous=$(realpath "$3")
mkdir -p "$4"
runtime=$(realpath "$4")
here=$(dirname "$(realpath "$0")")
(cd "$stage/wheels" && sha256sum --quiet -c SHA256SUMS.txt)
(cd "$stage/native" && sha256sum --quiet -c SHA256SUMS.txt)
if ! command -v python3.10 >/dev/null || ! python3.10 -c 'import ctypes,mmap,sqlite3,venv,fcntl,zlib' ||
    ! command -v lscpu >/dev/null || ! command -v git >/dev/null || ! /sbin/ldconfig -p | grep 'libgomp.so.1' >/dev/null; then
    admin=()
    if (( EUID != 0 )); then admin=(sudo); fi
    "${admin[@]}" env DEBIAN_FRONTEND=noninteractive apt-get update
    "${admin[@]}" env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends python3.10 python3.10-venv libgomp1 libstdc++6 git util-linux
fi
[[ "$(findmnt -n -o FSTYPE --target "$runtime")" == ext4 ]] || { echo 'New runtime and SQLite scratch must be on clean ext4' >&2; exit 2; }
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$runtime/inputs" "$runtime/scratch" "$runtime/native" "$runtime/tmp"
export TMPDIR="$runtime/tmp"
python3.10 -m venv --without-pip "$runtime/venv"
py="$runtime/venv/bin/python"
PYTHONPATH="$stage/wheels/pip-24.3.1-py3-none-any.whl" "$py" -m pip install --disable-pip-version-check --no-index --no-deps --ignore-installed --find-links "$stage/wheels" numpy==1.26.4 pybind11==2.13.6 setuptools==80.9.0 wheel==0.45.1 packaging==25.0 pip==24.3.1
cp -a "$stage/native/." "$runtime/native/"
(cd "$runtime/native" && sha256sum --quiet -c SHA256SUMS.txt)
site=$("$py" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
printf '%s\n' "$runtime/native" > "$site/r3_native.pth"
while read -r expected name; do
    target="$runtime/inputs/$name"
    if [[ ! -f "$target" ]] || [[ "$(sha256sum "$target" | cut -d' ' -f1)" != "$expected" ]]; then
        cp "$previous/data/$name" "$target.partial"
        actual=$(sha256sum "$target.partial" | cut -d' ' -f1)
        [[ "$actual" == "$expected" ]] || { echo "Frozen input mismatch: $name" >&2; exit 1; }
        mv -f "$target.partial" "$target"
    fi
done < "$stage/inputs.sha256"
(cd "$runtime/inputs" && sha256sum --quiet -c "$stage/inputs.sha256")
{
    uname -a
    cat /etc/os-release
    lscpu
    findmnt -T "$runtime" -o TARGET,SOURCE,FSTYPE,OPTIONS
    "$py" -c 'import sys,mmap,sqlite3,numpy,hnswlib,hnsw_observer,tkde_snapshot,tkde_compact_service,importlib.metadata as m; assert sys.version_info[:2]==(3,10) and numpy.__version__=="1.26.4" and m.version("hnswlib")=="0.8.0" and tkde_compact_service.variant=="B2R"; print(sys.version,sqlite3.sqlite_version); print([v.__file__ for v in (hnswlib,hnsw_observer,tkde_snapshot,tkde_compact_service)])'
    "$py" "$here/test_service_controls.py"
} 2>&1 | tee "$runtime/bootstrap.log"
echo "Python: $py"
echo "Binaries: $runtime/native"
echo "Inputs: $runtime/inputs"
echo "SQLite scratch: $runtime/scratch"
