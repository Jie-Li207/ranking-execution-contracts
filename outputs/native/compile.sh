#!/usr/bin/env bash
set -euo pipefail
# Run from workspace root, which contains outputs/native and work/.
mkdir -p work/observed/hnswlib work/siftbin
if [[ ! -f work/hnswlib-0.8.0/hnswlib/hnswalg.h ]]; then
  curl -fL https://codeload.github.com/nmslib/hnswlib/tar.gz/refs/tags/v0.8.0 -o work/hnsw.tar.gz
  tar xzf work/hnsw.tar.gz -C work
fi
python3 outputs/native/instrument.py work/hnswlib-0.8.0/hnswlib work/observed/hnswlib
flags=(-std=c++17 -O3 -march=native -pthread)
for bench in yandex sift; do
  out=work
  metric=()
  if [[ "$bench" == sift ]]; then out=work/siftbin; metric=(-DSIFT); fi
  g++ "${flags[@]}" "${metric[@]}" -Iwork/hnswlib-0.8.0 outputs/native/build.cpp -o "$out/build"
  g++ "${flags[@]}" "${metric[@]}" -Iwork/hnswlib-0.8.0 outputs/native/e1.cpp -o "$out/e1_ref"
  g++ "${flags[@]}" "${metric[@]}" -DOBSERVE -Iwork/observed outputs/native/e1.cpp -o "$out/e1_obs"
done
