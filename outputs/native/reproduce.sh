#!/usr/bin/env bash
# Run from a new workspace containing this delivery in outputs/.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=20261030
mkdir -p work/data work/sift
bash outputs/native/compile.sh
python3 outputs/native/acquire_data.py work/data
python3 outputs/native/select_inputs.py work/data
head -c 83276808 work/data/base.fbin > work/data/base104096.fbin
python3 outputs/native/acquire_sift.py work/data/sift-128-euclidean.hdf5
python3 outputs/native/prepare_sift.py work/data/sift-128-euclidean.hdf5 work/sift
cp work/data/{attr.raw,del100000.raw} work/sift/
for dataset in yandex sift; do
    data=work/data; bin=work; out=outputs/results/e1_wsl; scales=(100000 1000000)
    if [[ "$dataset" == sift ]]; then data=work/sift; bin=work/siftbin; out=outputs/results/sift_wsl; scales=(100000); fi
    for scale in "${scales[@]}"; do
        seeds=(20261030)
        if [[ $scale == 100000 ]]; then seeds+=(20261031 20261032); fi
        for seed in "${seeds[@]}"; do
            idx="$data/${scale}_${seed}.index"
            if [[ ! -f $idx ]]; then "$bin/build" "$data/base.fbin" "$scale" "$seed" "$idx.partial"; mv "$idx.partial" "$idx"; fi
            # Each seed runs in a separate process, starting each cell from the fixed snapshot.
            python3 outputs/native/run_e1.py "$data/base.fbin" "$scale" --seeds "$seed" --data "$data" --bin-dir "$bin" --out "$out"
        done
    done
done
