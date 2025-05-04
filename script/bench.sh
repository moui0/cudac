#!/usr/bin/bash

set -e  # Exit immediately if a command exits with a non-zero status

n=1024
dataset=../dataset/dlmc/transformer

# Check if dataset exists, if not run the download script
if [ ! -d "$dataset" ]; then
    echo "Dataset not found. Running download script..."
    (cd .. && ./download.sh)
fi

# Create result directory if it doesn't exist
mkdir -p ../result

# Uncomment if you need to build the project
# (cd .. && mkdir -p build && cd build && cmake .. && make -j)
for kernel in CuSparse Sputnik RoDe Basic Tile2D ROMA
do
    out=../result/spmm_dlmc_transformer_$(echo "$kernel" | tr '[:upper:]' '[:lower:]')_"$n"
    ./../build/benchmark/spmm_bench_dataset $kernel $n $dataset --benchmark_out=$out.json > $out.log
done
