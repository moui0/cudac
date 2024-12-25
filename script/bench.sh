#!/usr/bin/bash

n=1024
dataset=../dataset/dlmc/transformer

# make -C ../release
for kernel in CuSparse Sputnik RoDe Basic Tile2D ROMA
do
    out=../result/spmm_dlmc_transformer_$(echo "$kernel" | tr '[:upper:]' '[:lower:]')_"$n"
    ./../release/benchmark/spmm_bench_dataset $kernel $n $dataset --benchmark_out=$out.json > $out.log
done
