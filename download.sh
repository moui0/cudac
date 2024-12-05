#!/bin/bash

suitesparse_path=dataset/suitesparse
mkdir -p $suitesparse_path
while IFS= read -r url
do
    basename=$(echo "$url" | awk -F '/' '{print $NF}')
    name=$(echo "$basename" | cut -d '.' -f 1)
    dir=$suitesparse_path/$name
    if [ ! -d "$dir" ]; then
        (
        wget "$url" -P $suitesparse_path
        tar -xf "$suitesparse_path/$basename" -C $suitesparse_path
        rm "$suitesparse_path/$basename"
        )&
    fi
done < suitesparse.txt

dlmc_path=dataset/dlmc
dlmc_url='https://storage.googleapis.com/sgk-sc2020/dlmc.tar.gz'
if [ ! -d "$dlmc_path" ]; then
    wget $dlmc_url -P dataset
    tar -xf "dataset/dlmc.tar.gz" -C dataset
    rm dataset/dlmc.tar.gz
fi
