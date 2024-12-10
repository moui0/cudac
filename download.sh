#!/bin/bash

suitesparse_path=dataset/suitesparse
mkdir -p $suitesparse_path
while IFS= read -r url
do
    basename=$(echo "$url" | awk -F '/' '{print $NF}')
    name=$(echo "$basename" | cut -d '.' -f 1)
    dir=$suitesparse_path/$name
    if [ ! -d "$dir" ]; then
        wget "$url" -P $suitesparse_path
        tar -xf "$suitesparse_path/$basename" -C $suitesparse_path
        rm "$suitesparse_path/$basename"
    fi
done < suitesparse.txt

dlmc_path=dataset/dlmc
dlmc_url='https://storage.googleapis.com/sgk-sc2020/dlmc.tar.gz'
if [ ! -d "$dlmc_path" ]; then
    wget $dlmc_url -P dataset
    tar -xf "dataset/dlmc.tar.gz" -C dataset
    rm dataset/dlmc.tar.gz
fi

dtc_path=dataset/dtc
dtc_url_origin='https://hkustgz-my.sharepoint.com/:u:/g/personal/rfan404_connect_hkust-gz_edu_cn/EcC5u1XfHwxKsfh7Xj8sWpMBoRGSXe6tlhkPnsHsuEekuQ?download=1'
dtc_url_reordered='https://hkustgz-my.sharepoint.com/:u:/g/personal/rfan404_connect_hkust-gz_edu_cn/Efl7AV-oH5ZKj6dkjn6wtm8BZoRHAjrGcC1zPCkEQ-Omug?download=1'
if [ ! -d "$dtc_path" ]; then
    origin_path="dataset/origin.tar.gz"
    reordered_path="dataset/reordered.tar.gz"
    wget "$dtc_url_origin" -O $origin_path
    wget "$dtc_url_reordered" -O $reordered_path
    mkdir -p $dtc_path/origin
    mkdir -p $dtc_path/reordered
    tar -xf $origin_path -C $dtc_path/origin
    tar -xf $reordered_path -C $dtc_path/reordered
    rm $origin_path $reordered_path
fi
