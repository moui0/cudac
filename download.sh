#!/bin/bash

suitsparse_path=dataset/suitsparse

mkdir -p $suitsparse_path
for url in $(cat suitsparse.txt | head -n 500);
do
    name=$(echo $url | awk -F '/' '{print $NF}' | cut -d '.' -f 1)
    dir=$suitsparse_path/$name
    if [ ! -d $dir ]; then
        wget $url -P $suitsparse_path
        tar -xf $suitsparse_path/$name.tar.gz -C $suitsparse_path
        rm $suitsparse_path/$name.tar.gz
    fi
done