cmake_minimum_required(VERSION 3.8)

set(CMAKE_CUDA_COMPILER /usr/local/cuda-12.2/bin/nvcc)
project(MyCudaProject LANGUAGES CXX CUDA)

file(GLOB SOURCES "${CMAKE_SOURCE_DIR}/src/*.cu")
include_directories("${CMAKE_SOURCE_DIR}/include")
foreach(source_file ${SOURCES})
    get_filename_component(target_name ${source_file} NAME_WE)
    add_executable(${target_name} ${source_file})
endforeach(source_file ${SOURCES})
