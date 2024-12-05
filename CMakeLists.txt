cmake_minimum_required(VERSION 3.20)

# set(CMAKE_CUDA_COMPILER /usr/local/cuda-12.2/bin/nvcc)
project(MyCudaProject LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(Glog REQUIRED)

add_subdirectory(third_party/abseil-cpp)
link_libraries(absl::random_random glog)

add_subdirectory(utils)
link_libraries(utils)

file(GLOB SOURCES src/*.cu)
include_directories(include utils)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsanitize=address -g")

foreach(source_file ${SOURCES})
    get_filename_component(target_name ${source_file} NAME_WE)
    add_executable(${target_name} ${source_file})
    set_target_properties(${target_name} PROPERTIES
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    )
endforeach(source_file ${SOURCES})
