cmake_minimum_required(VERSION 3.20)

project(MyCudaProject LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# dependencies
include(cmake/CPM.cmake)
set(BUILD_TESTING OFF)
CPMAddPackage("gh:google/glog@0.7.1")
set(ABSL_PROPAGATE_CXX_STD ON)
CPMAddPackage("gh:abseil/abseil-cpp#20240722.0")
CPMAddPackage("gh:google/googletest@1.15.2")
set(BENCHMARK_ENABLE_TESTING OFF)
CPMAddPackage("gh:google/benchmark@1.9.1")
# set(CUTLASS_NVCC_ARCHS 90a)
# CPMAddPackage("gh:NVIDIA/cutlass@3.8.0")

set(CMAKE_CUDA_ARCHITECTURES 120)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
# prevent nvcc --options-file
set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_INCLUDES OFF)
set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_LIBRARIES OFF)
set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_OBJECTS OFF)

set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xptxas -v")

set(CUSPARSELT_LIBRARY /lib/x86_64-linux-gnu/libcusparseLt.so)
set(CUSPARSELT_HEADER /usr/include)

add_library(${PROJECT_NAME})
file(GLOB_RECURSE headers CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/include/*.h" "${CMAKE_CURRENT_SOURCE_DIR}/include/*.cuh")
file(GLOB_RECURSE sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu")
target_sources(${PROJECT_NAME} PUBLIC ${sources} ${headers})
set_target_properties(${PROJECT_NAME} PROPERTIES LINKER_LANGUAGE CUDA)
target_link_libraries(${PROJECT_NAME} 
    PUBLIC absl::random_random glog::glog CUDA::cusparse
    PUBLIC "${CUSPARSELT_LIBRARY}")# CUTLASS)
target_include_directories(${PROJECT_NAME} 
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PUBLIC "${CUSPARSELT_HEADER}"
)

enable_testing()
add_subdirectory(test)

add_subdirectory(benchmark)
