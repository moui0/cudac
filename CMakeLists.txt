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
CPMAddPackage("gh:google/googletest@1.15.2")
set(BENCHMARK_ENABLE_TESTING OFF)
CPMAddPackage("gh:google/benchmark@1.9.1")
set(CUTLASS_NVCC_ARCHS 90a)
CPMAddPackage("gh:NVIDIA/cutlass@3.8.0")

set(CMAKE_CUDA_ARCHITECTURES 90a)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
# prevent nvcc --options-file
set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_INCLUDES OFF)
set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_LIBRARIES OFF)
set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_OBJECTS OFF)

# set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xptxas -v -lineinfo")

message(STATUS "CUSPARSELT_LIBRARY = ${CUSPARSELT_LIBRARY}")
message(STATUS "CUSPARSELT_HEADER = ${CUSPARSELT_HEADER}")
if(DEFINED CUSPARSELT_LIBRARY AND DEFINED CUSPARSELT_HEADER)
    set(ENABLE_SPARTA 1)
else()
    message(WARNING "Missing arguments: CUSPARSELT_LIBRARY and CUSPARSELT_HEADER, disable SparTA")
    set(ENABLE_SPARTA 0)
endif()

add_library(${PROJECT_NAME})
file(GLOB_RECURSE headers CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/include/*.h ${CMAKE_CURRENT_SOURCE_DIR}/include/*.cuh)
file(GLOB_RECURSE sources CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu)
target_sources(${PROJECT_NAME} PUBLIC ${sources} ${headers})
set_target_properties(${PROJECT_NAME} PROPERTIES LINKER_LANGUAGE CUDA)
target_link_libraries(${PROJECT_NAME}
    PUBLIC glog::glog CUDA::cusparse CUTLASS CUDA::cublas
    PUBLIC ${CUSPARSELT_LIBRARY}
)
target_include_directories(${PROJECT_NAME}
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
    PUBLIC ${CUSPARSELT_HEADER}
)
target_compile_definitions(${PROJECT_NAME} PRIVATE ENABLE_SPARTA=${ENABLE_SPARTA})

file(GLOB FLASHLLM_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/src/spmm/flash_llm/*.cu)
add_library(flashllm ${FLASHLLM_SOURCES})
target_include_directories(flashllm PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
set_target_properties(flashllm PROPERTIES LINKER_LANGUAGE CUDA)

file(GLOB SPINFER_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/src/spmm/spinfer/*.cu)
add_library(spinfer ${SPINFER_SOURCES})
target_include_directories(spinfer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
set_target_properties(spinfer PROPERTIES LINKER_LANGUAGE CUDA)

file(GLOB_RECURSE WGSPMM_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu)
add_library(wgspmm ${WGSPMM_SOURCES})
target_link_libraries(wgspmm PUBLIC glog::glog CUTLASS)
target_include_directories(wgspmm PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
set_target_properties(wgspmm PROPERTIES LINKER_LANGUAGE CUDA)

enable_testing()
add_subdirectory(test)

add_subdirectory(benchmark)
