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

set(CMAKE_CUDA_ARCHITECTURES 70 80)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
# prevent nvcc --options-file
set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_INCLUDES OFF)
set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_LIBRARIES OFF)
set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_OBJECTS OFF)

set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xptxas -v")

add_library(${PROJECT_NAME})
# add_custom_command(
#     TARGET ${PROJECT_NAME}
#     PRE_BUILD
#     COMMAND echo "CodeGen"
#     COMMAND python ${CMAKE_CURRENT_SOURCE_DIR}/script/codegen.py 4 16 4 > ${CMAKE_CURRENT_BINARY_DIR}/branch.h
#     COMMAND mv ${CMAKE_CURRENT_BINARY_DIR}/branch.h ${CMAKE_CURRENT_SOURCE_DIR}/include
# )
file(GLOB_RECURSE headers CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/include/*.h")
file(GLOB_RECURSE sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu")
target_sources(${PROJECT_NAME} PUBLIC ${sources} ${headers})
set_target_properties(${PROJECT_NAME} PROPERTIES LINKER_LANGUAGE CUDA)
target_link_libraries(${PROJECT_NAME} PUBLIC absl::random_random glog::glog CUDA::cusparse)
target_include_directories(${PROJECT_NAME} PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")

enable_testing()
add_subdirectory(test)

add_subdirectory(benchmark)
