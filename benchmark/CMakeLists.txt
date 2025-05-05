cmake_minimum_required(VERSION 3.20)

project(
    ${CMAKE_PROJECT_NAME}Benchmarks
    LANGUAGES CUDA CXX
)

file(GLOB bench_sources "*.cu")

foreach(file ${bench_sources})
    get_filename_component(target ${file} NAME_WE)
    add_executable(${target} ${file})
    target_link_libraries(${target} ${CMAKE_PROJECT_NAME} benchmark::benchmark)
    target_compile_definitions(${target} PRIVATE ENABLE_SPARTA=${ENABLE_SPARTA})
endforeach()
