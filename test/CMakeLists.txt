cmake_minimum_required(VERSION 3.20)

project(
  ${CMAKE_PROJECT_NAME}Tests
  LANGUAGES CUDA CXX
)

find_package(CUDAToolkit REQUIRED)

CPMAddPackage("gh:google/googletest@1.15.2")

include(GoogleTest)

file(GLOB test_sources "*.cpp" "*.cu")

foreach(file ${test_sources})
  get_filename_component(target ${file} NAME_WE)
  add_executable(${target} ${file})
  target_link_libraries(${target} GTest::gtest_main gmock CUDA::cusparse ${CMAKE_PROJECT_NAME})
  gtest_discover_tests(${target})
endforeach()
