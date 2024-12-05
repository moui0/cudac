cmake_minimum_required(VERSION 3.20)

project(
  ${CMAKE_PROJECT_NAME}Tests
  LANGUAGES CUDA CXX
)

include(GoogleTest)

file(GLOB test_sources "*.cpp" "*.cu")

foreach(file ${test_sources})
  get_filename_component(target ${file} NAME_WE)
  add_executable(${target} ${file})
  target_link_libraries(${target} GTest::gtest_main ${CMAKE_PROJECT_NAME})
  gtest_discover_tests(${target})
endforeach()
