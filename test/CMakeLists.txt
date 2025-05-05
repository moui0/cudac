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
  target_link_libraries(${target} ${CMAKE_PROJECT_NAME} GTest::gtest_main gmock)
  target_compile_definitions(${target} PRIVATE ENABLE_SPARTA=${ENABLE_SPARTA})
  gtest_discover_tests(${target} DISCOVERY_MODE PRE_TEST)
endforeach()
