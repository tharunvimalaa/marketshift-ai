cmake_minimum_required(VERSION 3.28)
project(marketshift VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(MARKETSHIFT_ASAN "Build with address and undefined-behaviour sanitizers" OFF)
option(MARKETSHIFT_TSAN "Build with the thread sanitizer" OFF)
option(MARKETSHIFT_PYTHON "Build Python bindings" ON)
set(ONNXRUNTIME_ROOT "${CMAKE_SOURCE_DIR}/third_party/onnxruntime" CACHE PATH "ONNX Runtime C++ package")

find_package(ZLIB REQUIRED)
find_package(Threads REQUIRED)

add_library(ms_options INTERFACE)
target_compile_options(ms_options INTERFACE -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion)
if(MARKETSHIFT_ASAN)
  target_compile_options(ms_options INTERFACE -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
  target_link_options(ms_options INTERFACE -fsanitize=address,undefined)
elseif(MARKETSHIFT_TSAN)
  target_compile_options(ms_options INTERFACE -fsanitize=thread)
  target_link_options(ms_options INTERFACE -fsanitize=thread)
endif()

add_library(marketshift_core STATIC
  cpp/src/feature_engine.cpp
  cpp/src/replay_engine.cpp
  cpp/src/csv_reader.cpp
  cpp/src/execution_engine.cpp)
target_include_directories(marketshift_core PUBLIC cpp/include)
target_link_libraries(marketshift_core PUBLIC ZLIB::ZLIB Threads::Threads PRIVATE ms_options)

if(EXISTS "${ONNXRUNTIME_ROOT}/include/onnxruntime_cxx_api.h")
  find_library(ORT_LIB onnxruntime HINTS "${ONNXRUNTIME_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
  add_library(marketshift_inference STATIC cpp/src/inference_engine.cpp)
  target_include_directories(marketshift_inference SYSTEM PUBLIC "${ONNXRUNTIME_ROOT}/include")
  target_link_libraries(marketshift_inference PUBLIC marketshift_core "${ORT_LIB}" PRIVATE ms_options)
  set(MS_HAVE_ORT ON)
  set(CMAKE_BUILD_RPATH "${ONNXRUNTIME_ROOT}/lib")
else()
  message(WARNING "ONNX Runtime not found: native inference targets are disabled (run scripts/setup_native.sh)")
endif()

include(FetchContent)
FetchContent_Declare(googletest URL https://github.com/google/googletest/archive/refs/tags/v1.18.0.tar.gz)
FetchContent_Declare(benchmark URL https://github.com/google/benchmark/archive/refs/tags/v1.10.0.tar.gz)
set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest benchmark)

enable_testing()
include(GoogleTest)
file(GLOB MS_TESTS CONFIGURE_DEPENDS cpp/tests/*.cpp)
add_executable(marketshift_tests ${MS_TESTS})
target_link_libraries(marketshift_tests PRIVATE marketshift_core GTest::gtest_main ms_options)
gtest_discover_tests(marketshift_tests)

add_executable(marketshift_bench cpp/benchmarks/bench_engine.cpp)
target_link_libraries(marketshift_bench PRIVATE marketshift_core benchmark::benchmark_main ms_options)

add_executable(marketshift_cli cpp/apps/marketshift_cli.cpp)
set_target_properties(marketshift_cli PROPERTIES OUTPUT_NAME marketshift)
target_link_libraries(marketshift_cli PRIVATE marketshift_core ms_options)
if(MS_HAVE_ORT)
  target_link_libraries(marketshift_cli PRIVATE marketshift_inference)
  target_compile_definitions(marketshift_cli PRIVATE MS_HAVE_ORT=1)
endif()

if(MARKETSHIFT_PYTHON)
  set(PYBIND11_FINDPYTHON ON)
  find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
  execute_process(COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir OUTPUT_VARIABLE pybind11_DIR
                  OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(marketshift_native cpp/bindings/module.cpp)
  target_link_libraries(marketshift_native PRIVATE marketshift_core)
  set_target_properties(marketshift_native PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python")
endif()
