# SPDX-License-Identifier: MIT OR Apache-2.0
# Standalone project: the repository root CMakeLists.txt does not include this directory.
cmake_minimum_required(VERSION 3.20)
project(core24_qp VERSION 6.14.0 LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
string(REPLACE "-DNDEBUG" "" CMAKE_CXX_FLAGS_RELEASE "-O3")
add_compile_options(-ffp-contract=off -Wall -Wextra)  # results rely on IEEE-754 semantics without contraction
option(CORE24_QP_SANITIZE "Build with ASan and UBSan" OFF)
if(CORE24_QP_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()

add_library(core24_qp SHARED src/core24_qp_capi.cpp)
target_include_directories(core24_qp PUBLIC src PRIVATE include)
add_library(qp_kkt_verify STATIC src/qp_kkt_verify.c)
target_include_directories(qp_kkt_verify PUBLIC src)

enable_testing()
add_executable(test_core24_qp tests/test_core24_qp.cpp)
target_link_libraries(test_core24_qp core24_qp qp_kkt_verify)
add_test(NAME core24_qp COMMAND test_core24_qp)
