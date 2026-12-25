# SPDX-License-Identifier: MIT OR Apache-2.0
# Standalone project: the repository root CMakeLists.txt does not include this directory.
cmake_minimum_required(VERSION 3.20)
project(core22_rev4 VERSION 4.0.0 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
option(CORE22_REV4_SANITIZE "Build with ASan and UBSan" OFF)
option(CORE22_REV4_TSAN "Build with ThreadSanitizer" OFF)
add_compile_options(-ffp-contract=off)
if(CORE22_REV4_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
elseif(CORE22_REV4_TSAN)
  add_compile_options(-fsanitize=thread)
  add_link_options(-fsanitize=thread)
endif()
find_package(Threads REQUIRED)

# Rev 4 replaces qc/aad.hpp. qc/mc_asian.hpp is unchanged and comes from core22_aad, so the Rev 4
# directory must stay first in the include order.
add_library(core22_rev4 INTERFACE)
target_include_directories(core22_rev4 INTERFACE include ../core22_aad/include)
target_link_libraries(core22_rev4 INTERFACE Threads::Threads)

enable_testing()
set(WARN -Wall -Wextra -Werror -Wno-unknown-pragmas)
set(REV3 ${CMAKE_CURRENT_SOURCE_DIR}/../docs/core22_rev3_sota/package/wstiger-cpp-kernels)

add_executable(test_aad tests/test_aad.cpp)
target_compile_options(test_aad PRIVATE ${WARN})
target_link_libraries(test_aad core22_rev4)
add_test(NAME aad COMMAND test_aad)

add_executable(test_aad_O0 tests/test_aad.cpp)
target_compile_options(test_aad_O0 PRIVATE ${WARN} -O0)
target_link_libraries(test_aad_O0 core22_rev4)

add_executable(test_aad_rev3 ${REV3}/tests/test_aad.cpp)
target_include_directories(test_aad_rev3 PRIVATE ${REV3}/core22_aad/include)
target_link_libraries(test_aad_rev3 Threads::Threads)

foreach(other test_aad_O0 test_aad_rev3)
  add_test(NAME same_bits_as_${other} COMMAND ${CMAKE_COMMAND}
    -DA=$<TARGET_FILE:test_aad> -DB=$<TARGET_FILE:${other}> -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/same_digest.cmake)
endforeach()

add_executable(test_negative_controls ../tests/test_negative_controls.cpp)
target_compile_definitions(test_negative_controls PRIVATE QC_MC_INTERNAL_TEST_HOOKS)
target_compile_options(test_negative_controls PRIVATE ${WARN})
target_link_libraries(test_negative_controls core22_rev4)
target_include_directories(test_negative_controls PRIVATE ../core21_columnar/include ../core24_sparse/include)
add_test(NAME negative_controls COMMAND test_negative_controls)
