cmake_minimum_required(VERSION 3.24)
project(pagedlm LANGUAGES CXX CUDA)

# RTX 4050 Laptop = Ada, compute capability 8.9.
set(CMAKE_CUDA_ARCHITECTURES 89)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(CUDAToolkit REQUIRED)

set(PAGEDLM_WARNINGS $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>)

# Loader code shared by the binary and the tests.
add_library(pagedlm_core STATIC src/loader.cpp)
target_include_directories(pagedlm_core PUBLIC src)
target_compile_options(pagedlm_core PRIVATE ${PAGEDLM_WARNINGS})

add_executable(pagedlm src/main.cpp)
target_link_libraries(pagedlm PRIVATE pagedlm_core)
target_compile_options(pagedlm PRIVATE ${PAGEDLM_WARNINGS})

# Tests. Run with: ctest --test-dir build --output-on-failure
enable_testing()
add_executable(test_loader tests/test_loader.cpp)
target_link_libraries(test_loader PRIVATE pagedlm_core)
target_compile_options(test_loader PRIVATE ${PAGEDLM_WARNINGS})
add_test(NAME loader_corruption
         COMMAND test_loader ${CMAKE_SOURCE_DIR}/models/gpt2.bin)
set_tests_properties(loader_corruption PROPERTIES SKIP_RETURN_CODE 77)
