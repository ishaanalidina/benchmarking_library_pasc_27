cmake_minimum_required(VERSION 3.28.3)
message(STATUS "CMAKE BUILD TYPE: ${CMAKE_BUILD_TYPE}")

project(benchmarking_library VERSION 0.0.0)

option(GEMM_BENCHMARK_BUILD "Build the GEMM Benchmark")

# Including the toml++ library from https://marzer.github.io/tomlplusplus/#mainpage-adding-lib.

include(FetchContent)
FetchContent_Declare(
        tomlplusplus
        GIT_REPOSITORY https://github.com/ishaanalidina/tomlplusplus.git
        GIT_TAG 3b8e2389583816bbb50ee7a4bf4ede454d8996ac # The initial attempt at introducing HIP / ROCm support.
)
FetchContent_MakeAvailable(tomlplusplus)

# Indications of how to use generator functions for build types as seen in https://blog.feabhas.com/2021/07/cmake-part-2-release-and-debug-builds/.
# GCC Warning options as seen in https://gcc.gnu.org/onlinedocs/gcc/Warning-Options.html.

add_compile_options($<$<CONFIG:DEBUG>:-Wall>)
add_compile_options($<$<CONFIG:DEBUG>:-Wpedantic>)
add_compile_options($<$<CONFIG:DEBUG>:-Wextra>)
add_compile_options($<$<CONFIG:RELEASE>:-O3>)

add_compile_definitions($<$<CONFIG:DEBUG>:CMAKE_BUILD_DEBUG>)

add_subdirectory(shared)

if (GEMM_BENCHMARK_BUILD)
    add_subdirectory(gemm_benchmark)
endif()