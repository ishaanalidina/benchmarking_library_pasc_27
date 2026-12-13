# Using the X3D2 build configuration for reference.

set(cpp_src
AOCLGemm.cpp
AOCLGemmBench.cpp
)

# Incorporating header files recommended as mentioned in https://developer.mantidproject.org/CMakeBestPractices.html.

set(headers

AOCLGemm.h
AOCLGemmBench.h
)

option(MULTI_THREADED_AOCL_GEMM " Compile the AOCL GEMM benchmark with multi-threading capabilities")

# As seen in prompt with Claude Sonnet 4.6 (2026).

set(BLA_VENDOR AOCL)


add_library(AOCLGemmBench ${cpp_src} ${headers})

set_property(TARGET AOCLGemmBench PROPERTY CXX_STANDARD 23)

target_link_libraries(AOCLGemmBench PRIVATE GemmShared)

target_link_libraries(AOCLGemmBench PRIVATE ${AOCL_LIB})
target_link_libraries(AOCLGemmBench PRIVATE m)

find_library(AOCL_LIB NAMES blis-mt)

if (MULTI_THREADED_AOCL_GEMM)
#    find_library(AOCL_LIB NAMES blis-mt)
    find_package(OpenMP REQUIRED)
else()
    # FIXME: CX3 does not seem to have single-threaded BLIS available.
#    find_library(AOCL_LIB NAMES blis)
    target_link_libraries(AOCLGemmBench PRIVATE pthread)
endif()
