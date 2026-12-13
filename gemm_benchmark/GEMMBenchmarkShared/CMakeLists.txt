# Using the X3D2 build configuration for reference.
set(cpp_src
Gemm.cpp
)

set(headers

Gemm.h
)

add_library(GemmShared ${cpp_src} ${headers})

set_property(TARGET GemmShared PROPERTY CXX_STANDARD 23)

target_link_libraries(GemmShared tomlplusplus::tomlplusplus)

target_link_libraries(GemmShared BenchmarkShared)