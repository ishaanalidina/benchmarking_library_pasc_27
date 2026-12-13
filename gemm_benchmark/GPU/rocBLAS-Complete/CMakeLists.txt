set(cpp_src
        rocBLASCompleteGemmBench.cpp
        rocBLASCompleteGemm.cpp)

set(headers
        rocBLASCompleteGemmBench.h
        rocBLASCompleteGemm.h)

# As seen in ROCm documentation at https://rocm.docs.amd.com/en/latest/conceptual/cmake-packages.html.

add_library(rocBLASCompleteGemmBench ${cpp_src} ${headers})

set_property(TARGET rocBLASCompleteGemmBench PROPERTY CXX_STANDARD 23)

target_link_libraries(rocBLASCompleteGemmBench PRIVATE GemmShared)

find_package(hip REQUIRED)
find_package(rocblas REQUIRED)

target_link_libraries(rocBLASCompleteGemmBench PRIVATE hip::host)
target_link_libraries(rocBLASCompleteGemmBench PRIVATE roc::rocblas)

