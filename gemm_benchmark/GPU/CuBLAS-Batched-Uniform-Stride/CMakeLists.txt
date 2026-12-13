set(cpp_src
        CuBLASBatchedUniformStrideGemmBench.cpp
        CuBLASBatchedUniformStrideGemm.cpp)

set(headers
        CuBLASBatchedUniformStrideGemmBench.h
        CuBLASBatchedUniformStrideGemm.h)

# As seen in ROCm documentation at https://rocm.docs.amd.com/en/latest/conceptual/cmake-packages.html.

add_library(CuBLASBatchedUniformStrideGemmBench ${cpp_src} ${headers})

set_property(TARGET CuBLASBatchedUniformStrideGemmBench PROPERTY CXX_STANDARD 23)

target_link_libraries(CuBLASBatchedUniformStrideGemmBench PRIVATE GemmShared)

target_link_libraries(CuBLASBatchedUniformStrideGemmBench PRIVATE CUDA::toolkit)
target_link_libraries(CuBLASBatchedUniformStrideGemmBench PRIVATE CUDA::cudart)
target_link_libraries(CuBLASBatchedUniformStrideGemmBench PRIVATE CUDA::cuda_driver)
target_link_libraries(CuBLASBatchedUniformStrideGemmBench PRIVATE CUDA::cublas)
find_package(CUDAToolkit REQUIRED)

