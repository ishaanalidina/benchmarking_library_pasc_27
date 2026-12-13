set(cpp_src
CuBLASCompleteGemmBench.cpp
CuBLASCompleteGemm.cpp)

set(headers
CuBLASCompleteGemmBench.h
CuBLASCompleteGemm.h)

# As seen in ROCm documentation at https://rocm.docs.amd.com/en/latest/conceptual/cmake-packages.html.

add_library(CuBLASCompleteGemmBench ${cpp_src} ${headers})

set_property(TARGET CuBLASCompleteGemmBench PROPERTY CXX_STANDARD 23)

target_link_libraries(CuBLASCompleteGemmBench PRIVATE GemmShared)

target_link_libraries(CuBLASCompleteGemmBench PRIVATE CUDA::toolkit)
target_link_libraries(CuBLASCompleteGemmBench PRIVATE CUDA::cudart)
target_link_libraries(CuBLASCompleteGemmBench PRIVATE CUDA::cuda_driver)
target_link_libraries(CuBLASCompleteGemmBench PRIVATE CUDA::cublas)
find_package(CUDAToolkit REQUIRED)

