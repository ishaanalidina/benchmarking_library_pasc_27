set(cpp_src
CuBLASCompleteMultiRunGemm.cpp
CuBLASCompleteMultiRunGemmBench.cpp)

set(headers
CuBLASCompleteMultiRunGemm.h
CuBLASCompleteMultiRunGemmBench.h)

add_library(CuBLASCompleteMultiRunGemmBench ${cpp_src} ${headers})

set_property(TARGET CuBLASCompleteMultiRunGemmBench PROPERTY CXX_STANDARD 23)

target_link_libraries(CuBLASCompleteMultiRunGemmBench PRIVATE GemmShared)

find_package(CUDAToolkit REQUIRED)

target_link_libraries(CuBLASCompleteMultiRunGemmBench PRIVATE CUDA::toolkit)
target_link_libraries(CuBLASCompleteMultiRunGemmBench PRIVATE CUDA::cudart)
target_link_libraries(CuBLASCompleteMultiRunGemmBench PRIVATE CUDA::cuda_driver)
target_link_libraries(CuBLASCompleteMultiRunGemmBench PRIVATE CUDA::cublas)

