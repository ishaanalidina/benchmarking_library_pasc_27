set(cpp_src
CuBLASCompleteWarmupGemmBench.cpp
CuBLASCompleteWarmupGemm.cpp)

set(headers
CuBLASCompleteWarmupGemmBench.h
CuBLASCompleteWarmupGemm.h)

add_library(CuBLASCompleteWarmupGemmBench ${cpp_src} ${headers})

set_property(TARGET CuBLASCompleteWarmupGemmBench PROPERTY CXX_STANDARD 23)

target_link_libraries(CuBLASCompleteWarmupGemmBench PRIVATE GemmShared)

find_package(CUDAToolkit REQUIRED)

target_link_libraries(CuBLASCompleteWarmupGemmBench PRIVATE CUDA::toolkit)
target_link_libraries(CuBLASCompleteWarmupGemmBench PRIVATE CUDA::cudart)
target_link_libraries(CuBLASCompleteWarmupGemmBench PRIVATE CUDA::cuda_driver)
target_link_libraries(CuBLASCompleteWarmupGemmBench PRIVATE CUDA::cublas)

