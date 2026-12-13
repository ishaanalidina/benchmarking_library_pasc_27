set(cpp_src
TBDCompleteReproductionGemmBench.cpp
TBDCompleteReproductionGemm.cpp)

set(headers
TBDCompleteReproductionGemmBench.h
TBDCompleteReproductionGemm.h)

# As seen in ROCm documentation at https://rocm.docs.amd.com/en/latest/conceptual/cmake-packages.html.

add_library(TBDCompleteReproductionGemmBench ${cpp_src} ${headers})

set_property(TARGET TBDCompleteReproductionGemmBench PROPERTY CXX_STANDARD 23)

target_link_libraries(TBDCompleteReproductionGemmBench PRIVATE GemmShared)

target_link_libraries(TBDCompleteReproductionGemmBench PRIVATE CUDA::toolkit)
target_link_libraries(TBDCompleteReproductionGemmBench PRIVATE CUDA::cudart)
target_link_libraries(TBDCompleteReproductionGemmBench PRIVATE CUDA::cuda_driver)
target_link_libraries(TBDCompleteReproductionGemmBench PRIVATE CUDA::cublas)
find_package(CUDAToolkit REQUIRED)

