set(cpp_src
        HIPCompleteGemmBench.cpp
        HIPCompleteGemm.cpp)

set(headers
        HIPCompleteGemmBench.h
        HIPCompleteGemm.h)

# As seen in ROCm documentation at https://rocm.docs.amd.com/en/latest/conceptual/cmake-packages.html.

add_library(HIPCompleteGemmBench ${cpp_src} ${headers})

set(HIP_GPU_HW nvidia CACHE STRING "Selecting the vendor of the GPU being analysed using the HIP implementation (nvidia or amd).")
set_property(CACHE HIP_GPU_HW PROPERTY STRINGS nvidia amd)

set_property(TARGET HIPCompleteGemmBench PROPERTY CXX_STANDARD 23)

target_link_libraries(HIPCompleteGemmBench PRIVATE GemmShared)

# TODO: Incorporate the ability to set the GPU vendor we are using and configure the appropriate environmental variables.

# As recommended by Claude Sonnet 4.6 (2026), need to ensure to also set the __HIP_PLATFORM_NVIDIA__ definition if using an Nvidia GPU.

if (HIP_GPU_HW MATCHES nvidia)

    add_compile_definitions(__HIP_PLATFORM_NVIDIA__)
    add_compile_definitions(__HIP_PLATFORM_NVCC__)
    target_link_libraries(HIPCompleteGemmBench PRIVATE CUDA::toolkit)
    target_link_libraries(HIPCompleteGemmBench PRIVATE CUDA::cudart)
    target_link_libraries(HIPCompleteGemmBench PRIVATE CUDA::cuda_driver)
    target_link_libraries(HIPCompleteGemmBench PRIVATE CUDA::cublas)
    find_package(CUDAToolkit REQUIRED)
endif()

find_package(hip REQUIRED)
find_package(hipblas REQUIRED)

target_link_libraries(HIPCompleteGemmBench PRIVATE hip::host)
target_link_libraries(HIPCompleteGemmBench PRIVATE roc::hipblas)

set(ENV{HIP_PLATFORM} ${HIP_GPU_HW})