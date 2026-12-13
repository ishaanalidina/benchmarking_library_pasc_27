cmake_minimum_required(VERSION 3.28.3)

# Using X3D2 build configuration as a reference as well as the AERO70011 notes by Dr Chris Cantwell.

project(gemmBench2 VERSION 0.1)

option(HIP_COMPLETE_GPU_GEMM "Enable or disable the Complete GPU GEMM benchmark using HIP")
option(HIP_BATCHED_UNIFORM_STRIDE_GPU_GEMM "Enable or disable the batched and uniform strided GPU GEMM benchmark using HIP")
option(CUBLAS_COMPLETE_GPU_GEMM_BENCHMARK_ENABLED "Enable or disable the CuBLAS Complete GEMM benchmark")
option(CUBLAS_COMPLETE_WARMUP_GEMM "Enable or disable the CuBLAS Complete GEMM benchmark WITH warmup")
option(CUBLAS_BATCHED_UNIFORM_STRIDED_GPU_GEMM_BENCHMARK_ENABLED "Enable or disable the CuBLAS Batched GEMM benchmark with uniform strides for each matrix")
option(OPENBLAS_GEMM "Enable or disable the CPU OpenBLAS GEMM benchmark")
option(AOCL_GEMM "Enable or disable the CPU AOCL GEMM benchmark")
option(AOCL_WARMUP_GEMM "Enable or disable the CPU AOCL GEMM with warmup benchmark")
option(VITIS_BLAS_GEMM_BENCHMARK_ENABLED "Enable or disable the Vitis BLAS FPGA GEMM benchmark")
option(ROCBLAS_COMPLETE_GEMM "Enable or disable the rocBLAS Complete GEMM benchmark")
option(MKL_COMPLETE_GEMM "Enable or disable the Intel CPU MKL Complete GEMM benchmark")
option(TBD_VALIDATION_GEMM "Enable or disable the Torres, Barrios, and Denneulin, 2024, validation workflow")
option(CUBLAS_COMPLETE_MULTI_RUN_GEMM "Enable or disable the CuBLAS Complete GEMM benchmark using a multi-run method")

add_subdirectory(GEMMBenchmarkShared)
if (OPENBLAS_GEMM)
    add_subdirectory(CPU/OpenBLAS)
    add_compile_definitions(OPENBLAS_GEMM)
endif()
if (AOCL_GEMM)
    add_subdirectory(CPU/AOCL)
    add_compile_definitions(AOCL_GEMM)
endif()
if (AOCL_WARMUP_GEMM)
    add_subdirectory(CPU/AOCL-Warmup)
    add_compile_definitions(AOCL_WARMUP_GEMM)
endif()
if (MKL_COMPLETE_GEMM)
    add_subdirectory(CPU/MKL-Complete)
    add_compile_definitions(MKL_COMPLETE_GEMM)
endif()
if (VITIS_BLAS_GEMM_BENCHMARK_ENABLED)
    add_subdirectory(FPGA/Vitis_BLAS)
    add_compile_definitions(VITIS_BLAS_GEMM)
endif()
if (HIP_COMPLETE_GPU_GEMM)
    add_subdirectory(GPU/HIP-Complete)
    add_compile_definitions(HIP_COMPLETE_GEMM)
endif()
if (HIP_BATCHED_UNIFORM_STRIDE_GPU_GEMM)
    add_subdirectory(GPU/HIP-Batched-Uniform-Stride)
    add_compile_definitions(HIP_BATCHED_UNIFORM_STRIDE_GEMM)
endif()
if (CUBLAS_COMPLETE_GPU_GEMM_BENCHMARK_ENABLED)
    add_subdirectory(GPU/CuBLAS-Complete)
    add_compile_definitions(CUBLAS_COMPLETE_GEMM)
endif()
if (CUBLAS_COMPLETE_WARMUP_GEMM)
    add_subdirectory(GPU/CuBLAS-Complete-with-Warmup)
    add_compile_definitions(CUBLAS_COMPLETE_WARMUP_GEMM)
endif()
if (CUBLAS_BATCHED_UNIFORM_STRIDED_GPU_GEMM_BENCHMARK_ENABLED)
    add_subdirectory(GPU/CuBLAS-Batched-Uniform-Stride)
    add_compile_definitions(CUBLAS_BATCHED_UNIFORM_STRIDE_GEMM)
endif()
if (ROCBLAS_COMPLETE_GEMM)
    add_subdirectory(GPU/rocBLAS-Complete)
    add_compile_definitions(ROCBLAS_COMPLETE_GEMM)
endif()
if (TBD_VALIDATION_GEMM)
    add_subdirectory(GPU/CuBLAS-Complete-Torres-Barrios-Denneulin-Workflow)
    add_compile_definitions(TBD_VALIDATION_GEMM)
endif()
if (CUBLAS_COMPLETE_MULTI_RUN_GEMM)
    add_subdirectory(GPU/CuBLAS-Complete-Multi-Run)
    add_compile_definitions(CUBLAS_COMPLETE_MULTI_RUN_GEMM)
endif()

add_executable(gemmBench gemmBench.cpp)

set_property(TARGET gemmBench PROPERTY CXX_STANDARD 23)

# Linking the shared library.

target_link_libraries(gemmBench PRIVATE GemmShared)

# Linking the CPU benchmark library.

if (OPENBLAS_GEMM)
    target_link_libraries(gemmBench PRIVATE OpenBLASGemmBench)
endif()

if (AOCL_GEMM)
    target_link_libraries(gemmBench PRIVATE AOCLGemmBench)
endif()

if (AOCL_WARMUP_GEMM)
    target_link_libraries(gemmBench PRIVATE AOCLWarmupGemmBench)
endif()

if (MKL_COMPLETE_GEMM)
    target_link_libraries(gemmBench PRIVATE MKLCompleteGemmBench)
endif()

# Linking the FPGA benchmark library.

if (VITIS_BLAS_GEMM_BENCHMARK_ENABLED)
    target_link_libraries(gemmBench PRIVATE VitisHLSGemmBench)
endif()

# Linking the HIP benchmark library.

if (HIP_COMPLETE_GPU_GEMM)
    target_link_libraries(gemmBench PRIVATE HIPCompleteGemmBench)
endif()

if (HIP_BATCHED_UNIFORM_STRIDE_GPU_GEMM)
    target_link_libraries(gemmBench PRIVATE HIPBatchedUniformStrideGemmBench)
endif()

if (CUBLAS_COMPLETE_GPU_GEMM_BENCHMARK_ENABLED)
    target_link_libraries(gemmBench PRIVATE CuBLASCompleteGemmBench)
endif()

if (CUBLAS_COMPLETE_WARMUP_GEMM)
    target_link_libraries(gemmBench PRIVATE CuBLASCompleteWarmupGemmBench)
endif()

if (CUBLAS_BATCHED_UNIFORM_STRIDED_GPU_GEMM_BENCHMARK_ENABLED)
    target_link_libraries(gemmBench PRIVATE CuBLASBatchedUniformStrideGemmBench)
endif()

if (ROCBLAS_COMPLETE_GEMM)
    target_link_libraries(gemmBench PRIVATE rocBLASCompleteGemmBench)
endif()

if (TBD_VALIDATION_GEMM)
    target_link_libraries(gemmBench PRIVATE TBDCompleteReproductionGemmBench)
endif()

if (CUBLAS_COMPLETE_MULTI_RUN_GEMM)
    target_link_libraries(gemmBench PRIVATE CuBLASCompleteMultiRunGemmBench)
endif()