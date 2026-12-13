#include <stdexcept>
#include <string>
#include <toml++/toml.h>
#include <sstream>

#ifdef OPENBLAS_GEMM
    #include "CPU/OpenBLAS/OpenBLASGemmBench.h"
#endif
#ifdef AOCL_GEMM
    #include "CPU/AOCL/AOCLGemmBench.h"
#endif
#ifdef AOCL_WARMUP_GEMM
    #include "CPU/AOCL-Warmup/AOCLWarmupGemmBench.h"
#endif
#ifdef MKL_COMPLETE_GEMM
    #include "CPU/MKL-Complete/MKLCompleteGemmBench.h"
#endif
#ifdef VITIS_BLAS_GEMM
    #include "FPGA/Vitis_BLAS/VitisHLSGemmBench.h"
#endif
#ifdef HIP_COMPLETE_GEMM
    #include "GPU/HIP-Complete/HIPCompleteGemmBench.h"
#endif
#ifdef HIP_BATCHED_UNIFORM_STRIDE_GEMM
    #include "GPU/HIP-Batched-Uniform-Stride/HIPBatchedUniformStrideGemmBench.h"
#endif
#ifdef CUBLAS_COMPLETE_GEMM
    #include "GPU/CuBLAS-Complete/CuBLASCompleteGemmBench.h"
#endif
#ifdef CUBLAS_COMPLETE_WARMUP_GEMM
    #include "GPU/CuBLAS-Complete-with-Warmup/CuBLASCompleteWarmupGemmBench.h"
#endif
#ifdef CUBLAS_BATCHED_UNIFORM_STRIDE_GEMM
    #include "GPU/CuBLAS-Batched-Uniform-Stride/CuBLASBatchedUniformStrideGemmBench.h"
#endif
#ifdef ROCBLAS_COMPLETE_GEMM
    #include "GPU/rocBLAS-Complete/rocBLASCompleteGemmBench.h"
#endif
#ifdef TBD_VALIDATION_GEMM
    #include "GPU/CuBLAS-Complete-Torres-Barrios-Denneulin-Workflow/TBDCompleteReproductionGemmBench.h"
#endif
#ifdef CUBLAS_COMPLETE_MULTI_RUN_GEMM
    #include "GPU/CuBLAS-Complete-Multi-Run/CuBLASCompleteMultiRunGemmBench.h"
#endif

/**
 * The main function for the GEMM benchmark library.
 * @param argc
 * @param argv
 * @return int
 */
int main(int argc, char* argv[])
{

    const std::string vParameterFilePath = bool(argv[1]) ? argv[1] : "./parameters.toml";
    toml::table vFileTable;

    /// Recommended parsing path as seen in the documentation for toml++.

    try
    {

       vFileTable = toml::parse_file(vParameterFilePath);

    } catch (const toml::parse_error& err)
    {

        throw std::logic_error("Toml file " + vParameterFilePath + " has not been successfully parsed.");

    }
    const std::string arch = vFileTable["system"]["arch"].value_or<std::string>("unknown").c_str();

	/// In all cases, the matrices should be created and randomly generated, with the benchmark then called as a kernel for the given architecture.

    if (arch == "OpenBLAS")
    {
        #ifdef OPENBLAS_GEMM
            OpenBLASGemmBench(vFileTable);
        #else
            throw std::logic_error("The OpenBLAS GEMM benchmark has not been compiled");
        #endif

    }
    else if (arch == "AOCL")
    {
        #ifdef AOCL_GEMM
                AOCLGemmBench(vFileTable);
        #else
                throw std::logic_error("The AOCL GEMM benchmark has not been compiled");
        #endif

    }
    else if (arch == "AOCL_Warmup")
    {
        #ifdef AOCL_WARMUP_GEMM
                AOCLWarmupGemmBench(vFileTable);
        #else
                throw std::logic_error("The AOCL GEMM with Warmup benchmark has not been compiled");
        #endif

    }
    else if (arch == "MKL_Complete") {
        #ifdef MKL_COMPLETE_GEMM
                MKLCompleteGemmBench(vFileTable);
        #else
                throw std::logic_error("The MKL Complete GEMM benchmark has not been compiled");
        #endif

    }
    else if (arch == "Vitis_BLAS")
    {
        #ifdef VITIS_BLAS_GEMM
            VitisHLSGemmBench(vFileTable);
        #else
            throw std::logic_error("The Vitis BLAS GEMM benchmark has not been compiled");
        #endif

    } else if (arch == "HIP_Complete") {

        #ifdef HIP_COMPLETE_GEMM
            HIPCompleteGemmBench(vFileTable);
        #else
            throw std::logic_error("The HIP Complete GEMM benchmark has not been compiled");
        #endif

    } else if (arch == "HIP_Batched_Uniform_Stride") {

        #ifdef HIP_BATCHED_UNIFORM_STRIDE_GEMM
                HIPBatchedUniformStrideGemmBench(vFileTable);
        #else
                throw std::logic_error("The HIP Batched Uniform Stride GEMM benchmark has not been compiled");
        #endif

    } else if (arch == "CUBLAS_Complete") {

        #if CUBLAS_COMPLETE_GEMM
            CuBLASCompleteGemmBench(vFileTable);
        #else
            throw std::logic_error("The CuBLAS Complete GEMM benchmark has not been compiled");
        #endif

    } else if (arch == "CUBLAS_Complete_Warmup") {

        #if CUBLAS_COMPLETE_WARMUP_GEMM
                CuBLASCompleteWarmupGemmBench(vFileTable);
        #else
                throw std::logic_error("The CuBLAS Complete GEMM benchmark with warmup has not been compiled");
        #endif


    } else if (arch == "CUBLAS_Batched_Uniform_Stride") {

        #if CUBLAS_BATCHED_UNIFORM_STRIDE_GEMM
            CuBLASBatchedUniformStrideGemmBench(vFileTable);
        #else
            throw std::logic_error("The CuBLAS Batched Uniform Stride GEMM benchmark has not been compiled");
        #endif

    } else if (arch == "ROCBLAS_Complete") {

        #if ROCBLAS_COMPLETE_GEMM
            rocBLASCompleteGemmBench(vFileTable);
        #else
                throw std::logic_error("The rocBLAS Complete GEMM benchmark has not been compiled");
        #endif

    } else if (arch == "TBD_Validation") {

        #if TBD_VALIDATION_GEMM
            TBDCompleteReproductionGemmBench(vFileTable);
        #else
            throw std::logic_error("The TBD Validation workflow has not been compiled");
        #endif


    } else if (arch == "CUBLAS_Complete_Multi_Run") {

        #if CUBLAS_COMPLETE_MULTI_RUN_GEMM
            CuBLASCompleteMultiRunGemmBench(vFileTable);
        #else
            throw std::logic_error("The CuBLAS Complete Multi-Run workflow has not been compiled");
        #endif

    } else {
        throw std::logic_error("No other architectures are currently implemented.");
    }

    return 0;

}
