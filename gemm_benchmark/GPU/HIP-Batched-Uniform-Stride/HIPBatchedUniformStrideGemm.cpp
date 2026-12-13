/**
 * @file A file containing a class for the HIP Batched and Uniform Strided GEMM benchmark.
 */

 /*
  * A class to initialise and run the HIP Batched and Uniform Strided GEMM operation.
  */

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include "HIPBatchedUniformStrideGemm.h"
#include "../../../shared/ePrecision.h"
#include <string>
#include <cstdlib>
#include <chrono>
#include <iostream>
#include <fstream>
#include <toml++/toml.h>
#include <iomanip>

template<class T>
HIPBatchedUniformStrideGemm<T>::HIPBatchedUniformStrideGemm(const toml::table& pFileTable, const enum ePrecision& pPrec) : Gemm<T>(pFileTable, pPrec)
{

    this->vBatchCount = pFileTable["GEMM"]["GPU"]["batchCount"].value_or<int>(1);
    this->vStrideLengthA = pFileTable["GEMM"]["GPU"]["strideLengths"][0].value_or<int>(this->vm);
    this->vStrideLengthB = pFileTable["GEMM"]["GPU"]["strideLengths"][1].value_or<int>(this->vn);
    this->vStrideLengthx = pFileTable["GEMM"]["GPU"]["strideLengths"][2].value_or<int>(this->vm);

}

template< >
void HIPBatchedUniformStrideGemm<double>::v_solve()
{

    hipError_t vHipStatus;
    hipEvent_t vStartTime, vStopTime, vSolveStartTime, vSolveStopTime;

    hipEventCreate(&vStartTime);
    hipEventCreate(&vStopTime);
    hipEventCreate(&vSolveStartTime);
    hipEventCreate(&vSolveStopTime);

    int vNDevice, vDeviceNum;
    double vAlpha = 1.0, vBeta = 0.0;

    vHipStatus = hipGetDeviceCount(&vNDevice);

    vHipStatus = hipGetDevice(&vDeviceNum);

    hipEventRecord(vSolveStartTime);

    vHipStatus = hipMalloc(&this->vDA, sizeof(double) * this->vm * this->vn);
    vHipStatus = hipMalloc(&this->vDB, sizeof(double) * this->vn * this->vq);
    vHipStatus = hipMalloc(&this->vDx, sizeof(double) * this->vm * this->vq);

    hipblasStatus_t vStatus;

    /// TODO: Incorporate a checking function for the status commands, similar to that seen in the HipBlas example or as seen in the GPU Programming with Kernels course.
    vStatus = hipblasCreate(&(this->m_handle));

    vStatus = hipblasSetMatrix(this->vm, this->vn, sizeof(double), this->vA, this->vm, this->vDA, this->vm);
    vStatus = hipblasSetMatrix(this->vn, this->vq, sizeof(double), this->vB, this->vn, this->vDB, this->vn);

    hipEventRecord(vStartTime);

    /// FIXME: Non-square matrices and the corresponding leading dimension.
    /// TODO: Extended data types?

    vStatus = hipblasDgemmStridedBatched(this->m_handle, HIPBLAS_OP_N, HIPBLAS_OP_N, this->vm, this->vq, this->vn, &vAlpha, this->vDA, this->vm, this->vStrideLengthA, this->vDB, this->vn, this->vStrideLengthB, &vBeta, this->vDx, this->vm, this->vStrideLengthx, this->vBatchCount);

    hipEventRecord(vStopTime);

    vStatus = hipblasGetMatrix(this->vm, this->vq, sizeof(double), this->vDx, this->vm, this->vx, this->vm);

    hipEventRecord(vSolveStopTime);

    hipEventSynchronize(vSolveStopTime);
    hipEventElapsedTime(&(this->vKernelRuntime), vStartTime, vStopTime);
    hipEventElapsedTime(&(this->vTimeRequiredForSolve), vSolveStartTime, vSolveStopTime);

    std::cout << "Matrix multiplication complete for double-precision, time required: " << this->vKernelRuntime << " ms" << std::endl;

    this->v_write_benchmark();
    this->v_write_to_file(this->vx, this->vm, this->vq, "x_Matrix");

    hipEventDestroy(vStartTime);
    hipEventDestroy(vStopTime);
    hipEventDestroy(vSolveStartTime);
    hipEventDestroy(vSolveStopTime);

}

/// TODO: Clean up consistent code and try to reduce duplication.

template< >
void HIPBatchedUniformStrideGemm<float>::v_solve()
{

    hipError_t vHipStatus;
    hipEvent_t vStartTime, vStopTime, vSolveStartTime, vSolveStopTime;

    hipEventCreate(&vStartTime);
    hipEventCreate(&vStopTime);
    hipEventCreate(&vSolveStartTime);
    hipEventCreate(&vSolveStopTime);

    int vNDevice, vDeviceNum;
    float vAlpha = 1.0f, vBeta = 0.0f;

    vHipStatus = hipGetDeviceCount(&vNDevice);

    vHipStatus = hipGetDevice(&vDeviceNum);

    hipEventRecord(vSolveStartTime);

    vHipStatus = hipMalloc(&this->vDA, sizeof(float) * this->vm * this->vn);
    vHipStatus = hipMalloc(&this->vDB, sizeof(float) * this->vn * this->vq);
    vHipStatus = hipMalloc(&this->vDx, sizeof(float) * this->vm * this->vq);

    hipblasStatus_t vStatus;

    /// TODO: Incorporate a checking function for the status commands, similar to that seen in the HipBlas example or as seen in the GPU Programming with Kernels course.
    vStatus = hipblasCreate(&(this->m_handle));

    vStatus = hipblasSetMatrix(this->vm, this->vn, sizeof(float), this->vA, this->vm, this->vDA, this->vm);
    vStatus = hipblasSetMatrix(this->vn, this->vq, sizeof(float), this->vB, this->vn, this->vDB, this->vn);

    hipEventRecord(vStartTime);

    /// FIXME: Non-square matrices and the corresponding leading dimension.
    /// TODO: Extended data types?

    vStatus = hipblasSgemmStridedBatched(this->m_handle, HIPBLAS_OP_N, HIPBLAS_OP_N, this->vm, this->vq, this->vn, &vAlpha, this->vDA, this->vm, this->vStrideLengthA, this->vDB, this->vn, this->vStrideLengthB, &vBeta, this->vDx, this->vm, this->vStrideLengthx, this->vBatchCount);

    hipEventRecord(vStopTime);

    vStatus = hipblasGetMatrix(this->vm, this->vq, sizeof(float), this->vDx, this->vm, this->vx, this->vm);

    hipEventRecord(vSolveStopTime);

    hipEventSynchronize(vSolveStopTime);
    hipEventElapsedTime(&(this->vKernelRuntime), vStartTime, vStopTime);
    hipEventElapsedTime(&(this->vTimeRequiredForSolve), vSolveStartTime, vSolveStopTime);

    std::cout << "Matrix multiplication complete for single-precision, time required: " << this->vKernelRuntime << " ms" << std::endl;

    this->v_write_benchmark();
    this->v_write_to_file(this->vx, this->vm, this->vq, "x_Matrix");

    hipEventDestroy(vStartTime);
    hipEventDestroy(vStopTime);
    hipEventDestroy(vSolveStartTime);
    hipEventDestroy(vSolveStopTime);

}


template<class T>
void HIPBatchedUniformStrideGemm<T>::v_write_benchmark()
{
    std::ofstream vFile("benchmark_run_test");

    if (vFile.good())

    {

        vFile << "GPU Run using Batched HIP with Uniform with m: " << this->vm << " n: " << this->vn << " q: " << this->vq << " precision: " << this->vPrec << std::endl;
        vFile << "Wall time for kernel: " << std::setprecision(std::numeric_limits<double>::max_digits10) << this->vKernelRuntime << " ms" << std::endl;
        vFile << "Wall time for solve: " << std::setprecision(std::numeric_limits<double>::max_digits10) << this->vTimeRequiredForSolve << " ms" << std::endl;
        vFile.close();

    } else {

        std::cout << "File Writing of Benchmark Data Failed." << std::endl;
        return;
    }
}

template<class T>
void HIPBatchedUniformStrideGemm<T>::v_finalise()
{

    int vStatus = hipblasDestroy(this->m_handle);
    vStatus = hipFree(this->vDA);
    vStatus = hipFree(this->vDB);
    vStatus = hipFree(this->vDx);
    delete[] this->vA;
    delete[] this->vB;
    delete[] this->vx;

}


#include "HIPBatchedUniformStrideGemm.tcpp"
