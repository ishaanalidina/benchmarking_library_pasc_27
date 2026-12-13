/**
 * @file A file containing a class for the Complete rocBLAS GEMM benchmark.
 */

 /*
  * A class to initialise and run the Complete rocBLAS GEMM operation.
  */

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include "rocBLASCompleteGemm.h"
#include "../../GEMMBenchmarkShared/Gemm.h"
#include <string>
#include <chrono>
#include <iostream>
#include <fstream>
#include <iomanip>

template<class T>
rocBLASCompleteGemm<T>::rocBLASCompleteGemm(const toml::table& pFileTable, const enum ePrecision& pPrec) : Gemm<T>(pFileTable, pPrec) {}

template< >
void rocBLASCompleteGemm<double>::v_solve()
{

    hipError_t vHipStatus;
    hipEvent_t vStartTime, vStopTime, vSolveStartTime, vSolveStopTime;

    hipEventCreate(&vStartTime);
    hipEventCreate(&vStopTime);
    hipEventCreate(&vSolveStartTime);
    hipEventCreate(&vSolveStopTime);

    int vNDevice, vDeviceNum;
    double vAlpha = 1.0, vBeta = 0.0;

    hipEventRecord(vSolveStartTime);

    vHipStatus = hipMalloc(&this->vDA, sizeof(double) * this->vm * this->vn);
    vHipStatus = hipMalloc(&this->vDB, sizeof(double) * this->vn * this->vq);
    vHipStatus = hipMalloc(&this->vDx, sizeof(double) * this->vm * this->vq);

    rocblas_status_ vStatus;

    /// TODO: Incorporate a checking function for the status commands, similar to that seen in the HipBlas example or as seen in the GPU Programming with Kernels course.
    vStatus = rocblas_create_handle(&(this->m_handle));

    vStatus = rocblas_set_matrix(this->vm, this->vn, sizeof(double), this->vA, this->vm, this->vDA, this->vm);
    vStatus = rocblas_set_matrix(this->vn, this->vq, sizeof(double), this->vB, this->vn, this->vDB, this->vn);

    /// FIXME: Non-square matrices and the corresponding leading dimension.
    /// TODO: Extended data types?

    hipEventRecord(vStartTime);

    vStatus = rocblas_dgemm(this->m_handle, rocblas_operation_none, rocblas_operation_none, this->vm, this->vq, this->vn, &vAlpha, this->vDA, this->vm, this->vDB, this->vn, &vBeta, this->vDx, this->vm);

    hipEventRecord(vStopTime);

    vStatus = rocblas_get_matrix(this->vm, this->vq, sizeof(double), this->vDx, this->vm, this->vx, this->vm);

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
void rocBLASCompleteGemm<float>::v_solve()
{

    hipError_t vHipStatus;
    hipEvent_t vStartTime, vStopTime, vSolveStartTime, vSolveStopTime;

    hipEventCreate(&vStartTime);
    hipEventCreate(&vStopTime);
    hipEventCreate(&vSolveStartTime);
    hipEventCreate(&vSolveStopTime);

    int vNDevice, vDeviceNum;
    float vAlpha = 1.0f, vBeta = 0.0f;

    hipEventRecord(vSolveStartTime);

    vHipStatus = hipMalloc(&this->vDA, sizeof(float) * this->vm * this->vn);
    vHipStatus = hipMalloc(&this->vDB, sizeof(float) * this->vn * this->vq);
    vHipStatus = hipMalloc(&this->vDx, sizeof(float) * this->vm * this->vq);

    rocblas_status_ vStatus;

    /// TODO: Incorporate a checking function for the status commands, similar to that seen in the HipBlas example or as seen in the GPU Programming with Kernels course.
    vStatus = rocblas_create_handle(&(this->m_handle));

    vStatus = rocblas_set_matrix(this->vm, this->vn, sizeof(float), this->vA, this->vm, this->vDA, this->vm);
    vStatus = rocblas_set_matrix(this->vn, this->vq, sizeof(float), this->vB, this->vn, this->vDB, this->vn);

    /// FIXME: Non-square matrices and the corresponding leading dimension.
    /// TODO: Extended data types?

    hipEventRecord(vStartTime);

    vStatus = rocblas_sgemm(this->m_handle, rocblas_operation_none, rocblas_operation_none, this->vm, this->vq, this->vn, &vAlpha, this->vDA, this->vm, this->vDB, this->vn, &vBeta, this->vDx, this->vm);

    hipEventRecord(vStopTime);

    vStatus = rocblas_get_matrix(this->vm, this->vq, sizeof(float), this->vDx, this->vm, this->vx, this->vm);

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
void rocBLASCompleteGemm<T>::v_write_benchmark()
{
    std::ofstream vFile("benchmark_run_test");

    if (vFile.good())

    {

        vFile << "GPU Run using rocBLAS (complete) with m: " << this->vm << " n: " << this->vn << " q: " << this->vq << " precision: " << this->vPrec << std::endl;
        vFile << "Wall time for kernel: " << std::setprecision(std::numeric_limits<double>::max_digits10) << this->vKernelRuntime << " ms" << std::endl;
        vFile << "Wall time for solve: " << std::setprecision(std::numeric_limits<double>::max_digits10) << this->vTimeRequiredForSolve << " ms" << std::endl;
        vFile.close();

    } else {

        std::cout << "File Writing of Benchmark Data Failed." << std::endl;
        return;
    }
}

template<class T>
void rocBLASCompleteGemm<T>::v_finalise()
{

    int vStatus = rocblas_destroy_handle(this->m_handle);
    vStatus = hipFree(this->vDA);
    vStatus = hipFree(this->vDB);
    vStatus = hipFree(this->vDx);
    delete[] this->vA;
    delete[] this->vB;
    delete[] this->vx;

}


#include "rocBLASCompleteGemm.tcpp"
