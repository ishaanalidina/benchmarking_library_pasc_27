/**
 * @file A file containing a class for the CuBLAS GEMM benchmark with no batching.
 */

 /*
  * A class to initialise and run the CuBLAS Complete GEMM operation.
  */

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "CuBLASCompleteGemm.h"
#include "../../GEMMBenchmarkShared/Gemm.h"
#include <string>
#include <chrono>
#include <iostream>
#include <fstream>
#include <iomanip>

template<class T>
CuBLASCompleteGemm<T>::CuBLASCompleteGemm(const toml::table& pFileTable, const enum ePrecision& pPrec) : Gemm<T>(pFileTable, pPrec)
{

}

template< >
void CuBLASCompleteGemm<double>::v_solve()
{

    cudaError_t vCudaStatus;
    cudaDeviceProp vDeviceProp;
    cudaEvent_t vStartTime, vStopTime, vSolveStartTime, vSolveStopTime;
    cublasStatus_t vStatus;

    cudaEventCreate(&vStartTime);
    cudaEventCreate(&vStopTime);
    cudaEventCreate(&vSolveStartTime);
    cudaEventCreate(&vSolveStopTime);

    int vNDevice, vDeviceNum;
    double vAlpha = 1.0, vBeta = 0.0;

    vCudaStatus = cudaGetDeviceCount(&vNDevice);

    vCudaStatus = cudaGetDevice(&vDeviceNum);

    vCudaStatus = cudaGetDeviceProperties(&vDeviceProp, vDeviceNum);

    cudaEventRecord(vSolveStartTime);

    /// TODO: Incorporate a checking function for the status commands, similar to that seen in the HipBlas example or as seen in the GPU Programming with Kernels course.
    vStatus = cublasCreate(&(this->m_handle));

    vCudaStatus = cudaMalloc(&this->vDA, sizeof(double) * this->vm * this->vn);
    vCudaStatus = cudaMalloc(&this->vDB, sizeof(double) * this->vn * this->vq);
    vCudaStatus = cudaMalloc(&this->vDx, sizeof(double) * this->vm * this->vq);


    vStatus = cublasSetMatrix(this->vm, this->vn, sizeof(double), this->vA, this->vm, this->vDA, this->vm);
    vStatus = cublasSetMatrix(this->vn, this->vq, sizeof(double), this->vB, this->vn, this->vDB, this->vn);

    cudaEventRecord(vStartTime);

    /// TODO: Extended data types?

    vStatus = cublasDgemm(this->m_handle, CUBLAS_OP_N, CUBLAS_OP_N, this->vm, this->vq, this->vn, &vAlpha, this->vDA, this->vm, this->vDB, this->vn, &vBeta, this->vDx, this->vm);

    cudaEventRecord(vStopTime);

    vStatus = cublasGetMatrix(this->vm, this->vq, sizeof(double), this->vDx, this->vm, this->vx, this->vm);

    cudaEventRecord(vSolveStopTime);

    cudaEventSynchronize(vSolveStopTime);

    cudaEventElapsedTime(&(this->vKernelRuntime), vStartTime, vStopTime);
    cudaEventElapsedTime(&(this->vTimeRequiredForSolve), vSolveStartTime, vSolveStopTime);

    std::cout << "Matrix multiplication complete for double-precision, time required: " << this->vKernelRuntime << " ms" << std::endl;

    this->v_write_benchmark();
    this->v_write_to_file(this->vx, this->vm, this->vq, "x_Matrix");

    cudaEventDestroy(vStartTime);
    cudaEventDestroy(vStopTime);
    cudaEventDestroy(vSolveStartTime);
    cudaEventDestroy(vSolveStopTime);

}

/// TODO: Clean up consistent code and try to reduce duplication.

template< >
void CuBLASCompleteGemm<float>::v_solve()
{

    cudaError_t vCudaStatus;
    cudaDeviceProp vDeviceProp;
    cudaEvent_t vStartTime, vStopTime, vSolveStartTime, vSolveStopTime;
    cublasStatus_t vStatus;

    cudaEventCreate(&vStartTime);
    cudaEventCreate(&vStopTime);

    cudaEventCreate(&vSolveStartTime);
    cudaEventCreate(&vSolveStopTime);

    int vNDevice, vDeviceNum;
    float vAlpha = 1.0f, vBeta = 0.0f;

    vCudaStatus = cudaGetDeviceCount(&vNDevice);

    vCudaStatus = cudaGetDevice(&vDeviceNum);

    vCudaStatus = cudaGetDeviceProperties(&vDeviceProp, vDeviceNum);

    cudaEventRecord(vSolveStartTime);

    /// TODO: Incorporate a checking function for the status commands, similar to that seen in the HipBlas example or as seen in the GPU Programming with Kernels course.
    vStatus = cublasCreate(&(this->m_handle));

    vCudaStatus = cudaMalloc(&this->vDA, sizeof(float) * this->vm * this->vn);
    vCudaStatus = cudaMalloc(&this->vDB, sizeof(float) * this->vn * this->vq);
    vCudaStatus = cudaMalloc(&this->vDx, sizeof(float) * this->vm * this->vq);

    vStatus = cublasSetMatrix(this->vm, this->vn, sizeof(float), this->vA, this->vm, this->vDA, this->vm);
    vStatus = cublasSetMatrix(this->vn, this->vq, sizeof(float), this->vB, this->vn, this->vDB, this->vn);

    cudaEventRecord(vStartTime);

    /// TODO: Extended data types?

    vStatus = cublasSgemm(this->m_handle, CUBLAS_OP_N, CUBLAS_OP_N, this->vm, this->vq, this->vn, &vAlpha, this->vDA, this->vm, this->vDB, this->vn, &vBeta, this->vDx, this->vm);

    cudaEventRecord(vStopTime);

    vStatus = cublasGetMatrix(this->vm, this->vq, sizeof(float), this->vDx, this->vm, this->vx, this->vm);

    cudaEventRecord(vSolveStopTime);

    cudaEventSynchronize(vSolveStopTime);
    cudaEventElapsedTime(&(this->vKernelRuntime), vStartTime, vStopTime);
    cudaEventElapsedTime(&(this->vTimeRequiredForSolve), vSolveStartTime, vSolveStopTime);

    std::cout << "Matrix multiplication complete for single-precision, time required: " << this->vKernelRuntime << " ms" << std::endl;

    this->v_write_benchmark();
    this->v_write_to_file(this->vx, this->vm, this->vq, "x_Matrix");

    cudaEventDestroy(vStartTime);
    cudaEventDestroy(vStopTime);
    cudaEventDestroy(vSolveStartTime);
    cudaEventDestroy(vSolveStopTime);

}


template<class T>
void CuBLASCompleteGemm<T>::v_write_benchmark()
{
    std::ofstream vFile("benchmark_run_test");

    if (vFile.good())

    {

        vFile << "GPU Run using CuBLAS (Complete) with m: " << this->vm << " n: " << this->vn << " q: " << this->vq << " precision: " << this->vPrec << std::endl;

        vFile << "Wall time for kernel: " << std::setprecision(std::numeric_limits<float>::max_digits10) << this->vKernelRuntime << " ms" << std::endl;
        vFile << "Wall time for solve: " << std::setprecision(std::numeric_limits<float>::max_digits10) << this->vTimeRequiredForSolve << " ms" << std::endl;
        vFile.close();

    } else {

        std::cout << "File Writing of Benchmark Data Failed." << std::endl;
        return;
    }
}

template<class T>
void CuBLASCompleteGemm<T>::v_finalise()
{

    int vStatus = cublasDestroy(this->m_handle);
    vStatus = cudaFree(this->vDA);
    vStatus = cudaFree(this->vDB);
    vStatus = cudaFree(this->vDx);
    delete[] this->vA;
    delete[] this->vB;
    delete[] this->vx;

}


#include "CuBLASCompleteGemm.tcpp"
