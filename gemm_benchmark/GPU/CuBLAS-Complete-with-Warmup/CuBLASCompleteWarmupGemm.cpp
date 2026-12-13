/**
 * @file A file containing a class for the CuBLAS GEMM benchmark with no batching.
 */

 /*
  * A class to initialise and run the CuBLAS Complete GEMM operation.
  */

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "CuBLASCompleteWarmupGemm.h"
#include <string>
#include <chrono>
#include <iostream>
#include <fstream>
#include <iomanip>

template<class T>
CuBLASCompleteWarmupGemm<T>::CuBLASCompleteWarmupGemm(const toml::table& pFileTable, const enum ePrecision& pPrec) : Gemm<T>(pFileTable, pPrec)
{

}

/**
 * A function to run a warmup cycle of the GPU case prior to running the actual benchmark study.
 * @return
 */
template<class T>
void CuBLASCompleteWarmupGemm<T>::warmup()
{

    cublasHandle_t vWarmupHandle;

    /// size_t vMaxDim = std::max(this->vq, std::max(this->vm, this->vn));
    size_t vMaxDim = 32;
    size_t vMaxDimSquared = vMaxDim * vMaxDim;

    T* vAWarmup = new T[vMaxDim * vMaxDim];
    T* vBWarmup = new T[vMaxDim * vMaxDim];

    for (unsigned int i = 0; i < vMaxDimSquared; i++)
    {

        /// Adapted random value generation from https://www.geeksforgeeks.org/cpp/generate-a-random-float-number-in-cpp/

        vAWarmup[i] = (T)(std::rand()) / (T)(std::rand());
        vBWarmup[i] = (T)(std::rand()) / (T)(std::rand());

    }

    T* vDAWarmup = nullptr;
    T* vDBWarmup = nullptr;
    T* vDCWarmup = nullptr;

    cublasCreate(&vWarmupHandle);

    cudaMalloc(&vDAWarmup, sizeof(T) * vMaxDimSquared);
    cudaMalloc(&vDBWarmup, sizeof(T) * vMaxDimSquared);
    cudaMalloc(&vDCWarmup, sizeof(T) * vMaxDimSquared);

    cublasSetMatrix(vMaxDim, vMaxDim, sizeof(T), vAWarmup, vMaxDim, vDAWarmup, vMaxDim);
    cublasSetMatrix(vMaxDim, vMaxDim, sizeof(T), vBWarmup, vMaxDim, vDBWarmup, vMaxDim);

    if (std::strcmp(typeid(T).name(), "f")) {
        const float vAlpha = 1.0f, vBeta = 0.0f;
        this->gemm(vWarmupHandle,  vMaxDim, vMaxDim, vMaxDim, vAlpha, vDAWarmup, vMaxDim, vDBWarmup, vMaxDim, vBeta, vDCWarmup, vMaxDim);

    } else if (std::strcmp(typeid(T).name(), "d")) {
        const double vAlpha = 1.0, vBeta = 0.0;
        this->gemm(vWarmupHandle, vMaxDim, vMaxDim, vMaxDim, vAlpha, vDAWarmup, vMaxDim, vDBWarmup, vMaxDim, vBeta, vDCWarmup, vMaxDim);
    }

    cudaDeviceSynchronize();

    cudaFree(vDAWarmup);
    cudaFree(vDBWarmup);
    cudaFree(vDCWarmup);

    cublasDestroy(vWarmupHandle);

    delete[] vAWarmup;
    delete[] vBWarmup;

}

template< >
void CuBLASCompleteWarmupGemm<float>::gemm(cublasHandle_t pHandle, unsigned int pm, unsigned int pn, unsigned int pk, float pAlpha, float* pDA, unsigned int pLDA, float* pDB, unsigned int pLDB, float pBeta, float* pDC, unsigned int pLDC) {

    cublasSgemm(pHandle, CUBLAS_OP_N, CUBLAS_OP_N, pm, pn, pk, &pAlpha, pDA, pLDA, pDB, pLDB, &pBeta, pDC, pLDC);

}

template< >
void CuBLASCompleteWarmupGemm<double>::gemm(cublasHandle_t pHandle, unsigned int pm, unsigned int pn, unsigned int pk, double pAlpha, double* pDA, unsigned int pLDA, double* pDB, unsigned int pLDB, double pBeta, double* pDC, unsigned int pLDC) {

    cublasDgemm(pHandle, CUBLAS_OP_N, CUBLAS_OP_N, pm, pn, pk, &pAlpha, pDA, pLDA, pDB, pLDB, &pBeta, pDC, pLDC);

}

template< >
void CuBLASCompleteWarmupGemm<double>::v_solve()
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
void CuBLASCompleteWarmupGemm<float>::v_solve()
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
void CuBLASCompleteWarmupGemm<T>::v_write_benchmark()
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
void CuBLASCompleteWarmupGemm<T>::v_finalise()
{

    int vStatus = cublasDestroy(this->m_handle);
    vStatus = cudaFree(this->vDA);
    vStatus = cudaFree(this->vDB);
    vStatus = cudaFree(this->vDx);
    delete[] this->vA;
    delete[] this->vB;
    delete[] this->vx;

}


#include "CuBLASCompleteWarmupGemm.tcpp"
