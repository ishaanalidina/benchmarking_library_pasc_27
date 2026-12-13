/**
 * @file A file containing a class for the CuBLAS GEMM benchmark with no batching.
 */

 /*
  * A class to initialise and run the CuBLAS Complete GEMM operation.
  */

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "CuBLASCompleteMultiRunGemm.h"
#include <string>
#include <chrono>
#include <iostream>
#include <fstream>
#include <iomanip>

#include "../../../shared/ePrecision.h"

template<class T>
CuBLASCompleteMultiRunGemm<T>::CuBLASCompleteMultiRunGemm(const toml::table& pFileTable, const enum ePrecision& pPrec) : Gemm<T>(pFileTable, pPrec)
{

    this->vA = new T[this->vm * this->vn];
    this->vB = new T[this->vn * this->vq];
    this->vx = new T[this->vm * this->vq];

    vCudaStatus = cudaMalloc(&this->vDA, sizeof(T) * this->vm * this->vn);
    vCudaStatus = cudaMalloc(&this->vDB, sizeof(T) * this->vn * this->vq);
    vCudaStatus = cudaMalloc(&this->vDx, sizeof(T) * this->vm * this->vq);


}

template<class T>
void CuBLASCompleteMultiRunGemm<T>::v_initialise()
{

    this->vIt += 1;

    /// Copied from the standard GEMM class: modified to avoid re-allocation of the vA, vB, and vx matrices and updated the writing out to file to write out the matrices with the necessary iteration number to avoid inadvertent re-writing.

    for (unsigned int i = 0; i < this->vm * this->vn; i++)
    {

        /**
        Adapted random value generation from https://www.geeksforgeeks.org/cpp/generate-a-random-float-number-in-cpp/ with transformation from bounds of [0, RAND_MAX] for each
        individual value to bounds of [-RAND_MAX, RAND_MAX]. With the division between the two values of each given type, these should correspond subsequently to unconstrained values
        of either positive or negative sign of the given type. While this has not been practically seen, it is technically possible that this could lead to a value beyond the bounds
        of the given type. If this is the case, will re-iterate on this value until this is not the case. Do not expect this to occur frequently, but will incl
        */

        /// Type casting for static_cast as seen in https://cplusplus.com/articles/iG3hAqkS/.

        this->vA[i] = static_cast<T>((static_cast<T>(std::rand()) - 0.5 * RAND_MAX) * 2.0) / static_cast<T>((static_cast<T>(std::rand()) - 0.5 * RAND_MAX) * 2.0);
        while (std::isinf(this->vA[i])) {
            std::cerr << "Warning: Infinite value found, re-generating this randomised value in Matrix A." << std::endl;
            this->vA[i] = static_cast<T>((static_cast<T>(std::rand()) - 0.5 * RAND_MAX) * 2.0) / static_cast<T>((static_cast<T>(std::rand()) - 0.5 * RAND_MAX) * 2.0);
        }
    }

    for (unsigned int i = 0; i < this->vn * this->vq; i++)
    {

        this->vB[i] = static_cast<T>((static_cast<T>(std::rand()) - 0.5 * RAND_MAX) * 2.0) / static_cast<T>((static_cast<T>(std::rand()) - 0.5 * RAND_MAX) * 2.0);

        while (std::isinf(this->vB[i])) {
            std::cerr << "Warning: Infinite value found, re-generating this randomised value in Matrix A: " << std::endl;
            this->vB[i] = static_cast<T>((static_cast<T>(std::rand()) - 0.5 * RAND_MAX) * 2.0) / static_cast<T>((static_cast<T>(std::rand()) - 0.5 * RAND_MAX) * 2.0);
        }

    }

    #ifdef CMAKE_BUILD_DEBUG
        std::cout << *std::min_element(this->vA, &this->vA[this->vm * this->vn]) << " " << *std::max_element(this->vA, &this->vA[this->vm * this->vn]) << std::endl;
        std::cout << *std::min_element(this->vB, &this->vB[this->vn * this->vq]) << " " << *std::max_element(this->vB, &this->vB[this->vn * this->vq]) << std::endl;
    #endif


    this->v_write_to_file(this->vA, this->vm, this->vn, "A_Matrix_" + std::to_string(this->vIt));
    this->v_write_to_file(this->vB, this->vn, this->vq, "B_Matrix_" + std::to_string(this->vIt));

}


template< >
cublasStatus_t CuBLASCompleteMultiRunGemm<float>::gemm(cublasHandle_t pHandle, unsigned int pm, unsigned int pn, unsigned int pk, float pAlpha, float* pDA, unsigned int pLDA, float* pDB, unsigned int pLDB, float pBeta, float* pDC, unsigned int pLDC) {

    return cublasSgemm(pHandle, CUBLAS_OP_N, CUBLAS_OP_N, pm, pn, pk, &pAlpha, pDA, pLDA, pDB, pLDB, &pBeta, pDC, pLDC);

}

template< >
cublasStatus_t CuBLASCompleteMultiRunGemm<double>::gemm(cublasHandle_t pHandle, unsigned int pm, unsigned int pn, unsigned int pk, double pAlpha, double* pDA, unsigned int pLDA, double* pDB, unsigned int pLDB, double pBeta, double* pDC, unsigned int pLDC) {

    return cublasDgemm(pHandle, CUBLAS_OP_N, CUBLAS_OP_N, pm, pn, pk, &pAlpha, pDA, pLDA, pDB, pLDB, &pBeta, pDC, pLDC);

}

template<class T>
void CuBLASCompleteMultiRunGemm<T>::v_solve()
{

    cudaDeviceProp vDeviceProp;
    cudaEvent_t vStartTime, vStopTime, vSolveStartTime, vSolveStopTime;
    cublasStatus_t vStatus;

    cudaEventCreate(&vStartTime);
    cudaEventCreate(&vStopTime);
    cudaEventCreate(&vSolveStartTime);
    cudaEventCreate(&vSolveStopTime);

    int vNDevice, vDeviceNum;
    T vAlpha = 1.0, vBeta = 0.0;

    vCudaStatus = cudaGetDeviceCount(&vNDevice);

    vCudaStatus = cudaGetDevice(&vDeviceNum);

    vCudaStatus = cudaGetDeviceProperties(&vDeviceProp, vDeviceNum);

    cudaEventRecord(vSolveStartTime);

    /// TODO: Incorporate a checking function for the status commands, similar to that seen in the HipBlas example or as seen in the GPU Programming with Kernels course.
    vStatus = cublasCreate(&(this->m_handle));

    vStatus = cublasSetMatrix(this->vm, this->vn, sizeof(T), this->vA, this->vm, this->vDA, this->vm);
    vStatus = cublasSetMatrix(this->vn, this->vq, sizeof(T), this->vB, this->vn, this->vDB, this->vn);

    cudaEventRecord(vStartTime);

    vStatus = this->gemm(this->m_handle, this->vm, this->vq, this->vn, vAlpha, this->vDA, this->vm, this->vDB, this->vn, vBeta, this->vDx, this->vm);

    cudaEventRecord(vStopTime);

    vStatus = cublasGetMatrix(this->vm, this->vq, sizeof(T), this->vDx, this->vm, this->vx, this->vm);

    cudaEventRecord(vSolveStopTime);

    cudaEventSynchronize(vSolveStopTime);

    cudaEventElapsedTime(&(this->vKernelRuntime), vStartTime, vStopTime);
    cudaEventElapsedTime(&(this->vTimeRequiredForSolve), vSolveStartTime, vSolveStopTime);

    std::cout << "Matrix multiplication complete for " << evaluateStringFromEPrecision(this->vPrec) << ", time required: " << this->vKernelRuntime << " ms" << std::endl;

    this->v_write_benchmark();
    this->v_write_to_file(this->vx, this->vm, this->vq, "x_Matrix_" + std::to_string(this->vIt));

    cudaEventDestroy(vStartTime);
    cudaEventDestroy(vStopTime);
    cudaEventDestroy(vSolveStartTime);
    cudaEventDestroy(vSolveStopTime);

    vStatus = cublasDestroy(this->m_handle);


}


template<class T>
void CuBLASCompleteMultiRunGemm<T>::v_write_benchmark()
{
    std::ofstream vFile("benchmark_run_test_" + std::to_string(this->vm) + "_" + std::to_string(this->vn) + "_" + std::to_string(this->vq) + "_" + std::to_string(this->vIt));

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
void CuBLASCompleteMultiRunGemm<T>::v_finalise()
{

    vCudaStatus = cudaFree(this->vDA);
    vCudaStatus = cudaFree(this->vDB);
    vCudaStatus = cudaFree(this->vDx);

    Gemm<T>::v_finalise();

}


#include "CuBLASCompleteMultiRunGemm.tcpp"
