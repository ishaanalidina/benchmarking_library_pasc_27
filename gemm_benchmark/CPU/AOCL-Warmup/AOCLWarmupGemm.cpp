/**
 * @file A file containing a class for the CPU GEMM benchmark. 
 */

 /*
  * A class to initialise and run the CPU GEMM operation.
  */

#include "AOCLWarmupGemm.h"
#include "../../GEMMBenchmarkShared/Gemm.h"
#include <string>
#include <chrono>
#include <iostream>
#include <fstream>
#include <toml++/toml.h>

#define F77NAME(x) x##_
extern "C"
{

    /// BLAS functions (for single process).

    void F77NAME(dgemm)(const char& transA, const char& transB, const int& m, const int& n, const int& k, const double& alpha, const double* A, const int& lda, const double* B, const int& ldb, const double& beta, double* C, const int& ldc);
    void F77NAME(sgemm)(const char& transA, const char& transB, const int& m, const int& n, const int& k, const float& alpha, const float* A, const int& lda, const float* B, const int& ldb, const float& beta, float* C, const int& ldc);

}


template<class T>
AOCLWarmupGemm<T>::AOCLWarmupGemm(const toml::table& pFileTable, const enum ePrecision& pPrec) : Gemm<T>(pFileTable, pPrec) {}

template< >
void AOCLWarmupGemm<float>::gemm(const unsigned int& pm, const unsigned int& pn, const unsigned int& pk, const float& pAlpha, float* pA, const unsigned int& pLDA, float* pB, const unsigned int& pLDB, const float& pBeta, float* px, const unsigned int& pLDC) {
    F77NAME(sgemm)('N', 'N', pm, pn, pk, pAlpha, pA, pLDA, pB, pLDB, pBeta, px, pLDC);
}

template< >
void AOCLWarmupGemm<double>::gemm(const unsigned int& pm, const unsigned int& pn, const unsigned int& pk, const double& pAlpha, double* pA, const unsigned int& pLDA, double* pB, const unsigned int& pLDB, const double& pBeta, double* px, const unsigned int& pLDC ) {
    F77NAME(dgemm)('N', 'N', pm, pn, pk, pAlpha, pA, pLDA, pB, pLDB, pBeta, px, pLDC);
}

template<class T>
void AOCLWarmupGemm<T>::v_warmup() {

    /// size_t vDim = std::max(this->vm, std::max(this->vn, this->vq));
    size_t vDim = 32;
    size_t vDimSquared = vDim * vDim;

    T* vAWarmup = new T[vDimSquared];
    T* vBWarmup = new T[vDimSquared];
    T* vxWarmup = new T[vDimSquared];

    for (unsigned int i = 0; i < vDimSquared; i++) {

        vAWarmup[i] = (T)std::rand() / (T)std::rand();
        vBWarmup[i] = (T)std::rand() / (T)std::rand();
        vxWarmup[i] = (T)(0);
    }

    this->gemm(vDim, vDim, vDim, (T)1.0, vAWarmup, vDim, vBWarmup, vDim, (T)0.0, vxWarmup, vDim);

    delete[] vAWarmup;
    delete[] vBWarmup;
    delete[] vxWarmup;

}

template<class T>
void AOCLWarmupGemm<T>::v_solve()
{

    const std::chrono::time_point<std::chrono::high_resolution_clock> vStartTime = std::chrono::high_resolution_clock::now();

    this->gemm(this->vm, this->vq, this->vn, 1.0, this->vA, this->vm, this->vB, this->vn, 0.0, this->vx, this->vm);

    const std::chrono::time_point<std::chrono::high_resolution_clock> vEndTime = std::chrono::high_resolution_clock::now();

    this->vTimeRequiredForSolve = vEndTime - vStartTime;

    std::cout << "Matrix multiplication complete for precision: " << typeid(T).name() << " , time required: " << this->vTimeRequiredForSolve.count() << " ms" << std::endl;

    this->v_write_benchmark();
    this->v_write_to_file(this->vx, this->vm, this->vq, "x_Matrix");

}

template<class T>
void AOCLWarmupGemm<T>::v_write_benchmark()
{
    std::ofstream vFile("benchmark_run_test");

    if (vFile.good())

    {

        vFile << "CPU Run with m: " << this->vm << " n: " << this->vn << " q: " << this->vq << " precision: " << this->vPrec << std::endl;
        Gemm<T>::v_write_benchmark(vFile);

    } else {

        std::cout << "File Writing of Benchmark Data Failed." << std::endl;
        return;
    }
}

template<class T>
void AOCLWarmupGemm<T>::v_finalise()
{

    delete[] this->vA;
    delete[] this->vB;
    delete[] this->vx;

}


#include "AOCLWarmupGemm.tcpp"
