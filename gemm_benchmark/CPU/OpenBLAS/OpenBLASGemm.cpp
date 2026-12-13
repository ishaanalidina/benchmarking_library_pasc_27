/**
 * @file A file containing a class for the CPU GEMM benchmark. 
 */

 /*
  * A class to initialise and run the CPU GEMM operation.
  */

#include "./OpenBLASGemm.h"
#include "../../GEMMBenchmarkShared/Gemm.h"
// #include <stdfloat>
#include "OpenBLASGemm.h"

#include <string>
#include <cstdlib>
#include <chrono>
#include <iostream>
#include <fstream>
#include <toml++/toml.h>
// #include <format>

#define F77NAME(x) x##_
extern "C"
{

    /// BLAS functions (for single process).

    void F77NAME(dgemm)(const char& transA, const char& transB, const int& m, const int& n, const int& k, const double& alpha, const double* A, const int& lda, const double* B, const int& ldb, const double& beta, double* C, const int& ldc);
    void F77NAME(sgemm)(const char& transA, const char& transB, const int& m, const int& n, const int& k, const float& alpha, const float* A, const int& lda, const float* B, const int& ldb, const float& beta, float* C, const int& ldc);

}


template<class T>
OpenBLASGemm<T>::OpenBLASGemm(const toml::table& pFileTable, const enum ePrecision& pPrec) : Gemm<T>(pFileTable, pPrec) {}

template< >
void OpenBLASGemm<double>::v_solve()
{

    const std::chrono::time_point<std::chrono::high_resolution_clock> vStartTime = std::chrono::high_resolution_clock::now();

    F77NAME(dgemm)('N', 'N', this->vm, this->vq, this->vn, 1.0, this->vA, this->vm, this->vB, this->vn, 0.0, this->vx, this->vm);


    const std::chrono::time_point<std::chrono::high_resolution_clock> vEndTime = std::chrono::high_resolution_clock::now();

    this->vTimeRequiredForSolve = vEndTime - vStartTime;

    std::cout << "Matrix multiplication complete for double precision, time required: " << this->vTimeRequiredForSolve.count() << " ms" << std::endl;

    this->v_write_benchmark();
    this->v_write_to_file(this->vx, this->vm, this->vq, "x_Matrix");

}

template< >
void OpenBLASGemm<float>::v_solve()
{

    const std::chrono::time_point<std::chrono::high_resolution_clock> vStartTime = std::chrono::high_resolution_clock::now();

    F77NAME(sgemm)('N', 'N', this->vm, this->vq, this->vn, 1.0, this->vA, this->vm, this->vB, this->vn, 0.0, this->vx, this->vm);

    const std::chrono::time_point<std::chrono::high_resolution_clock> vEndTime = std::chrono::high_resolution_clock::now();

    this->vTimeRequiredForSolve = vEndTime - vStartTime;

    std::cout << "Matrix multiplication complete for single-precision, time required: " << this->vTimeRequiredForSolve.count() << " ms" << std::endl;

    this->v_write_benchmark();
    this->v_write_to_file(this->vx, this->vm, this->vq, "x_Matrix");

}

template<class T>
void OpenBLASGemm<T>::v_write_benchmark()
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
void OpenBLASGemm<T>::v_finalise()
{

    delete[] this->vA;
    delete[] this->vB;
    delete[] this->vx;

}


#include "./OpenBLASGemm.tcpp"
