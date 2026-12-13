/**
 * @file A file containing a class for the CPU GEMM benchmark. 
 */

 /*
  * A class to initialise and run the CPU GEMM operation.
  */

#include "../../GEMMBenchmarkShared/Gemm.h"
#include "MKLCompleteGemm.h"

#include <string>
#include <cstdlib>
#include <chrono>
#include <iostream>
#include <fstream>
#include <toml++/toml.h>
#include <mkl.h>

template<class T>
MKLCompleteGemm<T>::MKLCompleteGemm(const toml::table& pFileTable, const enum ePrecision& pPrec) : Gemm<T>(pFileTable, pPrec) {}

template< >
void MKLCompleteGemm<double>::v_solve()
{

    const std::chrono::time_point<std::chrono::high_resolution_clock> vStartTime = std::chrono::high_resolution_clock::now();

    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, this->vm, this->vq, this->vn, 1.0, this->vA, this->vm, this->vB, this->vn, 0.0, this->vx, this->vm);

    const std::chrono::time_point<std::chrono::high_resolution_clock> vEndTime = std::chrono::high_resolution_clock::now();

    this->vTimeRequiredForSolve = vEndTime - vStartTime;

    std::cout << "Matrix multiplication complete for double precision, time required: " << this->vTimeRequiredForSolve.count() << " ms" << std::endl;

    this->v_write_benchmark();
    this->v_write_to_file(this->vx, this->vm, this->vq, "x_Matrix");

}

template< >
void MKLCompleteGemm<float>::v_solve()
{

    const std::chrono::time_point<std::chrono::high_resolution_clock> vStartTime = std::chrono::high_resolution_clock::now();

    cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, this->vm, this->vq, this->vn, 1.0f, this->vA, this->vm, this->vB, this->vn, 0.0f, this->vx, this->vm);

    const std::chrono::time_point<std::chrono::high_resolution_clock> vEndTime = std::chrono::high_resolution_clock::now();

    this->vTimeRequiredForSolve = vEndTime - vStartTime;

    std::cout << "Matrix multiplication complete for single-precision, time required: " << this->vTimeRequiredForSolve.count() << " ms" << std::endl;

    this->v_write_benchmark();
    this->v_write_to_file(this->vx, this->vm, this->vq, "x_Matrix");

}

template<class T>
void MKLCompleteGemm<T>::v_write_benchmark()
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
void MKLCompleteGemm<T>::v_finalise()
{

    delete[] this->vA;
    delete[] this->vB;
    delete[] this->vx;

}


#include "./MKLCompleteGemm.tcpp"
