#include "VitisHLSGemm.h"
#include <chrono>
#include <iostream>
#include <fstream>

template<class T>
VitisHLSGemm<T>::VitisHLSGemm(const toml::table& pFileTable, const enum ePrecision& pPrec) : Gemm<T>(pFileTable, pPrec) {}

template<class T>
void VitisHLSGemm<T>::v_solve()
{

    const std::chrono::time_point<std::chrono::high_resolution_clock> vStartTime = std::chrono::high_resolution_clock::now();

    for (int i = 0; i < this->vm; i++)
    {
        for (int j = 0; j < this->vn; j++)
        {
            for (int k = 0; k < this->vq; k++)
            {
                this->vx[i * this->vm + k] += this->vA[i * this->vm + j] * this->vB[j * this->vn + k];
            }
        }
    }

    const std::chrono::time_point<std::chrono::high_resolution_clock> vEndTime = std::chrono::high_resolution_clock::now();

    this->vTimeRequiredForSolve = vEndTime - vStartTime;

    std::cout << "Matrix multiplication complete, time required: " << this->vTimeRequiredForSolve << std::endl;

    this->v_write_benchmark();
    this->v_write_to_file(this->vx, this->vm, this->vq, "x_Matrix");

}

template<class T>
void VitisHLSGemm<T>::v_write_benchmark()
{
    std::ofstream vFile("benchmark_run_test");

    if (vFile.good())

    {

        vFile << "Vitis HLS Single FPGA Run with m: " << this->vm << " n: " << this->vn << " q: " << this->vq << " precision: " << this->vPrec << std::endl;
        Gemm<T>::v_write_benchmark(vFile);

    } else {

        std::cout << "File Writing of Benchmark Data Failed." << std::endl;
        return;
    }
}

template<class T>
void VitisHLSGemm<T>::v_finalise()
{
    
}

#include "VitisHLSGemm.tcpp"
