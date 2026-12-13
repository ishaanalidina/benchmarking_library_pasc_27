/**
 * @file A file containing a class for the reproduction of the CuBLAS Complete workflow seen in the code by Torres, Barrios, and Denneulin, 2024.
 *  This code is largely based on a modified sub-set of the code presented in https://github.com/alejandrotorresn/MatMul/tree/main by Torres.
 */

 /*
  * A class to initialise and run the CuBLAS Complete GEMM operation.
  */

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "TBDCompleteReproductionGemm.h"
#include <string>
#include <chrono>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <toml++/toml.h>
#include "../../../shared/ePrecision.h"

TBDCompleteReproductionGemm::TBDCompleteReproductionGemm(const toml::table& pFileTable, const enum ePrecision& pPrec) : Gemm<float>(pFileTable, pPrec) {}

void TBDCompleteReproductionGemm::v_solve()
{

    float vAlpha = 1.0f, vBeta = 0.0f;

    for (const size_t& vDim : vDimSizeList) {

        this->vTimeRequiredForSolve = 0.0;

        size_t vDimSquared = vDim * vDim;

        this->vA = (float *)malloc(vDimSquared * sizeof(float));
        this->vB = (float *)malloc(vDimSquared * sizeof(float));
        this->vx = (float *)malloc(vDimSquared * sizeof(float));

        for (size_t i = 0; i < vDimSquared; i++) {

            this->vA[i] = (float)std::rand() / (float)RAND_MAX;
            this->vB[i] = (float)std::rand() / (float)RAND_MAX;
            this->vx[i] = 0.0f;

        }

        for (unsigned int vIt = 0; vIt < this->vRepeatNum; vIt++) {

            const auto vStartTime = std::chrono::high_resolution_clock::now().time_since_epoch().count();

            cublasCreate(&(this->m_handle));

            cudaMalloc(&this->vDA, sizeof(float) * vDimSquared);
            cudaMalloc(&this->vDB, sizeof(float) * vDimSquared);
            cudaMalloc(&this->vDx, sizeof(float) * vDimSquared);

            cudaMemcpy(this->vDA, this->vA, sizeof(float) * vDimSquared, cudaMemcpyHostToDevice);
            cudaMemcpy(this->vDB, this->vB, sizeof(float) * vDimSquared, cudaMemcpyHostToDevice);
            cudaMemcpy(this->vDx, this->vx, sizeof(float) * vDimSquared, cudaMemcpyHostToDevice);

            cublasSgemm(this->m_handle, CUBLAS_OP_N, CUBLAS_OP_N, vDim, vDim, vDim, &vAlpha, this->vDA, vDim, this->vDB, vDim, &vBeta, this->vDx, vDim);

            cudaDeviceSynchronize();

            cudaMemcpy(this->vx, this->vDx, sizeof(float) * vDimSquared, cudaMemcpyDeviceToHost);

            cublasDestroy(this->m_handle);
            cudaFree(this->vDA);
            cudaFree(this->vDB);
            cudaFree(this->vDx);

            const auto vEndTime = std::chrono::high_resolution_clock::now().time_since_epoch().count();

            std::cout << "Iteration: " << vIt << " Dimension: " << vDim << " Time Required for Solve: " << (double)(vEndTime - vStartTime)/1e+6 << std::endl;

            this->vTimeRequiredForSolve += (double)(vEndTime - vStartTime) / 1e+6;

        }

        this->v_write_to_file(this->vA, vDim, vDim, "A_Matrix_" + std::to_string(vDim));
        this->v_write_to_file(this->vB, vDim, vDim, "B_Matrix_" + std::to_string(vDim));
        this->v_write_to_file(this->vx, vDim, vDim, "x_Matrix_" + std::to_string(vDim));

        delete[] this->vA;
        delete[] this->vB;
        delete[] this->vx;

        std::ofstream vFile("benchmark_run_test_" + std::to_string(vDim) + "_" + std::to_string(vDim) + "_" + std::to_string(vDim));

        if (vFile.good())

        {

            vFile << "TBD Replication Run with m: " << vDim << " n: " << vDim << " q: " << vDim << std::endl;

            vFile << "Average time for solve: " << std::setprecision(std::numeric_limits<float>::max_digits10) << this->vTimeRequiredForSolve / vRepeatNum << " ms" << std::endl;
            vFile.close();

        } else {

            std::cout << "File Writing of Benchmark Data Failed." << std::endl;
            return;
        }

    }

}