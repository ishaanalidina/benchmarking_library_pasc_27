#ifndef CUBLAS_BATCHED_UNIFORM_STRIDE_H
#define CUBLAS_BATCHED_UNIFORM_STRIDE_H

#include "../../GEMMBenchmarkShared/Gemm.h"
#include "../../../shared/ePrecision.h"

#include <cublas_v2.h>
#include <string>

template<class T>
class CuBLASBatchedUniformStrideGemm : public Gemm<T>
{

    public:

        CuBLASBatchedUniformStrideGemm(const toml::table& pFileTable, const enum ePrecision& pPrec);

    protected:

        void v_solve() override;

        void v_finalise() override;

        virtual void v_write_benchmark() override;

        T* vDA = nullptr;
        T* vDB = nullptr;
        T* vDx = nullptr;

        float vTimeRequiredForSolve = 0.0f;
        float vKernelRuntime = 0.0f;

        long long int vStrideLengthA;
        long long int vStrideLengthB;
        long long int vStrideLengthx;
        int vBatchCount;

    private:

        cublasHandle_t m_handle;

        
};

#endif
