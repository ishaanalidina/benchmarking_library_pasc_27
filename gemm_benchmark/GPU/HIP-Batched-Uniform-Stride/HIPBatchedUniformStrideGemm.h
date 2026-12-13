#ifndef HIP_BATCHED_UNIFORM_STRIDE_GEMM_H
#define HIP_BATCHED_UNIFORM_STRIDE_GEMM_H

#include "../../GEMMBenchmarkShared/Gemm.h"

#include <hipblas/hipblas.h>
#include <toml++/toml.h>

template<class T>
class HIPBatchedUniformStrideGemm : public Gemm<T>
{

    public:

        HIPBatchedUniformStrideGemm(const toml::table& pFileTable, const enum ePrecision& pPrec);

    protected:

        void v_solve() override;

        void v_finalise() override;

        void v_write_benchmark() override;

        T* vDA = nullptr;
        T* vDB = nullptr;
        T* vDx = nullptr;

        hipblasStride vStrideLengthA;
        hipblasStride vStrideLengthB;
        hipblasStride vStrideLengthx;
        int vBatchCount;

        float vTimeRequiredForSolve;
        float vKernelRuntime;

    private:

        hipblasHandle_t m_handle;

        
};

#endif
