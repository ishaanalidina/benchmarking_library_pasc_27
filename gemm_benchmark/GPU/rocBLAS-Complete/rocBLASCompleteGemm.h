#ifndef ROCBLAS_COMPLETE_GEMM_H
#define ROCBLAS_COMPLETE_GEMM_H

#include "../../GEMMBenchmarkShared/Gemm.h"
#include "../../../shared/ePrecision.h"

#include <rocblas/rocblas.h>

template<class T>
class rocBLASCompleteGemm : public Gemm<T>
{

    public:

        rocBLASCompleteGemm(const toml::table& pFileTable, const enum ePrecision& pPrec);

    protected:

        void v_solve() override;

        void v_finalise() override;

        virtual void v_write_benchmark() override;

        T* vDA = nullptr;
        T* vDB = nullptr;
        T* vDx = nullptr;

        long long int vStrideLengthA;
        long long int vStrideLengthB;
        long long int vStrideLengthx;
        int vBatchCount;

        float vTimeRequiredForSolve;
        float vKernelRuntime;

        bool vBatchedRun;
        bool vUniformStriding;
        
    private:

        rocblas_handle m_handle;

        
};

#endif
