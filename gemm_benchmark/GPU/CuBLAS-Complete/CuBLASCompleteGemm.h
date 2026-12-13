#ifndef CUBLAS_COMPLETE_GEMM_H
#define CUBLAS_COMPLETE_GEMM_H

#include "../../GEMMBenchmarkShared/Gemm.h"
#include "../../../shared/ePrecision.h"

#include <cublas_v2.h>
#include <string>

template<class T>
class CuBLASCompleteGemm : public Gemm<T>
{

    public:

        CuBLASCompleteGemm(const toml::table& pFileTable, const enum ePrecision& pPrec);

    protected:

        void v_solve() override;

        void v_finalise() override;

        virtual void v_write_benchmark() override;

        T* vDA = nullptr;
        T* vDB = nullptr;
        T* vDx = nullptr;

        float vTimeRequiredForSolve = 0.0f;
        float vKernelRuntime = 0.0f;

    private:

        cublasHandle_t m_handle;

        
};

#endif
