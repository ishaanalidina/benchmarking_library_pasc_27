#ifndef HIP_COMPLETE_GEMM_H
#define HIP_COMPLETE_GEMM_H

#include "../../GEMMBenchmarkShared/Gemm.h"

#include <hipblas/hipblas.h>
#include <toml++/toml.h>

template<class T>
class HIPCompleteGemm : public Gemm<T>
{

    public:

        HIPCompleteGemm(const toml::table& pFileTable, const enum ePrecision& pPrec);

    protected:

        void v_solve() override;

        void v_finalise() override;

        void v_write_benchmark() override;

        T* vDA = nullptr;
        T* vDB = nullptr;
        T* vDx = nullptr;

        float vTimeRequiredForSolve;
        float vKernelRuntime;

    private:

        hipblasHandle_t m_handle;

        
};

#endif
