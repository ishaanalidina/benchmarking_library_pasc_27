#ifndef CUBLAS_COMPLETE_MULTI_RUN_GEMM_H
#define CUBLAS_COMPLETE_MULTI_RUN_GEMM_H

#include "../../GEMMBenchmarkShared/Gemm.h"
#include "../../../shared/ePrecision.h"

#include <cublas_v2.h>

template<class T>
class CuBLASCompleteMultiRunGemm : public Gemm<T>
{

    public:

        CuBLASCompleteMultiRunGemm(const toml::table& pFileTable, const enum ePrecision& pPrec);

    protected:

        void v_initialise() override;

        void v_solve() override;

        void v_finalise() override;

        void v_write_benchmark() override;

        T* vDA = nullptr;
        T* vDB = nullptr;
        T* vDx = nullptr;

        float vTimeRequiredForSolve = 0.0f;
        float vKernelRuntime = 0.0f;

        cublasStatus_t gemm(cublasHandle_t pHandle, unsigned int pm, unsigned int pn, unsigned int pk, T pAlpha, T* pDA, unsigned int pLDA, T* pDB, unsigned int pLDB, T pBeta, T* pDC, unsigned int pLDC);

    private:

        cublasHandle_t m_handle;

        cudaError_t vCudaStatus;

        unsigned int vIt = 0;

        
};

#endif
