#ifndef TBD_COMPLETE_REPRODUCTION_GEMM_H
#define TBD_COMPLETE_REPRODUCTION_GEMM_H

#include "../../../shared/ePrecision.h"
#include "../../GEMMBenchmarkShared/Gemm.h"

#include <cublas_v2.h>

class TBDCompleteReproductionGemm : public Gemm<float>
{

    public:

        TBDCompleteReproductionGemm(const toml::table& pFileTable, const enum ePrecision& pPrec = ePrecision::f);

        inline void solve() {this->v_solve();}

    protected:

        size_t vDimSizeList[21] = {1024, 112, 128, 2048, 256, 3072, 32, 384, 4096, 48, 512, 5120, 6144, 64, 640, 7168, 768, 80, 8192, 896, 96};

        size_t vRepeatNum = 10;

        const enum ePrecision vPrec = ePrecision::f;

        void v_solve() override;
        void v_finalise() override {};
        void v_write_benchmark() override {};

        float* vDA = nullptr;
        float* vDB = nullptr;
        float* vDx = nullptr;

        double vTimeRequiredForSolve = 0.0;

    private:

        cublasHandle_t m_handle;

        
};

#endif
