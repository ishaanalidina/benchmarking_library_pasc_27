#ifndef AOCL_WARMUP_GEMM_H
#define AOCL_WARMUP_GEMM_H

#include "../../GEMMBenchmarkShared/Gemm.h"
#include "../../../shared/ePrecision.h"

#include <toml++/toml.h>

template<class T>
class AOCLWarmupGemm : public Gemm<T>
{

    public:

        AOCLWarmupGemm(const toml::table&, const enum ePrecision&);

        inline void warmup() {this->v_warmup();};

    protected:

        void v_warmup();

        void v_solve() override;

        void v_finalise() override;

        void v_write_benchmark() override;

        void gemm(const unsigned int& pm, const unsigned int& pn, const unsigned int& pk, const T& pAlpha, T* pA, const unsigned int& pLDA, T* pB, const unsigned int& pLDB, const T& pBeta, T* px, const unsigned int& pLDC );

        
};

#endif
