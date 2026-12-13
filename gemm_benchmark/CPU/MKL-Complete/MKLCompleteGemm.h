#ifndef MKL_COMPLETE_GEMM_H
#define MKL_COMPLETE_GEMM_H

#include "../../GEMMBenchmarkShared/Gemm.h"
#include "../../../shared/ePrecision.h"

#include <string>
#include <array>
#include <chrono>
#include <fstream>
#include <toml++/toml.h>

template<class T>
class MKLCompleteGemm : public Gemm<T>
{

    public:

        MKLCompleteGemm(const toml::table&, const enum ePrecision&);

    protected:

        void v_solve() override;

        void v_finalise() override;

        virtual void v_write_benchmark() override;

        
};

#endif
