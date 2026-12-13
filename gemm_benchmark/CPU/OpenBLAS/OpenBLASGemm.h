#ifndef OPENBLAS_GEMM_H
#define OPENBLAS_GEMM_H

#include "../../GEMMBenchmarkShared/Gemm.h"
#include "../../../shared/ePrecision.h"

#include <string>
#include <array>
#include <chrono>
// #include <stdfloat>
#include <fstream>
#include <toml++/toml.h>

template<class T>
class OpenBLASGemm : public Gemm<T>
{

    public:

        OpenBLASGemm(const toml::table&, const enum ePrecision&);

    protected:

        void v_solve() override;

        void v_finalise() override;

        virtual void v_write_benchmark() override;

        
};

#endif
