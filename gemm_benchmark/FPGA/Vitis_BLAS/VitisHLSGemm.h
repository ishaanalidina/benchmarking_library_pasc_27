#ifndef VITIS_HLS_GEMM_H
#define VITIS_HLS_GEMM_H

#include "../../GEMMBenchmarkShared/Gemm.h"

template<class T>
class VitisHLSGemm : public Gemm<T>
{

    public:

        VitisHLSGemm(const toml::table&, const enum ePrecision&);

    protected:

        void v_solve() override;

        void v_finalise() override;

        virtual void v_write_benchmark() override;

};

#endif
