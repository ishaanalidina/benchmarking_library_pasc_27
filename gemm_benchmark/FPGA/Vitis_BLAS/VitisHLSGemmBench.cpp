#include "VitisHLSGemmBench.h"
#include "VitisHLSGemm.h"
#include <string>
#include <iostream>

int VitisHLSGemmBench(const toml::table& pFileTable)
{
    /**
     * A modified version of the CPUGemmBench function designed around calling a Vitis HLS Gemm instance.
     */

    /// Initialising the GEMM object with all necessary parameters, and running the benchmark with the desired floating-point precision.


    const enum ePrecision& vPrec = evaluatePrecisionFromString(pFileTable["datatype"]["prec"].value_or<std::string>("unknown").c_str());

    if (vPrec == 0)
    {

        VitisHLSGemm<float> vGemm(pFileTable, vPrec);
        vGemm.initialise();
        vGemm.solve();
        vGemm.finalise();

    } else 
    {
        throw std::logic_error("This precision setting is not currently available.");
    }

    return 0;
}

