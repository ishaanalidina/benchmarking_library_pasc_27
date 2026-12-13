/**
 @file This file contains the main code used to run a general-element matrix-matrix multiplication benchmark of chosen size on an NVIDIA GPU using the CuBLAS library, with randomised numbers of a chosen precision (float 64, 32, or 16), using 2D matrices of chosen dimensions m, n, and q. The matrix operation being calculated is:
 
 $\mathbf{x} = \mathbf{A}\mathbf{B}, A \in \mathbb{R}^{m x n}, B \in \mathbb{R}^{n x q}, x \in \mathbb{R}^{m x q}$

 The matrix dimensions are chosen to ensure compatibility while allowing for arbitrarily-sized and shaped matrices.

 Note: Throughout this code development, the AERO70011 and AERO50003 Notes by Dr. Chris Cantwell (2025), and the C++ documentation, have been used. Any other references are indicated as appropriate. Previous work by the author involving similar processes have also been used for reference. The HipBLAS API documentation (and additional HIP/ROCm/CUDA based documentation where appropriate) have also been referenced.
*/


#include "CuBLASCompleteMultiRunGemmBench.h"
#include "CuBLASCompleteMultiRunGemm.h"

#include <string>
#include <toml++/toml.h>

/**
* The function used to set up and run the serial CPU GEMM benchmark.  
* @param argc
* @param argv
*/
int CuBLASCompleteMultiRunGemmBench(const toml::table& pFileTable)
{

    /// Initialising the GEMM object with all necessary parameters, and running the benchmark with the desired floating-point precision.

    const enum ePrecision& vPrec = evaluatePrecisionFromString(pFileTable["datatype"]["prec"].value_or<std::string>("unknown").c_str());
    const size_t vRepeatNum = pFileTable["GEMM"]["multiRun"]["repeatNum"].value_or<size_t>(20);


    if (vPrec == 1)
    {
        CuBLASCompleteMultiRunGemm<double> vGemm(pFileTable, vPrec);
        for (unsigned int i = 0; i < vRepeatNum; i++) {
            vGemm.initialise();
            vGemm.solve();
        }
        vGemm.finalise();

    } else if (vPrec == 0) {
    
        CuBLASCompleteMultiRunGemm<float> vGemm(pFileTable, vPrec);
        for (unsigned int i = 0; i < vRepeatNum; i++) {
            vGemm.initialise();
            vGemm.solve();
        }
        vGemm.finalise();

    } else
    {
        throw std::logic_error("This precision setting is not currently available.");
    }

    return 0;

}


