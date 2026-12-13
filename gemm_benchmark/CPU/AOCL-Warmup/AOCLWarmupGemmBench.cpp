/**
 @file This file contains the main code used to run a general-element matrix-matrix multiplication benchmark of chosen size on a CPU in serial, with randomised numbers of a chosen precision (float 128, 64, 32, or 16), using 2D matrices of chosen dimensions m, n, and q. The matrix operation being calculated is:
 
 $\mathbf{x} = \mathbf{A}\mathbf{B}, A \in \mathbb{R}^{m x n}, B \in \mathbb{R}^{n x q}, x \in \mathbb{R}^{m x q}$

 The matrix dimensions are chosen to ensure compatibility while allowing for arbitrarily-sized and shaped matrices.

 Note: Throughout this code development, the AERO70011 and AERO50003 Notes by Dr. Chris Cantwell (2025), and the C++ documentation, have been used. Any other references are indicated as appropriate. Previous work by the author involving similar processes have also been used for reference.
*/

#include "AOCLWarmupGemmBench.h"
#include "AOCLWarmupGemm.h"
#include "../../../shared/ePrecision.h"

#include <string>
#include <toml++/toml.h>

/**
* The function used to set up and run the serial CPU GEMM benchmark.  
* @param argc
* @param argv
*/
int AOCLWarmupGemmBench(const toml::table& pFileTable)
{

    const enum ePrecision& vPrec = evaluatePrecisionFromString(pFileTable["datatype"]["prec"].value_or<std::string>("unknown").c_str());

    /// Initialising the GEMM object with all necessary parameters, and running the benchmark with the desired floating-point precision.

    if (vPrec == 1)
    {
		AOCLWarmupGemm<double> vGemm(pFileTable, vPrec);
        vGemm.initialise();
        vGemm.warmup();
        vGemm.solve();
        vGemm.finalise();

    } else if (vPrec == 0)
    {

        AOCLWarmupGemm<float> vGemm(pFileTable, vPrec);
        vGemm.initialise();
        vGemm.warmup();
        vGemm.solve();
        vGemm.finalise();

    } else
    {
        throw std::logic_error("This precision setting is not currently available.");
    }

    return 0;

}


