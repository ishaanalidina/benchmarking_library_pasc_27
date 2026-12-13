/**
 @file This file contains the main code used to run a general-element matrix-matrix multiplication benchmark of chosen size on an NVIDIA GPU using the CuBLAS library, with randomised numbers of a chosen precision (float 64, 32, or 16), using 2D matrices of chosen dimensions m, n, and q. The matrix operation being calculated is:
 
 $\mathbf{x} = \mathbf{A}\mathbf{B}, A \in \mathbb{R}^{m x n}, B \in \mathbb{R}^{n x q}, x \in \mathbb{R}^{m x q}$

 The matrix dimensions are chosen to ensure compatibility while allowing for arbitrarily-sized and shaped matrices.

 Note: Throughout this code development, the AERO70011 and AERO50003 Notes by Dr. Chris Cantwell (2025), and the C++ documentation, have been used. Any other references are indicated as appropriate. Previous work by the author involving similar processes have also been used for reference. The HipBLAS API documentation (and additional HIP/ROCm/CUDA based documentation where appropriate) have also been referenced.
*/


#include "TBDCompleteReproductionGemmBench.h"
#include "TBDCompleteReproductionGemm.h"

#include <iostream>
#include <string>
#include <toml++/toml.h>

/**
* The function used to set up and run the serial CPU GEMM benchmark.  
* @param argc
* @param argv
*/
int TBDCompleteReproductionGemmBench(const toml::table& pFileTable)
{

    TBDCompleteReproductionGemm vGemm(pFileTable);
    vGemm.solve();


    return 0;

}


