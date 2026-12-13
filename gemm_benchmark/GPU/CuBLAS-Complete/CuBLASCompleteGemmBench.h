#ifndef CUBLAS_GEMM_BENCH_H
#define CUBLAS_GEMM_BENCH_H

#include <toml++/toml.h>


int CuBLASCompleteGemmBench(const toml::table& pFileTable);

#endif