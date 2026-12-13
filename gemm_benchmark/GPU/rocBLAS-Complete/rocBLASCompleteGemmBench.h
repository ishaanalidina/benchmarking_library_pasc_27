#ifndef ROCBLAS_COMPLETE_GEMM_BENCH_H
#define ROCBLAS_COMPLETE_GEMM_BENCH_H

#include <toml++/toml.h>


int rocBLASCompleteGemmBench(const toml::table& pFileTable);

#endif