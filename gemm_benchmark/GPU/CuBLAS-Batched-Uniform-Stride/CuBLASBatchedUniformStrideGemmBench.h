#ifndef CUBLAS_GEMM_BATCHED_UNIFORM_STRIDE_BENCH_H
#define CUBLAS_GEMM_BATCHED_UNIFORM_STRIDE_BENCH_H

#include <toml++/toml.h>


int CuBLASBatchedUniformStrideGemmBench(const toml::table& pFileTable);

#endif