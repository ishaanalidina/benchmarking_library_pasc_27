#ifndef CUBLAS_COMPLETE_WARMUP_GEMM_BENCH_H
#define CUBLAS_COMPLETE_WARMUP_GEMM_BENCH_H

#include <toml++/toml.h>


int CuBLASCompleteWarmupGemmBench(const toml::table& pFileTable);

#endif