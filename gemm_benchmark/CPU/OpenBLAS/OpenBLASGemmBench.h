#ifndef OPENBLAS_GEMM_BENCH_H
#define OPENBLAS_GEMM_BENCH_H

#include <string>
#include <toml++/toml.h>

int OpenBLASGemmBench(const toml::table&);

#endif