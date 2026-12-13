#ifndef GEMM_H
#define GEMM_H

#include <string>
#include <chrono>
#include <fstream>
#include <toml++/toml.h>
#include "../../shared/ePrecision.h"
#include "../../shared/Benchmark.h"

/**
 * @class GEMM : This is the base class for all GEMM benchmarks.
 * @tparam T : The data type for the GEMM benchmark being run.
 */
template<class T>
class Gemm : public Benchmark<T>
{

    public:

        Gemm(const toml::table& pFileTable, const enum ePrecision& pPrec);

    protected:

        unsigned int vm;
        unsigned int vn;
        unsigned int vq;
        enum ePrecision vPrec;
        std::chrono::duration<double, std::milli> vTimeRequiredForSolve;

        T* vA;
        T* vB;
        T* vx;

        void v_initialise() override;
        void v_finalise() override;
        void v_write_to_file(const T*, const int&, const int&, const std::string&);
        void v_write_benchmark(std::ofstream&);

};

#endif
