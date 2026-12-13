#ifndef BENCHMARK_H
#define BENCHMARK_H

#include <string>
#include <iostream>
#include <toml++/toml.hpp>
#include "ePrecision.h"

/**
 * @class Benchmark : The base class for all benchmarks.
 * @tparam T:
 */
template<class T>
class Benchmark
{

    public:

        Benchmark(const toml::table& pFileTable);

        inline void initialise() {
            this->v_initialise();
            return;
        }

        inline void solve()
        {
            this->v_solve();
            return;
        };

        inline void finalise()
        {
            this->v_finalise();
            return;
        };

    protected:

    virtual void v_initialise() = 0;
    virtual void v_solve() = 0;
    virtual void v_finalise() = 0;
    virtual void v_write_to_file(const T*, const int&, const int&, const std::string&) = 0;
    virtual void v_write_benchmark() = 0;

    toml::table m_fileTable;
    std::string vArch;
    enum ePrecision vPrec;
        

};

#endif /// BENCHMARK_H