#include "./Benchmark.h"
#include <toml++/toml.hpp>

template<class T>
Benchmark<T>::Benchmark(const toml::table& pFileTable)
{

    this->vPrec = evaluatePrecisionFromString(typeid(T).name());

    this->m_fileTable = pFileTable;

}

#include "Benchmark.tcpp"