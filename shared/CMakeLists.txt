set(cpp_src
        Benchmark.cpp
        ePrecision.cpp
)

set(headers
        Benchmark.h
        ePrecision.h
)

add_library(BenchmarkShared ${cpp_src} ${headers})

set_property(TARGET BenchmarkShared PROPERTY CXX_STANDARD 23)

target_link_libraries(BenchmarkShared tomlplusplus::tomlplusplus)