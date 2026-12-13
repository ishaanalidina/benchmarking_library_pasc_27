# Using the X3D2 build configuration for reference.

set(cpp_src
        MKLCompleteGemm.cpp
        MKLCompleteGemmBench.cpp
)

# Incorporating header files recommended as mentioned in https://developer.mantidproject.org/CMakeBestPractices.html.

set(headers

        MKLCompleteGemm.h
        MKLCompleteGemmBench.h
)

# As seen in the OneMKL documentation - https://www.intel.com/content/www/us/en/docs/onemkl/developer-guide-windows/2024-1/cmake-config-for-onemkl.html.

find_package(MKL CONFIG REQUIRED PATHS $ENV{MKLROOT})

add_library(MKLCompleteGemmBench ${cpp_src} ${headers})

set_property(TARGET MKLCompleteGemmBench PROPERTY CXX_STANDARD 23)

target_link_libraries(MKLCompleteGemmBench PRIVATE GemmShared)

target_link_libraries(MKLCompleteGemmBench PRIVATE MKL::MKL)
