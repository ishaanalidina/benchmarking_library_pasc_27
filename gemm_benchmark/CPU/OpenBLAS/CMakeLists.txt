# Using the X3D2 build configuration for reference.

set(cpp_src
        OpenBLASGemm.cpp
        OpenBLASGemmBench.cpp
)

# Incorporating header files recommended as mentioned in https://developer.mantidproject.org/CMakeBestPractices.html.

set(headers

        OpenBLASGemm.h
        OpenBLASGemmBench.h
)

find_package(OpenBLAS REQUIRED)

add_library(OpenBLASGemmBench ${cpp_src} ${headers})

set_property(TARGET OpenBLASGemmBench PROPERTY CXX_STANDARD 23)

target_link_libraries(OpenBLASGemmBench PRIVATE GemmShared)

target_link_libraries(OpenBLASGemmBench PRIVATE openblas)
target_link_libraries(OpenBLASGemmBench PRIVATE gfortran)
