# Using the X3D2 build configuration for reference.

set(cpp_src
VitisHLSGemm.cpp
VitisHLSGemmBench.cpp
)

# Incorporating header files recommended as mentioned in https://developer.mantidproject.org/CMakeBestPractices.html.

set(headers
VitisHLSGemm.h
VitisHLSGemmBench.h
)

add_library(VitisHLSGemmBench ${cpp_src} ${headers})

set_property(TARGET VitisHLSGemmBench PROPERTY CXX_STANDARD 23)

target_link_libraries(VitisHLSGemmBench PRIVATE GemmShared)