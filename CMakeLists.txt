cmake_minimum_required(VERSION 3.20)
project(openhanddraw_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
execute_process(
    COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE pybind11_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
find_package(pybind11 CONFIG REQUIRED)

# M2 C++17 Vectorizer & Topology Graph Optimizer pybind11 extension
pybind11_add_module(_m2_vectorizer_cpp src/m2_vectorizer.cpp)
target_compile_options(_m2_vectorizer_cpp PRIVATE -O3 -Wall -Wextra)
set_target_properties(_m2_vectorizer_cpp PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/src"
)

# Standalone restricted Linux/Android uinput helper binary (verifies C++17 build on Linux host)
add_executable(ohd_uinput_helper android/native_uinput_helper/ohd_uinput_helper.cpp)
target_compile_options(ohd_uinput_helper PRIVATE -O2 -Wall -Wextra)
set_target_properties(ohd_uinput_helper PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/build/bin"
)
