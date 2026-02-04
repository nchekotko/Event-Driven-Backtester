cmake_minimum_required(VERSION 3.18)
project(backtester_cpp_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Find Python and pybind11
find_package(Python COMPONENTS Interpreter Development REQUIRED)

# Try to find pybind11 via pip installation
execute_process(
    COMMAND ${Python_EXECUTABLE} -c "import pybind11; print(pybind11.get_cmake_dir())"
    OUTPUT_VARIABLE pybind11_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
)

if(pybind11_DIR)
    list(APPEND CMAKE_PREFIX_PATH "${pybind11_DIR}")
endif()

find_package(pybind11 CONFIG REQUIRED)

# Order book module
pybind11_add_module(_cpp_orderbook
    src/orderbook.cpp
    src/bindings.cpp
)

target_include_directories(_cpp_orderbook PRIVATE include)

# Compiler-specific optimization flags
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(_cpp_orderbook PRIVATE
        -O3
        -Wall
        -Wextra
        -Wpedantic
    )
    # Architecture-specific optimizations (comment out for portability)
    # target_compile_options(_cpp_orderbook PRIVATE -march=native)
elseif(MSVC)
    target_compile_options(_cpp_orderbook PRIVATE
        /O2
        /W4
    )
endif()

# Install target
install(TARGETS _cpp_orderbook
    LIBRARY DESTINATION native/cpp
    RUNTIME DESTINATION native/cpp
)
