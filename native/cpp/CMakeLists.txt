cmake_minimum_required(VERSION 3.18)
project(neuralpy_cpu LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

find_package(OpenMP QUIET)

pybind11_add_module(_neuralpy_cpu
  src/cpu/blas.cpp
  src/cpu/kernels.cpp
  src/cpu/bindings.cpp
)

target_include_directories(_neuralpy_cpu PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(OpenMP_CXX_FOUND)
  target_link_libraries(_neuralpy_cpu PRIVATE OpenMP::OpenMP_CXX)
  target_compile_definitions(_neuralpy_cpu PRIVATE NEURALPY_HAS_OPENMP=1)
  message(STATUS "NeuralPy CPU engine: OpenMP enabled")
else()
  message(STATUS "NeuralPy CPU engine: built without OpenMP (single-threaded elementwise kernels)")
endif()

target_link_libraries(_neuralpy_cpu PRIVATE ${CMAKE_DL_LIBS})
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(_neuralpy_cpu PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)
endif()
