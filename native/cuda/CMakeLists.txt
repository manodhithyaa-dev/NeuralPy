cmake_minimum_required(VERSION 3.18)
project(neuralpy_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)
find_package(CUDAToolkit REQUIRED)

pybind11_add_module(_neuralpy_cuda
  src/engine.cu
  src/bindings.cpp
)

target_include_directories(_neuralpy_cuda PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(_neuralpy_cuda PRIVATE CUDA::cudart CUDA::cublas)

if(NOT CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(_neuralpy_cuda PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)
endif()

# Optional rpath so the extension can find libcudart/libcublas without
# LD_LIBRARY_PATH.  The Python loader also preloads these libraries.
if(NEURALPY_CUDA_RPATH)
  set_target_properties(_neuralpy_cuda PROPERTIES
    BUILD_RPATH "${NEURALPY_CUDA_RPATH}"
    INSTALL_RPATH "${NEURALPY_CUDA_RPATH}")
endif()
