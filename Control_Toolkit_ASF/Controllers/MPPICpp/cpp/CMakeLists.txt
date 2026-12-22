# Builds the Python module of mppi-cpp. See ../build.sh.
#   -DMPPI_BACKEND=cpu  (default): mppi_cpu_ext, plain C++ threads, any C++17 compiler (gcc, clang, Apple clang, MSVC).
#                                  Also has the RPGD planner (rpgd-cpp) and the dual-agent MPPI (mppi-dual-agent).
#   -DMPPI_BACKEND=sycl          : mppi_sycl_ext, Intel GPUs, needs CMAKE_CXX_COMPILER=icpx (Intel oneAPI DPC++)
cmake_minimum_required(VERSION 3.20)
project(mppi_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(MPPI_BACKEND "cpu" CACHE STRING "cpu or sycl")
# SYCL only: ahead-of-time compilation for one Intel GPU, e.g. arl-h (Core Ultra 200H, Arc 140T).
# Saves the JIT compile at startup. The generic SPIR-V is kept, so the module still runs on other devices.
set(MPPI_SYCL_AOT_DEVICE "" CACHE STRING "Intel GPU for ahead-of-time compilation (ocloc device name), empty: JIT only")

find_package(Python 3.9 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
                OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
find_package(nanobind CONFIG REQUIRED)

if(MPPI_BACKEND STREQUAL "sycl")
  set(MODULE mppi_sycl_ext)
  nanobind_add_module(${MODULE} NB_STATIC bindings.cpp mppi_sycl.cpp)
  target_compile_definitions(${MODULE} PRIVATE MPPI_BACKEND_SYCL)
  set(SYCL_FLAGS -fsycl)
  if(MPPI_SYCL_AOT_DEVICE)
    list(APPEND SYCL_FLAGS -fsycl-targets=spir64_gen,spir64 "SHELL:-Xsycl-target-backend=spir64_gen \"-device ${MPPI_SYCL_AOT_DEVICE}\"")
  endif()
  # precise: same float results as the JAX planner (icpx defaults to fast math)
  target_compile_options(${MODULE} PRIVATE ${SYCL_FLAGS} -fp-model=precise)
  target_link_options(${MODULE} PRIVATE ${SYCL_FLAGS})
elseif(MPPI_BACKEND STREQUAL "cpu")
  set(MODULE mppi_cpu_ext)
  nanobind_add_module(${MODULE} NB_STATIC bindings.cpp mppi_cpu.cpp mppi_dual_cpu.cpp rpgd_cpu.cpp)
  find_package(Threads REQUIRED)
  target_link_libraries(${MODULE} PRIVATE Threads::Threads)
  if(NOT MSVC)
    target_compile_options(${MODULE} PRIVATE -O3)
  endif()
else()
  message(FATAL_ERROR "MPPI_BACKEND must be cpu or sycl")
endif()

target_include_directories(${MODULE} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
# The module goes next to mppi_cpp_planner.py
set_target_properties(${MODULE} PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/.."
                                           LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}/..")
