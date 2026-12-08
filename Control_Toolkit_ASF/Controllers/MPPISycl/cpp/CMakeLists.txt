# Builds the Python module mppi_sycl_ext with Intel oneAPI DPC++ (icpx). See ../build.sh.
cmake_minimum_required(VERSION 3.20)
project(mppi_sycl LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Ahead-of-time compilation for one Intel GPU, e.g. -DMPPI_SYCL_AOT_DEVICE=arl-h (Core Ultra 200H, Arc 140T).
# Saves the JIT compile at startup. The generic SPIR-V is kept, so the module still runs on other devices.
set(MPPI_SYCL_AOT_DEVICE "" CACHE STRING "Intel GPU for ahead-of-time compilation (ocloc device name), empty: JIT only")

find_package(Python 3.9 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
                OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(mppi_sycl_ext NB_STATIC bindings.cpp mppi_sycl.cpp)

set(SYCL_FLAGS -fsycl)
if(MPPI_SYCL_AOT_DEVICE)
  list(APPEND SYCL_FLAGS -fsycl-targets=spir64_gen,spir64 "SHELL:-Xsycl-target-backend=spir64_gen \"-device ${MPPI_SYCL_AOT_DEVICE}\"")
endif()
# precise: same float results as the JAX planner (icpx defaults to fast math)
target_compile_options(mppi_sycl_ext PRIVATE ${SYCL_FLAGS} -fp-model=precise)
target_link_options(mppi_sycl_ext PRIVATE ${SYCL_FLAGS})
target_include_directories(mppi_sycl_ext PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# The module goes next to mppi_sycl_planner.py
set_target_properties(mppi_sycl_ext PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/.."
                                               LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}/..")
