#!/usr/bin/env bash
# Builds mppi_sycl_ext (the C++/SYCL part of the mppi-sycl controller) next to mppi_sycl_planner.py.
#
# Needs: Intel oneAPI DPC++ compiler (icpx), cmake, and nanobind in the Python environment of the gym:
#   source /opt/intel/oneapi/setvars.sh   # or wherever oneAPI is installed
#   pip install nanobind
#   ./build.sh                   # JIT: the kernels are compiled for the GPU at the first run (cached)
#   ./build.sh arl-h             # also ahead-of-time for Core Ultra 200H (Arc 140T)
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python}"
AOT_DEVICE="${1:-}"

command -v icpx >/dev/null || { echo "icpx not found: source oneAPI's setvars.sh first"; exit 1; }
"$PYTHON" -c "import nanobind" 2>/dev/null || { echo "nanobind missing: $PYTHON -m pip install nanobind"; exit 1; }

GENERATOR=()
command -v ninja >/dev/null && GENERATOR=(-G Ninja)
cmake -S cpp -B cpp/build "${GENERATOR[@]}" -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release \
      -DPython_EXECUTABLE="$(command -v "$PYTHON")" -DMPPI_SYCL_AOT_DEVICE="$AOT_DEVICE"
cmake --build cpp/build -j
echo "Built: $(ls "$PWD"/mppi_sycl_ext*.so)"
