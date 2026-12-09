#!/usr/bin/env bash
# Builds the C++ part of the mppi-cpp controller next to mppi_cpp_planner.py.
#
#   pip install nanobind              # in the Python environment of the gym, once
#   ./build.sh                        # CPU backend (plain C++ threads): macOS, Linux, the car
#   ./build.sh sycl                   # Intel GPU backend, after: source /opt/intel/oneapi/setvars.sh
#   ./build.sh sycl arl-h             # ... also ahead-of-time for Core Ultra 200H (Arc 140T)
#
# Needs cmake and a C++17 compiler (Xcode command line tools on macOS: xcode-select --install).
set -euo pipefail
cd "$(dirname "$0")"
BACKEND="${1:-cpu}"
AOT_DEVICE="${2:-}"

PYTHON="${PYTHON:-$(command -v python || command -v python3)}"
"$PYTHON" -c "import nanobind" 2>/dev/null || { echo "nanobind missing: $PYTHON -m pip install nanobind"; exit 1; }
command -v cmake >/dev/null || { echo "cmake missing (macOS: brew install cmake, or pip install cmake)"; exit 1; }

ARGS=(-DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$PYTHON" -DMPPI_BACKEND="$BACKEND")
command -v ninja >/dev/null && ARGS+=(-G Ninja)
if [ "$BACKEND" = "sycl" ]; then
    command -v icpx >/dev/null || { echo "icpx not found: source oneAPI's setvars.sh first"; exit 1; }
    ARGS+=(-DCMAKE_CXX_COMPILER=icpx -DMPPI_SYCL_AOT_DEVICE="$AOT_DEVICE")
fi

cmake -S cpp -B "cpp/build-$BACKEND" "${ARGS[@]}"
cmake --build "cpp/build-$BACKEND" -j
echo "Built: $(ls "$PWD"/mppi_"$BACKEND"_ext*)"
