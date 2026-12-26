#!/bin/bash
# ./run.sh [OUT_DIR]: the noise model figure of the thesis, from the saved fits in data/
set -e
OUT=$(realpath -m "${1:-figures}"); mkdir -p "$OUT"; cd "$(dirname "$0")/../.."
export PYTHONNOUSERSITE=${PYTHONNOUSERSITE-1} JAX_PLATFORMS=cpu
# loop of 4 branches of 2 s (FAN_PH = 50 control steps) from second 103.92 + 1 of the recording, noise levels from data/fan_vy_fit.json.xy_partial
FAN_I0=103.92 FAN_SHIFT=1 FAN_XY_PARTIAL=1 FAN_XY=1 FAN_LOOP=1 FAN_PH=50 \
    ${PYTHON:-python} thesis_figure_scripts/noise_model_figures/rollouts_vs_recording.py "$OUT/work" consec xy 5
${PYTHON:-python} thesis_figure_scripts/noise_model_figures/draw_on_track.py "$OUT/work" "$OUT/sim_xy_fan_vyfit"
