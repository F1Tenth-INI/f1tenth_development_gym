#!/bin/bash
# ./run.sh [OUT_DIR]: both map figures of the thesis (page size, colors and scale bars as there)
set -e
OUT=$(realpath -m "${1:-figures}"); mkdir -p "$OUT"; cd "$(dirname "$0")/../.."
export PAGE_H_PT=539 PAGE_FILL=1 SCALE_BAR=1 FRAME_LW=0.7 FRAME_COLOR=black TRACK_COLORS=dark JAX_PLATFORMS=cpu
S=thesis_figure_scripts/track_generator_figures/track_grid.py; N=dark_frame0.7_nice_page
${PYTHON:-python} $S "$OUT" samples && mv "$OUT/track_grid_selected_samples_$N.pdf" "$OUT/track_grid_samples_page.pdf"
${PYTHON:-python} $S "$OUT" same && mv "$OUT/track_grid_selected_$N.pdf" "$OUT/track_grid_modifications_page.pdf"
rm -f "$OUT"/track_grid_selected*
