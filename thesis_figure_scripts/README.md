# Scripts behind the figures of the bachelor thesis

These folders reproduce the CAD, map and noise model figures of the thesis. They are kept as they were used (only paths and names changed): do not build new work on them, use
`Control_Toolkit_ASF/Controllers/MPPICAD` (CAD / MLP) and `RandomizedSimulator` (maps, noise model) instead.

| folder | figure in the thesis (file name there) | command, from the repository root |
|---|---|---|
| `track_generator_figures/` | base map samples (`track_grid_samples_page`) | `thesis_figure_scripts/track_generator_figures/run.sh OUT` |
| | modifications (`track_grid_modifications_page_v2`) | (same command) |
| `noise_model_figures/` | rollouts of the noise model on a recorded lap (`sim_xy_fan_vyfit`) | `thesis_figure_scripts/noise_model_figures/run.sh OUT` |
| `cad_model_figures/` | predictions of the six models (`cad_prediction_points_v7`) | `thesis_figure_scripts/cad_model_figures/run.sh figures OUT` |
| | epistemic uncertainty, CAD against GP (`cad_epistemic_gp_correlation_v2`) | (same command) |
| | table of the prediction errors | (same command, printed) |

`PYTHON=<interpreter>` selects the environment. Needed: numpy, scipy, pandas, matplotlib, pyyaml, jax; maps also numba, opencv, shapely, scikit-image; CAD also torch and
preferably a GPU.

**Checked**: on 2026-12-26 all five figures were regenerated from this branch and compared with the PDFs in the thesis (150 dpi): no pixel differs. The table is
identical as well. Compare again with `python thesis_figure_scripts/compare_with_thesis.py NEW.pdf THESIS.pdf` (other library versions or another GPU can change
single pixels).
