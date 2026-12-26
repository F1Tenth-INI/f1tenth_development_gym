# Map figures

`./run.sh OUT` writes `track_grid_samples_page.pdf` (base maps of every class) and `track_grid_modifications_page.pdf` (one base map per row, one modification per column).

* `track_grid.py`: picks the base maps, generates the instances with the track generator, draws them as vector graphics. Modifications are made stronger than in the normal
  config so that they are visible (`spec_for`), and instances where they are not visible are redrawn (`visible`).
* `spec.py`: `RandomizedSimulator/config/tracks.yaml` with only the wanted modification switched on. **Changing that config changes the figure.**
* `base_map_index_thesis.json`: list of the base maps at the time of the thesis. The random choice of the maps depends on it; four of the listed maps are not in this
  repository (license, see `RandomizedSimulator/base_maps/SOURCES.md`), none of them is in the figures.
