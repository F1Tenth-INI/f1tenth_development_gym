# Branch `emilio-bachelor-final`: code of the bachelor thesis

What this branch adds to the gym, and where to start. Every folder has a README with commands and explanations.

| I want to ... | go to |
|---|---|
| drive with a model that learns live on the car (CAD or MLP) | [Control_Toolkit_ASF/Controllers/MPPICAD](Control_Toolkit_ASF/Controllers/MPPICAD/README.md), config `config/live_residual.yaml` |
| train on a server while the car drives, or on recordings | same folder, `remote.py`, `replay.py` |
| generate random maps, change the base map distribution or the modifications | [RandomizedSimulator/track_generator](RandomizedSimulator/track_generator/README.md), config `RandomizedSimulator/config/tracks.yaml` |
| simulate cars with realistic disturbances, change noise levels | [RandomizedSimulator/vehicle_model](RandomizedSimulator/vehicle_model/README.md), configs `disturbances.yaml`, `observation.yaml` |
| fit the car model to a recording of the physical car | [RandomizedSimulator/identification](RandomizedSimulator/identification/README.md) |
| reproduce the CAD, map and noise model figures of the thesis | [thesis_figure_scripts](thesis_figure_scripts/README.md) |

## For agents and new contributors

* Run everything from the repository root. Python modules: `python -m RandomizedSimulator....`, `python -m Control_Toolkit_ASF.Controllers.MPPICAD....`
* Change behavior through the YAML files, not the code; pass a copy of a config if the thesis setup should stay intact.
* `thesis_figure_scripts/` is frozen: it documents how the figures were made. Several of its results depend on `RandomizedSimulator/config/*.yaml` and on the recordings in
  `AnalyseData/PhysicalData`; after changing those, the figures no longer match the thesis.
* After changing `MPPICAD`: `JAX_PLATFORMS=cpu python -m Control_Toolkit_ASF.Controllers.MPPICAD.check` (must print `PASS`) and
  `thesis_figure_scripts/cad_model_figures/run.sh check cad` (error on the test stretch about 0.43 m).
* After changing `vehicle_model`: `JAX_PLATFORMS=cpu python -m RandomizedSimulator.vehicle_model.check OUT.png equal` (difference to the gym model below 1e-4).
* The settings of the live controller that are not in its YAML file are `MPPI_CAD_*` in `utilities/Settings.py`.
