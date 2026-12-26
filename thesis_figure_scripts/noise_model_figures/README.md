# Noise model figure

`./run.sh OUT` writes `sim_xy_fan_vyfit.pdf`: a recorded lap of the physical car (IPZ53, 2026-11-16), and from four points on it the 2 s prediction of the fitted Pacejka model and
16 samples of the noise model (`RandomizedSimulator/vehicle_model`: car disturbances and observation model).

* `rollouts_vs_recording.py`: loads the fitted parameters, simulates both models from the branch points, writes `fan.npz`. Without the files in `data/` it fits them again
  (differential evolution, hours).
* `draw_on_track.py`: draws `fan.npz` over the map.
* `data/`: `fan_vy_fit.json` (car parameters, fitted with a free lateral velocity at the start of each rollout), `fan_vy_fit.json.xy_partial` (noise levels, fitted to the
  position errors), `fan_fit.json` (earlier fit: start values, and the Pacejka model of the CAD scripts for IPZ53), map and raceline of the track.
* Recording: `AnalyseData/PhysicalData/2026_11_16_IPZ53`.
