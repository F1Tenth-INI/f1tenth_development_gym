# Identification: fitting the car model to recordings of the physical car

| file | content |
|---|---|
| `recordings.py` | finds and reads the recordings in `AnalyseData/PhysicalData`, resamples them to a true 40 ms grid |
| `fit_real.py` | fits friction, tires, inertia, servo, gains, delays (differential evolution on 1 s rollouts), one fit per session |
| `fit_real3.py` | the same with the lags of the sensors fitted at the same time; `--prior w` pulls the fit towards the car file |

```bash
JAX_PLATFORMS=cpu FIT_CAR=yokomo1_sysid_car_parameters.yml \
    python RandomizedSimulator/identification/fit_real3.py --sessions 2026_11_16_IPZ53 --out fit.json
```
`FIT_CAR` is the car file (in `utilities/car_files`) that the factors are relative to. The output has the fitted parameters and the prediction errors on
held-out parts of the recording. The ranges in `../config/disturbances.yaml` were set by hand from such fits. The noise figure of the thesis fits the noise
levels as well: `thesis_figure_scripts/noise_model_figures`.
