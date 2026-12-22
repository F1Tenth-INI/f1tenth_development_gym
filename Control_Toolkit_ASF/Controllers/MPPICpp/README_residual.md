# mppi-cpp with a learned residual

mppi-cpp can learn the error of its car model while it drives: a small neural network, trained in the background,
corrects every step of every rollout. Details and results: "Learned residual" in [README.md](README.md).

Run everything from the repo root in the `f1t` environment (`PYTHONNOUSERSITE=1` if `~/.local` holds other packages).

## Training

```bash
python run.py --CONTROLLER mppi-cpp --MPPI_CPP_RESIDUAL mlp \
    --MAX_SIM_FREQUENCY 25 \
    --MPPI_CPP_RESIDUAL_SPEED_RAMP "(2.0,0.5,6.0)" \
    --MPPI_CPP_RESIDUAL_SAVE_FILE ExperimentRecordings/residual.pt
```

- `MAX_SIM_FREQUENCY 25`: training runs in real time, so the simulation must too.
- `MPPI_CPP_RESIDUAL_SPEED_RAMP (start, step, end)`: speed limit in m/s, raised with every fit, gone from `end` on.
- `MPPI_CPP_RESIDUAL_SAVE_FILE`: network and training data, written after every fit. An existing file is not
  overwritten unless it is also the load file.
- The first fit comes after about 6 s of driving, then one every 4 s. Plan on 5 to 15 minutes of driving.

To test with a wrong controller model, give the controller another car file; the simulated car keeps its own:

```bash
    --CONTROLLER_CAR_PARAMETER_FILE mismatch_car_parameters.yml
```

### Continue training

Load and save the same file:

```bash
python run.py --CONTROLLER mppi-cpp --MPPI_CPP_RESIDUAL mlp --MAX_SIM_FREQUENCY 25 \
    --MPPI_CPP_RESIDUAL_LOAD_FILE ExperimentRecordings/residual.pt \
    --MPPI_CPP_RESIDUAL_SAVE_FILE ExperimentRecordings/residual.pt
```

## Inference (no learning)

Drive with a trained network as it is: nothing is recorded, trained or saved.

```bash
python run.py --CONTROLLER mppi-cpp --MPPI_CPP_RESIDUAL mlp \
    --MPPI_CPP_RESIDUAL_LOAD_FILE ExperimentRecordings/residual.pt \
    --MPPI_CPP_RESIDUAL_LEARN False
```

No `MAX_SIM_FREQUENCY` is needed here.

## Rules

- Use the same controller model for training and inference: `CONTROLLER_CAR_PARAMETER_FILE`, `FRICTION_FOR_CONTROLLER`,
  `CONTROL_DELAY`, `TIMESTEP_CONTROL`. Loading a file trained over another one is refused.
- The residual needs the cpu backend; `MPPI_CPP_RESIDUAL mlp` selects it.

## Other settings (`utilities/Settings.py`)

| Setting | Default | |
|---|---|---|
| `MPPI_CPP_RESIDUAL_UNCERTAINTY_WEIGHT` | 300 | penalty for plans through states the network has little data for; 0: off |
| `MPPI_CPP_RESIDUAL_SMOOTHING` | True | smooth noisy measured states before training |
| `MPPI_CPP_RESIDUAL_MEMORY` | 20000 | most recent transitions a fit uses (25 per second of driving) |
