# mppi-cad: MPPI (C) over Pacejka + a CAD residual trained live

`Settings.CONTROLLER = 'mppi-cad'`. Settings: `MPPI_CAD_*` in `utilities/Settings.py`.

- `c/mppi.c`: mppi-lite-jax in C (same sampling, cost, weights, horizon 35, 2 Euler substeps, delay queue,
  Pacejka model), vectorized over 16 rollouts, OpenMP threads. Compiled with gcc on first use.
- `c/cad.h`: CAD inference inside the rollouts: after every Pacejka step the correction of yaw rate, v_x, heading
  and body-frame position from the last 3 states (r, v_x, v_y, steering angle + applied commands).
- `cad.py`: torch reference model (= the one-step Gaussian CAD of the thesis experiments: embedding 20, hidden 32,
  temperature 1, AdamW lr 3e-4, leave-one-out NLL, early stopping on 20 % held-out transitions) and the live
  trainer (background thread, warm start, refit every `MPPI_CAD_REFIT_EVERY` transitions, every fit published to C).
- `remote.py`: training on a server instead (`MPPI_CAD_TRAINER = 'server'`): the car streams transitions, the server
  fits (GPU, whole memory) and streams the models back.
      python -m Control_Toolkit_ASF.Controllers.MPPICAD.remote --port 5077 --device cuda      # on the desktop
- `MPPI_CAD_MEMORY = 'auto'`: at start the planner times its control step on the machine it runs on and takes the
  largest memory that keeps a step within `MPPI_CAD_STEP_BUDGET_MS` (20 ms of the 40 ms period).

Check (C vs mppi-lite-jax lockstep, CAD C vs torch, rollouts, timing):

    JAX_PLATFORMS=cpu python -m Control_Toolkit_ASF.Controllers.MPPICAD.check
