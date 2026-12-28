# mppi-cad: MPPI with a dynamics model that learns while driving (CAD or MLP)

The controller plans with the Pacejka model plus a learned correction. The correction is trained live, from the first minute of driving on, with the
method of the thesis: rollouts of up to 1 s with a floating initial state. Models, losses and default values are those of the thesis.

```
next state = Pacejka step + correction(last 3 states, last 3 applied commands)
```
* **CAD**: a small network embeds the input; the correction is an average of the residuals of similar past transitions (memory of 3000). `1 / kernel sum` is
  its epistemic uncertainty.
* **MLP**: two hidden layers of 128.
* **Floating initial state**: an offset network predicts how far the noisy measured start state is off, in training and while driving.

## Drive and train on the car

1. Choose the model in `config/live_residual.yaml` (`model: cad` or `mlp`).
2. In `utilities/Settings.py`: `CONTROLLER = 'mppi-cad'`, `CONTROLLER_CAR_PARAMETER_FILE` (the car's Pacejka parameters), `CONTROL_DELAY`.
3. Drive (`python run.py`, or the ROS bridge on the car). The controller starts with Pacejka alone, trains in the background, and uses the
   correction after `driving.use_after_s` = 180 s of driving. In the thesis experiment both models needed 2–4 minutes to become better than Pacejka on
   new driving, so do not shorten this without a test. Every 10 s of training a line `[residual] cad: {...}` reports the progress.
4. `files.save` stores the model, `files.load` continues from a stored one (then it is used from the start).

**If the car's computer is too slow**, train on a server and stream the weights to the car:
```bash
python -m Control_Toolkit_ASF.Controllers.MPPICAD.remote --port 5077 --device cuda [--save model.pt] [--load model.pt]     # server
```
and on the car `MPPI_CAD_TRAINER = "server"`, `MPPI_CAD_SERVER_HOST = "<address>"`. If the connection breaks, the car drives on with the last model. The
connection has no authentication: use it in a trusted network only.

**Train on recordings**, as if they were driven now, and see how well the next 30 s are predicted:
```bash
python -m Control_Toolkit_ASF.Controllers.MPPICAD.replay AnalyseData/PhysicalData/2026_01_16/IPZ20_rpgd_slow.csv --model cad --device cpu --save model.pt
```

## Time per control step

512 rollouts of 35 steps on a desktop CPU: CAD with its 3000 transitions takes 18 ms with 8 threads (`MPPI_CAD_THREADS`, default) and 30 ms with 4; the MLP 12 ms with
4. The control period is 40 ms. The memory is always the configured one (`cad.memory`), also on a slower computer: if a step takes longer than 40 ms there, commands
come late. The time is measured and printed at start; if it is too long, use more threads, fewer rollouts (`MPPI_CAD_ROLLOUTS`) or a smaller `cad.memory`. Training needs 0.2–0.4 s (MLP) and 0.3–1.3 s (CAD, growing with
the memory) of 2–4 CPU threads per second of driving; if it falls behind, it makes fewer gradient steps.

## Files

| file | content |
|---|---|
| `config/live_residual.yaml` | model, sizes, training, when it is used; all values explained there |
| `mppi_cad_planner.py` | the controller: states and commands to the trainer, trained models to C |
| `live_trainer.py` | `Learner` (gradient step), `Recording` (data), `LiveTrainer` (once per second of driving) |
| `residual_model.py` | CAD, MLP and offset network, differentiable Pacejka model and rollout (torch) |
| `c/mppi.c`, `c/residual.h` | MPPI (= `mppi-lite-jax`) and the correction in C; compiled with gcc on first use |
| `remote.py`, `replay.py` | training server; training on recordings |
| `check.py` | C against JAX / torch |

## What is the same as in the thesis, what is not

The trainer is the thesis' trainer: `thesis_figure_scripts/cad_model_figures/run.sh check cad` loads the saved thesis model into this code (2 s predictions equal
to 2 µm) and trains it from scratch on the same recording (2 s error 0.42 m, thesis 0.43 m; MLP 0.39 m, thesis 0.41 m).

Different by default: half of every batch is drawn from the last 2 minutes of driving (`training.recent`), so that the model follows slow changes of the car such as grip.
For the training of the thesis set `share: 0`. Median error 2 s ahead right after the training data, minutes 10-17 of the IPZ20 recording (8 seeds): MLP 0.31 m with, 0.33 m without; CAD
0.32 m with, 0.34 m without; Pacejka alone 0.61 m. In the first 2 minutes both are the same.

Different on the car: the Pacejka model is the controller's (`CONTROLLER_CAR_PARAMETER_FILE`), not the model fitted to that recording; the noise levels of the offset
network and the input normalization are fixed numbers in the config instead of being computed from the recording.

After changing something: `JAX_PLATFORMS=cpu python -m Control_Toolkit_ASF.Controllers.MPPICAD.check` must end with `PASS`.
