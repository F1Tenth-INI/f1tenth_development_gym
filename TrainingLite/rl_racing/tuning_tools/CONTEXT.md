# SAC racing tuning — context handoff (2026-12-09)

Goal: SAC policy on the **new car model** that is as sample-efficient and reliable as `Example-1`
(first lap ≈ 35–40k actor steps, every seed) **and** fast: target ≈ 23 s lap (MPPI-cpp does 22–23 s on
the new car). Training budget per run is fixed at **150k actor steps**. Evaluate every config on
**≥4 seeds** — steps-to-first-lap varies a lot between seeds.

Env: always `PYTHONNOUSERSITE=1`, python `/home/florian/miniconda3/envs/f1t/bin/python`.
Nothing of this work is committed yet (branch `sim-step-speedup`).

## Reference results (laps × median lap time per 25k-step bucket, from score.py)

| run | first lap | 125–150k |
|---|---|---|
| Example-1 (old car, old code) | 40k | 23.3 s |
| Example-1-new (new car, vel factor 0.7, ±3, tanh) | 34k | 26.6 s; inference 25.4–25.7 s |
| same config, 4 more seeds (vel 0.7) | 20/30/31/32k | 24.4–26.0 s |
| vel factor 1.0, ±3 (earlier, 5 seeds) | 59/31/78/32/125k | bimodal (lap times lost) |
| vel factor 0.8, ±3 (4 seeds) | 34/61/47/29k | — |

Example-1-new is "reliable but slow". The user does **not** want vel factor 0.7 anymore (PP / waypoint
speeds only give direction) → use `GLOBAL_WAYPOINT_VEL_FACTOR 1.0`. Inference of a model trained at 0.7 must
be run with `--GLOBAL_WAYPOINT_VEL_FACTOR 0.7` (the planner warns otherwise; crashes at 1.0).

## Batch 10 (vel 1.0, tanh, progress 2.0, ep 2048, UTD 0.5, 150k) — incomplete

| cfg | args | first lap per seed | lap time at end |
|---|---|---|---|
| L | ±5, `SAC_LOWPASS_ALPHA 0.5`, `SAC_W_D_STEERING 0.5` | 79/57/98/99k | 28.2–30.0 s — **worse** |
| P | ±5 | 43/118/50/49k | ~26.4–29 s (P2–P4 were still finishing) |
| T | ±3 (baseline at vel 1.0) | not run | |
| W | ±5, `SAC_W_D_STEERING 0.5` | not run | |

T and W are in `batch10b.txt`: `bash tuning_tools/queue.sh tuning_tools/batch10b.txt 4`.
Score: `python tuning_tools/score.py TrainingLite/rl_racing/models/zz-v-*/learning_metrics.csv TrainingLite/rl_racing/models/Example-1/learning_metrics.csv`.
So far: vel factor 1.0 makes learning slower/less reliable than 0.7, low-pass 0.5 hurts, none reaches 23 s.

Batch 10 final: L 28.2–30.0 s, P 25.7–27.6 s (P4 inference 24.7 s). T/W from batch10b were never run.

## Diagnosis 2026-12-09 (MPPI-cpp vs zz-v-P4 recordings on RCA1)

- New-car physics (211c0b91): friction ellipse `lat_scale = sqrt(1-(a_x/μg)²)` with μ=0.5, and a_x is
  clipped to ±μg = ±4.9 → at the clip there is **zero lateral grip**. With accel_multiplier 2 / brake 3 that is
  reached at cmd > +2.45 or < −1.63 m/s² (policy units at ±3: > 0.82 / < −0.54). Also physical cornering drag
  (−F_yf sin δ / m) on top of curve_resistance_factor 0.4.
- MPPI drives at the ellipse edge (cmd p95 2.43, brakes to −1.3…−1.6, mean grip 0.54). P4 keeps margin
  (mean grip 0.76, barely brakes): loses time at corner entry (brakes early at end of main straight,
  6.6 vs 8.2 m/s) and exit (accelerates later). Mid-corner speeds are equal.
- Raceline vx in corners ≈ 3.3 m/s, MPPI drives ≈ 2.85 → at vel factor 1.0 the PP hint / target speeds in
  the observation are ~15 % too fast in corners (why 0.7 learned more reliably). Raceline-speed lap: 20.5 s.
- Deterministic (inference) lap ≈ 1 s faster than stochastic training laps → exploration noise near the
  (now sharper) grip limit is a suspect for conservatism.

## Batch 11: T = control (vel 1.0, ±3, tanh, progress 2, ep 2048), E = T + `SAC_TARGET_ENTROPY -4`

- T: first lap 69/52/36/66k, end 25.2–26.7 s. E: 60/76/46/88k, 26.0–30.1 s → lower entropy **worse**.
- Runs take ~6 min each (not 40). 4 parallel @ REF_HZ 500: ~1750 env steps/s total, GPU 100 %,
  UTD lags 0.42–0.50. Solo with `REF_HZ=5000`: 764 steps/s, UTD exactly 0.5, 210 s/run → parallel ≈ 2×
  throughput. One learner ≈ 380 grad steps/s, so multi-actor on one model gives no wall-clock gain.
- zz-v-SOLO (same config as T, solo, REF_HZ 5000): first lap 36k, 24.5 s, 36 laps in last bucket — best
  vel-1.0 run so far. Batch 12 = 3 more solo seeds (SOLO2–4) to check if parallel UTD lag hurts.
- Batch 12 result, solo SOLO1–4: first lap 36/40/108/58k, end 24.5/25.0/26.6/25.5 s, 33–37 laps per
  late bucket. vs parallel T: 69/52/36/66k, 25.2–26.7 s, 12–31 laps → solo ≈ 1 s faster and much more
  consistent. **All earlier parallel results (batches ≤ 11) are pessimistic**; compare configs only under
  the same protocol. Use solo (`REF_HZ=5000`, queue MAXPAR 1) for final comparisons.
- Multi-actor: actor throttle floor is 0.25 × REF_HZ *per actor*, so 4 actors at REF_HZ 5000 outrun the
  learner (grad=2048/2048 = SAC_MAX_GRAD_BURST every round, UTD sinks). Use REF_HZ ≈ 200 for 4 actors.
- `SAC_ACTION_DENORM` now accepts `[steer, throttle, brake]` (planner `_to_physical` / `_to_policy_units`).
  Settings default `SAC_LOWPASS_ALPHA` is now 0.7 (user change) → pass `--SAC_LOWPASS_ALPHA 1.0` to match SOLO.
- Batch 13 (solo): A = SOLO config with `--SAC_ACTION_DENORM [0.4,2.3,1.5]` (inside friction ellipse:
  ×2 → 4.6, ×3 → 4.5 m/s² < μg 4.9). Result: first lap 79/43/47/38k, end 26.1/25.0/25.4/24.6 s
  → same as SOLO (no gain).

## 2026-12-09 18:15: user switched yokomo1_car_parameters.yml to the 2026-11-03 sysid fit

Everything above (batches ≤ 13, MPPI 21.9–22.5 s) is on the **old** parameters. New: μ 0.615 (μg 6.0),
brake ×2.3, accel ×1.036, curve_resistance_factor 0, I_z 0.0195, steering lock −0.466/+0.434,
servo_p 21.2, refitted Pacejka. Grip cliff now at brake cmd −2.62 / accel cmd +5.8. Old-car models crash
on it in inference. Ellipse-matched asymmetric range for the new car ≈ `[0.4, 5.5, 2.4]`.

## Things learned

- **Two code regressions** vs Example-1 (both fixed in the working tree):
  1. Commit 9416ab75 clipped the pure-pursuit action used inside the observation → now `_fallback_action(obs, clip=False)` for the observation in `sac_agent_planner.py`.
  2. Commit 6ff4c0de removed a duplicate step, which halved Frenet progress `s` (it was integrated twice per
     control step) → progress reward halved. `SAC_PROGRESS_WEIGHT 2.0` restores Example-1's effective weight
     (Settings default still 1.0).
  With both fixes, current code on the old car reproduces Example-1 (first lap 34k).
- **New car model** loses a lot of speed in turns; `curve_resistance_factor` 0.4 may double count the new
  physical cornering drag. Not changed. MPPI still does 22–23 s on it, so the gap is the policy, not physics.
- Example-1 crashes constantly on the new car (it laps 22.4 s on the old sim).
- **UTD**: Example-1 ran at natural UTD ≈ 0.46 because its learner was slow. Pin `--SAC_TARGET_UTD 0.5`;
  UTD 1.0 was consistently worse. With target UTD set the actor throttles to `SAC_UDT_REF_SIM_FREQUENCY`
  (use 500); at most ~4 parallel runs or UTD lags.
- tanh with ±3 beat ReLU with ±5 (confounded; ±5 alone = config P above). Lower initial log std didn't help.
- Lap times are still improving at 150k (~1 s per 25k).
- Control rate 25 Hz (`TIMESTEP_CONTROL 0.04`), gamma 0.99 ≈ 4 s horizon. Reward: progress, crash 10–15,
  `w_d_steering` 1.5 on applied steering change, `w_d_acceleration` 0.1, lateral error 0.05,
  `w_speed_cap` 0 (no fast-lap bonus active).

## Settings added in this work (utilities/Settings.py)

`SAC_CUDA_GRAPH=True`, `SAC_NUM_ACTORS=1`, `SAC_ACTIVATION="relu"`, `SAC_ACTION_DENORM=None` (→ controller car file: [steering lock, a_max, -a_min]),
`SAC_INIT_LOG_STD=None`, `SAC_TARGET_ENTROPY=None`, `SAC_PROGRESS_WEIGHT=1.0`, `SAC_W_D_STEERING=1.5`,
`SAC_LOWPASS_ALPHA=None` (off in training; inference takes it from info.yaml).
`info.yaml` stores action_denorm, activation, progress_weight, target_utd, global_waypoint_vel_factor,
lowpass_alpha, w_d_steering; inference applies action_denorm and lowpass_alpha from it automatically.
Action history in the observation now holds the applied (filtered) control in policy units (identical when
the filter is off).

Other code: `sac_fast_update.py` (CUDA-graph SAC step, GPU replay mirror, ~3× faster rounds),
learner lock held only for sampling, multi-actor support and 2-line status in `run_training.py`.
`--learning-rate` on a loaded model never reaches the optimizers (known, not fixed).

## Example-1-new training command

```bash
python TrainingLite/rl_racing/run_training.py --auto-start-client --batch-size 1024 --learning-rate 3e-4 \
  --discount-factor 0.99 --gradient-steps 32 --SAC_TARGET_UTD 0.5 --SAC_UDT_REF_SIM_FREQUENCY 500 \
  --CONTROLLER sac_agent --SIMULATION_LENGTH 150000 --SAC_ACTIVATION tanh --SAC_ACTION_DENORM [0.4,3.0] \
  --MAX_EPISODE_LENGTH 2048 --SAC_PROGRESS_WEIGHT 2.0 --GLOBAL_WAYPOINT_VEL_FACTOR 0.7 \
  --save-model-name Example-1-new
```

## Tools (this folder)

- `launch.sh NAME PORT [args]` — one 150k run with the command above minus the config args
  (env: `UTD` default 0.5, `REF_HZ` 500, `STEPS` 150000; 2400 s timeout; logs in `logs/`).
- `queue.sh JOBFILE MAXPAR` — lines `UTD=0.5 NAME PORT args...`.
- `score.py csv...` — first-lap step and laps × median lap time per 25k bucket.
- Evaluate: `python run.py --CONTROLLER sac_agent --SAC_INFERENCE_MODEL_NAME <name> --RENDER_MODE None --SIMULATION_LENGTH 8000 --GLOBAL_WAYPOINT_VEL_FACTOR <trained value>`.

## Open ideas

- Finish T/W; separate ±5 vs w_d_steering effects at vel 1.0.
- Longer horizon (gamma 0.995), reward that pays for speed more directly, check the cornering drag double count.
- Test-model folders `zz-v-*` can be deleted once scored.

## 2026-12-10: user's setup on the sysid car (Example-1a–d progress 1.0, Example-2a–d progress 2.0)

`--SAC_TARGET_UTD None --SAC_NUM_ACTORS 2`, relu, ±5, grad 16, natural UTD 0.49, SIMULATION_LENGTH 150000 per
actor = **300k samples**. 2b/2c first lap 30k/42k; training-lap median still dropping ~0.1 s per 25k at 300k
(2b 21.6, 2c 21.7). Deterministic flying laps (run.py, 3000 steps): MPPI-cpp 20.0–20.2 s, Example-2b 20.96,
Example-2c 20.88 → gap ≈ 0.9 s. Training laps look 1–1.5 s worse (stochastic policy + standing-start laps).
