"""Pacejka ground model for the IPZ20 session: as the IPZ53 fit (noise_model_figures/rollouts_vs_recording.py,
z_pacejka): only the tire, inertia, steering, drive and delay parameters free, the fit_real loss (yaw rate, v_x,
heading, position over 1 s), differential evolution until the best loss improves by < 0.002 over 30 generations,
started from the IPZ53 solution. Windows: the first 10 minutes of driving only (the test lap is after minute 10).
Writes ipz20_fit.json (z: the full car parameter vector of fit_real.PARAMS, as fan_fit.json z_pacejka[:ND]).
"""
import json
import os

import numpy as np
from scipy.optimize import differential_evolution

import ipz20_rec as R

F = R.F
import jax.numpy as jnp  # noqa: E402

DE_DIR = os.path.join(R.GYM, "thesis_figure_scripts", "noise_model_figures")
FIT53 = json.load(open(os.path.join(DE_DIR, "data", "fan_fit.json")))
ND = len(F.PARAMS)
PAC_NAMES = ["mu", "B_f", "B_r", "C_f", "C_r", "D_r", "I_z", "servo_p", "steering_multiplier", "accel_multiplier",
             "brake_multiplier", "a_max", "c_rr", "delay_steer", "delay_accel"]
rec, _ = R.load()
W = R.windows(rec, stride=3)
keep = rec["t_min"][np.round(W["t"] / 0.04).astype(int)] < 10.0
W = {k: v[keep] for k, v in W.items()}
print(f"{len(W['t'])} windows in the first 10 min", flush=True)
base, _ = F.base_ep()
z0 = np.array(FIT53["z_pacejka"][:ND], np.float32)
sel = np.array([F.NAMES.index(n) for n in PAC_NAMES])
bounds = [(F.PARAMS[i][2], F.PARAMS[i][3]) for i in sel]
loss_v, errors = F.make_loss(base, W)
hist, best = [], [np.inf, None]


def f(Xt):
    Z = np.repeat(z0[None], Xt.shape[1], 0)
    Z[:, sel] = Xt.T
    v = np.concatenate([np.asarray(loss_v(jnp.asarray(Z[k:k + 8]))) for k in range(0, len(Z), 8)])   # batches: memory
    if v.min() < best[0]:
        best[0], best[1] = float(v.min()), Z[int(v.argmin())].tolist()
    return v


def cb(xk, convergence=None):
    hist.append(best[0])
    if len(hist) % 10 == 0:
        print(f"  gen {len(hist)}: best {best[0]:.4f}", flush=True)
    return len(hist) >= 40 and hist[-31] - hist[-1] < 0.002


x0 = np.clip(z0[sel].astype(np.float64), [b[0] + 1e-6 for b in bounds], [b[1] - 1e-6 for b in bounds])
l0 = float(np.asarray(loss_v(jnp.asarray(z0[None])))[0])
res = differential_evolution(f, bounds, vectorized=True, updating="deferred", popsize=8, maxiter=400, tol=0, atol=0,
                             seed=0, polish=False, x0=x0, init="sobol", callback=cb)
json.dump({"z": best[1], "loss_start_ipz53_params": l0, "loss": best[0], "hist": hist, "names": F.NAMES,
           "pac_names": PAC_NAMES, "windows": int(len(W["t"]))}, open("ipz20_fit.json", "w"), indent=1)
print(f"loss {l0:.4f} (IPZ53 parameters) -> {best[0]:.4f}", flush=True)
