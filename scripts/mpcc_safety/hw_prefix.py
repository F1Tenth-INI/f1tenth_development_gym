"""Would the MPCC safety filter ever intervene where another controller drives without crashing?

usage (from the gym root): python scripts/mpcc_safety/hw_prefix.py <recording.npz> <result.json> <map> <mu>
                           [fast_factor=1.03] [crash_margin_s=7]

Steps tested: every control step after which the car does not crash (reset = position jump > 1 m in the
recording) for crash_margin_s. Fast laps: lap time at most fast_factor times the run's best lap, with no
crash during the lap or within crash_margin_s after it.
For every tested step i, from the true state: apply the two commands still in the 80 ms delay buffer
(u[i-2], u[i-1]), then treat the controller's own next commands u[i..i+k-1] as the plan, for every k of
MPCC_CERT_PREFIXES, and record the largest clearance any (prefix, braking manoeuvre that stops) reaches
(the certificate passes for every MPCC_CHECK_MARGIN below it). Search stops once a clearance above CAP is
found. Prints one JSON line: pass shares per margin for all tested steps and for fast-lap steps; the
per-step values are saved next to the recording (<recording>.clear.npz).
"""
import os, sys, json
os.environ.setdefault("JAX_PLATFORMS", "cpu"); sys.path.insert(0, os.getcwd())
import numpy as np
from utilities.Settings import Settings
Settings.ENV_CAR_PARAMETER_FILE = Settings.CONTROLLER_CAR_PARAMETER_FILE = "yokomo1_sysid_car_parameters.yml"
rec_path, res_path, Settings.MAP_NAME, mu = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
fast_factor = float(sys.argv[5]) if len(sys.argv) > 5 else 1.03
margin_s = float(sys.argv[6]) if len(sys.argv) > 6 else 7.0
Settings.SURFACE_FRICTION = mu
Settings.recalculate_paths()
from utilities.state_utilities import POSE_X_IDX, POSE_Y_IDX, LINEAR_VEL_X_IDX
from Control_Toolkit_ASF.Controllers.MPCAcados.closed_loop_test import load_waypoints
from Control_Toolkit_ASF.Controllers.MPCC.mpcc_planner import MPCCPlanner, GYM_OF_X, STOP_SPEED

CAP = 0.06
MARGINS = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05]
d = np.load(rec_path)
t, state, u = d["t"], d["state"], d["u"]
n = len(t)
crash_t = t[1:][np.hypot(np.diff(state[:, POSE_X_IDX]), np.diff(state[:, POSE_Y_IDX])) > 1.0]
laps = json.load(open(res_path))["laps"]
best = min([l["lap_time"] for l in laps], default=np.inf)
fast = []
for lap in laps:
    t1, t0 = lap["t"], lap["t"] - lap["lap_time"]
    if lap["lap_time"] <= fast_factor * best and t1 + margin_s <= t[-1] \
            and not np.any((crash_t >= t0) & (crash_t <= t1 + margin_s)):
        fast.append((t0, t1, lap["lap_time"]))
pl = MPCCPlanner(); pl.build_track(load_waypoints(Settings.MAP_NAME))
ks = sorted({min(pl.N, max(1, int(round(f * pl.N)))) for f in Settings.MPCC_CERT_PREFIXES}, reverse=True)
idx, cmax, in_fast = [], [], []
for i in range(3, n - pl.N):
    if t[i] + margin_s > t[-1] or np.any((crash_t > t[i] - 0.1) & (crash_t <= t[i] + margin_s)):
        continue
    if np.hypot(*(state[i, [POSE_X_IDX, POSE_Y_IDX]] - state[i - 3, [POSE_X_IDX, POSE_Y_IDX]])) > 1.0:
        continue                                       # just after a reset: the delay buffer is not valid
    S = pl.plant.rollout(state[i], np.repeat(u[i - 2:i], pl.n_sub, axis=0), n_sub=1)
    x0 = S[-1][GYM_OF_X].astype(np.float64)
    c = -np.inf
    for k in ks:
        pl.s_hint = None
        pl.check(x0, u[i:i + k])
        cl = np.where(pl.last_cert["v_end"] <= STOP_SPEED, pl.last_cert["clear"], -np.inf)
        c = max(c, float(cl.max()))
        if c > CAP:
            break
    idx.append(i); cmax.append(c); in_fast.append(any(t0 <= t[i] <= t1 for t0, t1, _ in fast))
idx, cmax, in_fast = np.array(idx), np.array(cmax), np.array(in_fast, bool)
np.savez(rec_path.replace(".npz", ".clear.npz"), idx=idx, cmax=cmax, in_fast=in_fast)
share = lambda m, sel: round(float(np.mean(cmax[sel] > m)), 5) if sel.any() else None
worst = np.argsort(cmax)[:10]
print(json.dumps({"recording": os.path.basename(rec_path), "best_lap": round(best, 2),
                  "fast_laps": [round(l[2], 2) for l in fast], "steps": int(len(idx)),
                  "fast_steps": int(in_fast.sum()),
                  "pass_all": {f"{m}": share(m, np.ones(len(idx), bool)) for m in MARGINS},
                  "pass_fast": {f"{m}": share(m, in_fast) for m in MARGINS},
                  "worst": [{"t": round(float(t[idx[j]]), 2), "v": round(float(state[idx[j], LINEAR_VEL_X_IDX]), 2),
                             "x": round(float(state[idx[j], POSE_X_IDX]), 2), "y": round(float(state[idx[j], POSE_Y_IDX]), 2),
                             "clear": round(float(cmax[j]), 3), "fast": bool(in_fast[j])} for j in worst]}))
