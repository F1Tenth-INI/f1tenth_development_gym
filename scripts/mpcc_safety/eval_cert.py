"""Does the MPCC safety certificate accept states that another controller showed to be safe?

usage (from the gym root): python scripts/mpcc_safety/eval_cert.py <recording.npz> <map> <mu> [every]

Known-safe state: a recorded control step after which the car did not collide for SAFE_HORIZON seconds
(and the recording continues that long). Collisions are detected as resets (position jumps > 1 m).
For each known-safe state: apply the two commands still in the 80 ms delay buffer (the recorded commands
of the two previous steps), then run the certificate with only the braking manoeuvres (no plan).
Accepted = some manoeuvre keeps all corners MPCC_CHECK_MARGIN from the obstacles and stops.
Prints one JSON line: shares accepted by the union and by each manoeuvre.
"""
import os, sys, json
os.environ.setdefault("JAX_PLATFORMS", "cpu"); sys.path.insert(0, os.getcwd())
import numpy as np
from utilities.Settings import Settings
Settings.ENV_CAR_PARAMETER_FILE = Settings.CONTROLLER_CAR_PARAMETER_FILE = "yokomo1_sysid_car_parameters.yml"
rec_path, Settings.MAP_NAME, mu = sys.argv[1], sys.argv[2], float(sys.argv[3])
every = int(sys.argv[4]) if len(sys.argv) > 4 else 5
Settings.SURFACE_FRICTION = mu
Settings.recalculate_paths()
from utilities.state_utilities import POSE_X_IDX, POSE_Y_IDX, LINEAR_VEL_X_IDX
from Control_Toolkit_ASF.Controllers.MPCAcados.closed_loop_test import load_waypoints
from Control_Toolkit_ASF.Controllers.MPCC.mpcc_planner import MPCCPlanner, GYM_OF_X

SAFE_HORIZON = 10.0
d = np.load(rec_path)
state, u = d["state"], d["u"]
jump = np.hypot(np.diff(state[:, POSE_X_IDX]), np.diff(state[:, POSE_Y_IDX])) > 1.0
coll = np.r_[jump, False]          # coll[i]: the car crashed after step i
n = len(state)
H = int(round(SAFE_HORIZON / Settings.TIMESTEP_CONTROL))
pl = MPCCPlanner(); pl.build_track(load_waypoints(Settings.MAP_NAME))
rows, oks = [], []
for i in range(2, n - H, every):
    if np.any(coll[i:i + H + 1]) or np.any(coll[i - 2:i]):
        continue
    pending = np.repeat(u[i - 2:i], pl.n_sub, axis=0)
    s = pl.plant.rollout(state[i], pending, n_sub=1)[-1].astype(np.float64)
    pl.s_hint = None
    safe, clear, _ = pl.check(s[GYM_OF_X], np.zeros((0, 2)))
    oks.append(pl.last_cert["ok"].copy())
    rows.append((i, safe, clear, state[i][LINEAR_VEL_X_IDX]))
rows = np.array(rows, dtype=float).reshape(-1, 4)
rej = rows[rows[:, 1] == 0]
print(json.dumps({"recording": os.path.basename(rec_path), "crashes": int(coll.sum()), "known_safe_states": len(rows),
                  "accepted_share": float(rows[:, 1].mean()) if len(rows) else None,
                  "accepted_per_manoeuvre": np.round(np.mean(oks, axis=0), 4).tolist() if oks else None,
                  "rejected": len(rej), "rejected_index": rej[:, 0].astype(int).tolist(),
                  "rejected_clearance": np.round(rej[:, 2], 3).tolist(),
                  "rejected_speed": np.round(rej[:, 3], 2).tolist()}))
