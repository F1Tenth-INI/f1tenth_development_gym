"""Opposite test: before another controller's crash, do the MPCC braking manoeuvres still get the car out?

usage: python crash_test.py <recording.npz> <map> <mu> [noise_seeds]

For each crash (a reset = position jump in the recording): go back from the crash state up to LOOKBACK s
and find the latest state the certificate accepts (true state, delay-buffer commands applied, braking
manoeuvre only). From it, execute on the true dynamics (simulator collision rule: a corner closer than
5 mm to an obstacle, exact distance transform) until stopped:
  - no noise: the certifying manoeuvre, open loop;
  - noise 0.03 (uniform, every state): closed loop, each control step the manoeuvre is chosen again from
    a noisy, delay-compensated observation and its first input applied (as the MPCC emergency fallback).
"""
import os, sys, json
os.environ.setdefault("JAX_PLATFORMS", "cpu"); sys.path.insert(0, os.getcwd())
from collections import deque
import numpy as np, yaml
from PIL import Image
from scipy.ndimage import distance_transform_edt
from utilities.Settings import Settings
Settings.ENV_CAR_PARAMETER_FILE = Settings.CONTROLLER_CAR_PARAMETER_FILE = "yokomo1_sysid_car_parameters.yml"
rec_path, Settings.MAP_NAME, mu = sys.argv[1], sys.argv[2], float(sys.argv[3])
n_seeds = int(sys.argv[4]) if len(sys.argv) > 4 else 5
Settings.SURFACE_FRICTION = mu
Settings.recalculate_paths()
from utilities.map_scale import scale_map_metadata
from utilities.state_utilities import (POSE_X_IDX, POSE_Y_IDX, POSE_THETA_IDX, POSE_THETA_COS_IDX,
                                       POSE_THETA_SIN_IDX)
from Control_Toolkit_ASF.Controllers.MPCAcados.closed_loop_test import load_waypoints
from Control_Toolkit_ASF.Controllers.MPCC.mpcc_planner import MPCCPlanner, GYM_OF_X

LOOKBACK, NOISE = 2.0, 0.03
d = np.load(rec_path)
state, u = d["state"], d["u"]
jump = np.hypot(np.diff(state[:, POSE_X_IDX]), np.diff(state[:, POSE_Y_IDX])) > 1.0
crashes = np.where(jump)[0]                     # state[c] is the last state before the reset
pl = MPCCPlanner(); pl.build_track(load_waypoints(Settings.MAP_NAME))
m = scale_map_metadata(yaml.safe_load(open(Settings.MAP_CONFIG_FILE)))
img = np.array(Image.open(os.path.join(os.path.dirname(Settings.MAP_CONFIG_FILE), m["image"])).convert("L")
               .transpose(Image.FLIP_TOP_BOTTOM), dtype=float)
res = float(m["resolution"]); dtm = res * distance_transform_edt(img > 128); ox, oy = float(m["origin"][0]), float(m["origin"][1])
hl, hw = 0.5 * pl.veh.length, 0.5 * pl.veh.width


def collides(S):
    for st in np.atleast_2d(S):
        c, s_ = np.cos(st[POSE_THETA_IDX]), np.sin(st[POSE_THETA_IDX])
        for cx, cy in ((hl, hw), (hl, -hw), (-hl, hw), (-hl, -hw)):
            px, py = st[POSE_X_IDX] + c * cx - s_ * cy, st[POSE_Y_IDX] + s_ * cx + c * cy
            col, row = int((px - ox) / res), int((py - oy) / res)
            dist = dtm[row, col] if 0 <= row < dtm.shape[0] and 0 <= col < dtm.shape[1] else 0.0
            if dist < 0.005:
                return True
    return False


def certify(true_state, pending):
    s = pl.plant.rollout(true_state, np.repeat(pending, pl.n_sub, axis=0), n_sub=1)[-1].astype(np.float64)
    pl.s_hint = None
    safe, clear, _ = pl.check(s[GYM_OF_X][None])
    return safe, pl.last_cert["inputs"], pl.last_cert["chosen"]


def run_open_loop(true_state, pending, U):
    cmds = np.vstack([np.repeat(pending, pl.n_sub, axis=0), np.repeat(U, pl.n_sub, axis=0)])
    S = pl.plant.rollout(true_state, cmds, n_sub=1)
    return not collides(S), float(np.hypot(S[-1, 1], S[-1, 2]))      # 1, 2 = linear_vel_x, linear_vel_y


def run_closed_loop(true_state, pending, rng):
    buf = deque([c for c in np.repeat(pending, pl.n_sub, axis=0)])
    st = true_state.copy()
    for k in range(pl.n_tail):
        obs = st + NOISE * rng.uniform(-1, 1, len(st))
        obs[POSE_THETA_COS_IDX], obs[POSE_THETA_SIN_IDX] = np.cos(obs[POSE_THETA_IDX]), np.sin(obs[POSE_THETA_IDX])
        pred = pl.plant.rollout(obs, np.asarray(buf), n_sub=1)[-1].astype(np.float64)
        pl.s_hint = None
        pl.check(pred[GYM_OF_X][None])
        cmd = pl.last_cert["inputs"][0]
        for _ in range(pl.n_sub):
            buf.append(cmd)
            S = pl.plant.rollout(st, buf.popleft()[None], n_sub=1)
            st = S[-1].astype(np.float64)
            if collides(st):
                return False, float(np.hypot(st[1], st[2]))
        if abs(st[1]) < 0.05 and np.hypot(st[1], st[2]) < 0.1 and k > 5:
            break
    return True, float(np.hypot(st[1], st[2]))


events = []
L = int(round(LOOKBACK / Settings.TIMESTEP_CONTROL))
for c in crashes:
    found = None
    for j in range(c, max(c - L, 2) - 1, -1):
        if jump[max(j - 3, 0):j].any():
            break                                   # reached the previous reset
        safe, U, k = certify(state[j], u[j - 2:j])
        if safe:
            found = (j, U, k); break
    ev = {"crash_step": int(c), "speed_at_crash": float(state[c, 1])}
    if found is None:
        ev["certified_within_lookback"] = False
    else:
        j, U, k = found
        ev.update(certified_within_lookback=True, lead_time_s=round((c - j) * Settings.TIMESTEP_CONTROL, 2),
                  speed_at_certified=float(state[j, 1]), manoeuvre=int(k))
        ok, v_end = run_open_loop(state[j], u[j - 2:j], U)
        ev["open_loop_no_noise_ok"] = ok
        rng = np.random.default_rng(0)
        ev["closed_loop_noise_ok"] = [run_closed_loop(state[j], u[j - 2:j], rng)[0] for _ in range(n_seeds)]
    events.append(ev)
print(json.dumps({"recording": os.path.basename(rec_path), "crashes": len(crashes), "events": events}))
