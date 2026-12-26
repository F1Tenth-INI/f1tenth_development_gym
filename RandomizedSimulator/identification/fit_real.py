"""Fit the world model (vehicle_model/model.py) to physical recordings, per session.

    cd <gym> && PYTHONNOUSERSITE=1 ~/miniconda3/envs/de/bin/python \
        RandomizedSimulator/identification/fit_real.py --out identification/fit_sessions.json

What it estimates, per session, in the units of RandomizedSimulator/config/disturbances.yaml (relative to the car file the
car stack is told, yokomo1_car_parameters.yml):
  car_params factors (mu, tyres, inertia, servo, ESC gains, ...), delays (steering, throttle), steering offset /
  left-right asymmetry / nonlinearity, drive deadzone and motor lag, blend speed.
Method (as AnalyseData/DynamicsModelFit, but with model.step): 1 s open-loop windows from the measured state, the
logged executed commands through the model's own delay line; 0.4 s pre-roll in which the kinematic states are reset
to the measurement after every sample (sets steering angle, servo, motor lag, v_y, delay buffer). Huber loss on
yaw rate, v_x, heading change and position. Gradient-free global search (differential evolution, population
vectorised with vmap), interleaved 10 s train / validation blocks.
Preprocessing: recordings whose clock ran fast are resampled onto a true 40 ms grid (recordings.time_scale), the
gyro is rescaled to the pose (constant ~3 % scale error).
Then, with the session fit fixed: friction per 30 s block (trend / drift) and the remaining 1 s error.
"""
import argparse
import json
import os
import sys
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
GYM = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, GYM)
sys.path.insert(0, HERE)
for _n in ("sim", "sim.f110_sim", "sim.f110_sim.envs", "Control_Toolkit_ASF", "Control_Toolkit_ASF.Controllers"):
    _m = types.ModuleType(_n)
    _m.__path__ = [os.path.join(GYM, *_n.split("."))]
    sys.modules.setdefault(_n, _m)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import differential_evolution  # noqa: E402

import recordings as RC  # noqa: E402
from RandomizedSimulator.vehicle_model import disturbances as D  # noqa: E402
from RandomizedSimulator.vehicle_model import model as M  # noqa: E402

SUB, H, PRE, BLOCK = 4, 25, 10, 250
CAR = os.environ.get("FIT_CAR", "yokomo1_car_parameters_ipz_fitted.yml")   # default: sysid of 2026-10-26
# (name, kind, lo, hi): kind "f" = factor on the car file value, "a" = absolute value
PARAMS = [
    ("mu", "f", 0.5, 1.6), ("B_f", "f", 0.5, 2.0), ("B_r", "f", 0.5, 2.0), ("C_f", "a", 1.0, 1.8),
    ("C_r", "a", 1.0, 1.8), ("D_r", "f", 0.75, 1.33), ("I_z", "f", 0.5, 2.0), ("servo_p", "f", 0.4, 2.5),
    ("steering_multiplier", "f", 0.75, 1.33), ("accel_multiplier", "f", 0.4, 2.5),
    ("brake_multiplier", "f", 0.4, 2.5), ("a_max", "f", 0.3, 1.5), ("c_rr", "a", 0.0, 0.3),
    ("curve_resistance_factor", "a", 0.0, 1.0),
    ("delay_steer", "a", 0.0, 0.16), ("delay_accel", "a", 0.0, 0.16),
    ("steer_offset", "a", -0.06, 0.06), ("steer_asym", "a", -0.15, 0.15), ("steer_cubic", "a", -0.4, 0.4),
    ("accel_deadzone", "a", 0.0, 0.8), ("motor_tau", "a", 0.0, 0.3), ("blend_speed", "a", 0.8, 3.0),
]
NAMES = [p[0] for p in PARAMS]


def base_ep():
    told = D.load_car(CAR, delay=0.04)
    told.update(width=0.25, length=0.4, mu=told["mu"])
    ep = D.nominal_ep(told)
    return {k: jnp.asarray(np.asarray(v, np.float32)) for k, v in ep.items()}, told


def make_ep(base, z):
    ep = dict(base)
    for i, (n, kind, _, _) in enumerate(PARAMS):
        v = z[i]
        if n == "steer_asym":
            ep["steer_gain_left"], ep["steer_gain_right"] = 1.0 + v, 1.0 - v
        elif kind == "f":
            ep[n] = base[n] * v
        else:
            ep[n] = v
    ep["s_min"], ep["a_min"] = -ep["s_max"], -ep["a_max"]
    return ep


# ------------------------------------------------------------------------------------------------ windows
def prepare(rec):
    sv, sr = RC.time_scale(rec)
    rec = dict(rec)
    rec["r"] = rec["r"] * sr / sv                      # gyro scale relative to the (wheel speed, pose) pair
    if abs(sv - 1.0) > 0.02:
        rec = RC.resample(rec, sv)
    return rec, sv, sr / sv


def windows(rec, stride=3, blocks=(0, 1, 2, 3), t_offset=0.0):
    n = len(rec["vx"])
    jump = np.r_[False, np.hypot(np.diff(rec["x"]), np.diff(rec["y"])) > np.abs(rec["vx"][1:]) * 0.04 + 0.15]
    W = {k: [] for k in ("car0", "buf", "u", "meas", "tgt", "t")}
    jump = jump | np.r_[False, np.abs(np.diff(rec["th"]) - rec["r"][1:] * 0.04) > 0.2]    # heading vs gyro
    lf, lr = 0.13, 0.12
    for i in range(PRE + 8, n - H - 1, stride):
        if (i // BLOCK) % 4 not in blocks:
            continue
        sl = slice(i - PRE - 8, i + H + 1)
        if np.any(np.abs(rec["steer"][sl]) > 0.45) or np.any(rec["wall"][sl]) or np.any(jump[sl]):
            continue
        if np.abs(rec["vx"][i - PRE:i + H]).max() < 0.5:
            continue
        j = i - PRE
        d0 = rec["steer"][j - 1]
        car0 = [rec["r"][j], rec["vx"][j], rec["vx"][j] * np.tan(d0) * lr / (lf + lr), rec["th"][j],
                np.cos(rec["th"][j]), np.sin(rec["th"][j]), rec["x"][j], rec["y"][j], 0.0, d0]
        # delay buffer at the pre-roll start, newest first, 10 ms resolution (commands held for 40 ms)
        k = j - 1 - np.arange(M.DELAY_SLOTS) // SUB
        buf = np.stack([rec["steer"][np.maximum(k, 0)], rec["acc"][np.maximum(k, 0)]], 1)
        u = np.stack([rec["steer"][j:i + H], rec["acc"][j:i + H]], 1)                    # (PRE+H, 2)
        meas = np.stack([rec["r"], rec["vx"], rec["th"], rec["x"], rec["y"]], 1)[j + 1:i + 1]   # (PRE, 5)
        tgt = np.stack([rec["r"], rec["vx"], rec["th"], rec["x"], rec["y"]], 1)[i + 1:i + H + 1]
        W["car0"].append(car0), W["buf"].append(buf), W["u"].append(u), W["meas"].append(meas)
        W["tgt"].append(tgt), W["t"].append(t_offset + i * 0.04)
    return {k: np.asarray(v, np.float32) for k, v in W.items()}


def cat(ws):
    ws = [w for w in ws if len(w["t"])]
    return {k: np.concatenate([w[k] for w in ws]) for k in ws[0]}


# ------------------------------------------------------------------------------------------------ rollout
def rollout_one(ep, car0, buf, u, meas):
    s = M.init_state(car0, ep)
    s = dict(s, buf=buf, applied=buf[0])
    key = jax.random.PRNGKey(0)

    def sample(s, xs):
        uu, mm, reset = xs

        def sub(s, _):
            s, _ = M.step(ep, s, uu, key)
            return s, None
        s, _ = jax.lax.scan(sub, s, None, length=SUB)
        car = s["car"]
        th = mm[2]
        fixed = car.at[0].set(mm[0]).at[1].set(mm[1]).at[3].set(th).at[4].set(jnp.cos(th)).at[5].set(jnp.sin(th))
        fixed = fixed.at[6].set(mm[3]).at[7].set(mm[4])
        s = dict(s, car=jnp.where(reset, fixed, car))
        return s, s["car"]
    meas_full = jnp.concatenate([meas, jnp.zeros((H, 5))])
    reset = jnp.arange(PRE + H) < PRE
    _, traj = jax.lax.scan(sample, s, (u, meas_full, reset))
    return traj[PRE:]                                                         # (H, 10)


def huber(x):
    a = jnp.abs(x)
    return jnp.where(a < 1.0, 0.5 * x * x, a - 0.5)


def window_errors(traj, W):
    t = W["tgt"]
    psi0 = W["meas"][:, -1, 2:3]
    e_r = traj[..., 0] - t[..., 0]
    e_vx = traj[..., 1] - t[..., 1]
    dm = traj[..., 3] - psi0
    dm = jnp.arctan2(jnp.sin(dm), jnp.cos(dm))
    e_th = dm - (t[..., 2] - psi0)
    e_th = jnp.arctan2(jnp.sin(e_th), jnp.cos(e_th))
    e_pos = jnp.hypot(traj[..., 6] - t[..., 3], traj[..., 7] - t[..., 4])
    return e_r, e_vx, e_th, e_pos


def make_loss(base, W):
    Wj = {k: jnp.asarray(v) for k, v in W.items()}
    roll = jax.vmap(rollout_one, in_axes=(None, 0, 0, 0, 0))

    def loss(z):
        ep = make_ep(base, z)
        traj = roll(ep, Wj["car0"], Wj["buf"], Wj["u"], Wj["meas"])
        e_r, e_vx, e_th, e_pos = window_errors(traj, Wj)
        cap = lambda x: jnp.minimum(huber(x), 20.0)    # noqa: E731  a spin-out window counts as very wrong, not infinitely
        l = cap(e_r / 0.3) + cap(e_vx / 0.2) + cap(e_th / 0.05) + cap(e_pos / 0.1)
        fin = jnp.isfinite(l).all(1)
        return jnp.mean(jnp.where(fin[:, None], l, 1e3))

    def errors(z):
        ep = make_ep(base, z)
        traj = roll(ep, Wj["car0"], Wj["buf"], Wj["u"], Wj["meas"])
        return window_errors(traj, Wj)
    return jax.jit(jax.vmap(loss)), jax.jit(errors)


def rms_report(errs, label):
    e_r, e_vx, e_th, e_pos = [np.asarray(e) for e in errs]
    rm = lambda e, k: float(np.sqrt(np.nanmean(e[:, k] ** 2)))  # noqa: E731
    return {"label": label, "n": int(e_r.shape[0]),
            "r_0.5": rm(e_r, 11), "r_1": rm(e_r, 24), "vx_0.5": rm(e_vx, 11), "vx_1": rm(e_vx, 24),
            "yaw_deg_0.5": float(np.degrees(rm(e_th, 11))), "yaw_deg_1": float(np.degrees(rm(e_th, 24))),
            "pos_0.5": rm(e_pos, 11), "pos_1": rm(e_pos, 24),
            "median_yaw_deg_1": float(np.degrees(np.nanmedian(np.abs(e_th[:, 24])))),
            "median_pos_1": float(np.nanmedian(e_pos[:, 24]))}


def fit(base, W, z0, maxiter, popsize, seed=0, names=None, fixed=None):
    """Differential evolution over the parameters `names` (others from `fixed`)."""
    names = names or NAMES
    sel = np.array([NAMES.index(n) for n in names])
    lossv, _ = make_loss(base, W)

    def full(Z):
        P = np.repeat(np.asarray(fixed if fixed is not None else z0, np.float32)[None], len(Z), 0)
        P[:, sel] = Z
        return P

    def f(X):
        Z = np.atleast_2d(X.T)
        out = []
        for k in range(0, len(Z), 32):
            out.append(np.asarray(lossv(jnp.asarray(full(Z[k:k + 32])))))
        return np.concatenate(out)
    bounds = [(PARAMS[i][2], PARAMS[i][3]) for i in sel]
    x0 = np.clip(np.asarray(z0, np.float32)[sel], [b[0] for b in bounds], [b[1] for b in bounds])
    res = differential_evolution(f, bounds, vectorized=True, updating="deferred", popsize=popsize,
                                 maxiter=maxiter, tol=1e-7, seed=seed, polish=False, x0=x0, init="sobol")
    return full(res.x[None])[0], float(res.fun), float(f(x0[:, None])[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "fit_sessions.json"))
    ap.add_argument("--maxiter", type=int, default=50)
    ap.add_argument("--popsize", type=int, default=6)
    ap.add_argument("--max-windows", type=int, default=1500)
    ap.add_argument("--sessions", default=None)
    a = ap.parse_args()
    base, told = base_ep()
    z_car = np.array([1.0 if k == "f" else float(base[n]) if n in base else 0.0 for n, k, _, _ in PARAMS], np.float32)
    z_car[NAMES.index("steer_asym")] = 0.0
    z_car[NAMES.index("delay_steer")] = z_car[NAMES.index("delay_accel")] = 0.04    # delay of the sysid table
    by_sess = {}
    for f, s in RC.files().items():
        by_sess.setdefault(s, []).append(f)
    by_sess["ALL"] = [f for fl in list(by_sess.values()) for f in fl]       # pooled: a sysid on all sessions
    out = json.load(open(a.out)) if os.path.exists(a.out) else {}
    rng = np.random.default_rng(0)
    for sess, fl in by_sess.items():
        if a.sessions and sess not in a.sessions.split(","):
            continue
        if sess in out:
            print("skip (done):", sess)
            continue
        t0 = time.time()
        recs, info, t_off = [], [], 0.0
        for f in fl:
            raw = RC.read(f)
            cons = RC.consistency(raw)
            if not cons["ok"]:
                print(f"  skip {os.path.basename(f)[:40]}: pose inconsistent with v_x / gyro {cons}", flush=True)
                info.append({"file": os.path.basename(f), "skipped": cons})
                continue
            rec, sv, gyro = prepare(raw)
            recs.append((f, rec, t_off))
            info.append({"file": os.path.basename(f), "time_scale": float(sv), "gyro_scale": float(1 / gyro),
                         "seconds": len(rec["vx"]) * 0.04})
            t_off += len(rec["vx"]) * 0.04
        if not recs:
            print(f"=== {sess}: no usable recording", flush=True)
            continue
        Wtr = cat([windows(r, blocks=(0, 1, 2), t_offset=o) for _, r, o in recs])
        Wva = cat([windows(r, blocks=(3,), t_offset=o) for _, r, o in recs])
        nmax = a.max_windows * (2 if sess == "ALL" else 1)
        if len(Wtr["t"]) > nmax:                   # one index set for all arrays of the windows
            idx = np.sort(rng.choice(len(Wtr["t"]), nmax, replace=False))
            Wtr = {k: v[idx] for k, v in Wtr.items()}
        if len(Wva["t"]) > nmax // 2:
            idx = np.sort(rng.choice(len(Wva["t"]), nmax // 2, replace=False))
            Wva = {k: v[idx] for k, v in Wva.items()}
        print(f"\n=== {sess}: {len(fl)} recordings, {t_off:.0f} s, train windows {len(Wtr['t'])}, val {len(Wva['t'])}",
              flush=True)
        z, l_fit, l_car = fit(base, Wtr, z_car, a.maxiter, a.popsize)
        _, err_tr = make_loss(base, Wtr)
        _, err_va = make_loss(base, Wva)
        rep = {"car_file_val": rms_report(err_va(jnp.asarray(z_car)), "car file, validation"),
               "fit_train": rms_report(err_tr(jnp.asarray(z)), "fit, train"),
               "fit_val": rms_report(err_va(jnp.asarray(z)), "fit, validation")}
        print(f"loss car file {l_car:.4f} -> fit {l_fit:.4f} ({time.time() - t0:.0f} s)")
        for r in rep.values():
            print(f"  {r['label']:22s} n={r['n']:5d} r {r['r_0.5']:.3f}/{r['r_1']:.3f}  vx {r['vx_0.5']:.3f}/{r['vx_1']:.3f}  "
                  f"yaw {r['yaw_deg_0.5']:.1f}/{r['yaw_deg_1']:.1f} deg  pos {r['pos_0.5']:.3f}/{r['pos_1']:.3f} m (0.5/1 s)"
                  f"  median at 1 s: yaw {r['median_yaw_deg_1']:.1f} deg pos {r['median_pos_1']:.3f} m")
        fitted = {n: float(v) for n, v in zip(NAMES, z)}
        at_bound = [n for n, (_, _, lo, hi) in zip(NAMES, PARAMS) if min(fitted[n] - lo, hi - fitted[n]) < 0.01 * (hi - lo)]
        print("  fitted:", {n: round(v, 3) for n, v in fitted.items()})
        print("  at a bound:", at_bound or "none", flush=True)
        # friction per 30 s block, everything else fixed
        Wall = cat([windows(r, stride=2, t_offset=o) for _, r, o in recs])
        blocks = []
        for b0 in np.arange(0.0, t_off, 30.0):
            m = (Wall["t"] >= b0) & (Wall["t"] < b0 + 30.0)
            if m.sum() < 80:
                continue
            Wb = {k: v[m] for k, v in Wall.items()}
            zb, lb, _ = fit(base, Wb, z, 15, 8, names=["mu"], fixed=z)
            blocks.append({"t": float(b0 + 15.0), "mu_factor": float(zb[0]), "n": int(m.sum())})
        if blocks:
            print("  mu factor per 30 s block:", [(round(b["t"]), round(b["mu_factor"], 3)) for b in blocks], flush=True)
        out[sess] = {"recordings": info, "fitted": fitted, "at_bound": at_bound, "loss_car": l_car, "loss_fit": l_fit,
                     "report": rep, "mu_blocks": blocks, "told": {k: float(v) for k, v in told.items()}}
        json.dump(out, open(a.out, "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
