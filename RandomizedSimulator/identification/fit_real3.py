"""Joint fit of the world model AND the observation lags to the physical recordings (pose = time reference).

    cd <gym> && PYTHONNOUSERSITE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false ~/miniconda3/envs/de/bin/python \
        RandomizedSimulator/identification/fit_real3.py --out identification/fit_sessions_v3.json

Differences to fit_real.py (v2), which treated every logged channel as on time (so the fitted actuation delays
absorbed the sensor lags):
- the localisation pose is the time reference ("truth time" of the simulator); during the 0.4 s pre-roll only the
  pose is reset to the measurement, yaw rate / v_x / v_y evolve with the model;
- the logged yaw rate is compared with  r_scale * model yaw rate delayed by r_lag (fractional, in control steps);
- the logged v_x with the model v_x delayed by vx_lag and low-passed with time constant vx_tau (the reference-era
  car_state_node differentiated the pose and smoothed it, ~62 ms);
- the gyro is NOT pre-scaled (its scale is fitted), the clock error is still resampled away (recordings.time_scale).
The actuation delays (delay_steer, delay_accel) are then command -> pose response, and the observation lags pose ->
reported value: exactly what the simulator's dynamics + observation model need.
The confounded drive pair is held inside the spec (deadzone <= 0.4, c_rr >= 0.4 x told), a_max >= 0.5 and
brake 0.6..1.5 x told (deliberately nerfed setups are not modelled).
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fit_real as F  # noqa: E402  (sets up paths and module shims)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import recordings as RC  # noqa: E402
from scipy.optimize import differential_evolution  # noqa: E402

M = F.M
SUB, H, PRE = F.SUB, F.H, F.PRE
DYN = [p for p in F.PARAMS if p[0] not in ("c_rr", "accel_deadzone", "a_max", "brake_multiplier")] + [
    ("c_rr", "f", 0.4, 1.5), ("accel_deadzone", "a", 0.0, 0.4), ("a_max", "f", 0.5, 1.15),
    ("brake_multiplier", "f", 0.6, 1.5)]
OBS = [("obs_r_lag", "o", 0.0, 4.0), ("obs_r_scale", "o", 0.9, 1.15), ("obs_vx_lag", "o", 0.0, 3.0),
       ("obs_vx_tau", "o", 0.0, 0.15)]
PARAMS = DYN + OBS
NAMES = [p[0] for p in PARAMS]
F.PARAMS, F.NAMES = DYN, [p[0] for p in DYN]           # make_ep of fit_real uses the dynamics part


def prepare(rec):
    sv, sr = RC.time_scale(rec)
    rec = dict(rec)
    if abs(sv - 1.0) > 0.02:
        rec = RC.resample(rec, sv)
    return rec, sv, sr / sv


def rollout_full(ep, car0, buf, u, meas):
    """Like fit_real.rollout_one, but only the pose is reset in the pre-roll; returns all PRE+H samples."""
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
        fixed = car.at[3].set(th).at[4].set(jnp.cos(th)).at[5].set(jnp.sin(th)).at[6].set(mm[3]).at[7].set(mm[4])
        s = dict(s, car=jnp.where(reset, fixed, car))
        return s, s["car"]
    meas_full = jnp.concatenate([meas, jnp.zeros((H, 5))])
    reset = jnp.arange(PRE + H) < PRE
    _, traj = jax.lax.scan(sample, s, (u, meas_full, reset))
    return traj                                                               # (PRE+H, 10)


def shifted(x, lag):
    """x (T,) delayed by a fractional number of samples (x[k - lag]); the first samples hold x[0]."""
    T = x.shape[0]
    k = jnp.arange(T) - lag
    k0 = jnp.clip(jnp.floor(k), 0, T - 1)
    k1 = jnp.clip(k0 + 1, 0, T - 1)
    w = jnp.clip(k - k0, 0.0, 1.0)
    return x[k0.astype(jnp.int32)] * (1 - w) + x[k1.astype(jnp.int32)] * w


def obs_channels(traj, z_obs, vx0):
    r_lag, r_scale, vx_lag, vx_tau = z_obs[0], z_obs[1], z_obs[2], z_obs[3]
    r_o = r_scale * shifted(traj[:, 0], r_lag)
    v = shifted(traj[:, 1], vx_lag)
    a = jnp.where(vx_tau > 1e-3, 1.0 - jnp.exp(-0.04 / jnp.maximum(vx_tau, 1e-3)), 1.0)

    def ema(c, x):
        c = c + a * (x - c)
        return c, c
    _, vx_o = jax.lax.scan(ema, vx0, v)
    return r_o, vx_o


def make_loss(base, W):
    Wj = {k: jnp.asarray(v) for k, v in W.items()}
    nd = len(DYN)
    meas_all = jnp.concatenate([Wj["meas"], Wj["tgt"]], 1)                   # (N, PRE+H, 5): r, vx, th, x, y
    roll = jax.vmap(rollout_full, in_axes=(None, 0, 0, 0, 0))
    cmp = jnp.arange(PRE + H) >= 4                                            # lagged channels: skip the start

    def errors(z):
        ep = F.make_ep(base, z[:nd])
        traj = roll(ep, Wj["car0"], Wj["buf"], Wj["u"], Wj["meas"])
        r_o, vx_o = jax.vmap(lambda tr, v0: obs_channels(tr, z[nd:], v0))(traj, Wj["car0"][:, 1])
        e_r = (r_o - meas_all[..., 0])
        e_vx = (vx_o - meas_all[..., 1])
        th = traj[:, PRE:]
        psi0 = Wj["meas"][:, -1, 2:3]
        dm = jnp.arctan2(jnp.sin(th[..., 3] - psi0), jnp.cos(th[..., 3] - psi0))
        e_th = dm - (Wj["tgt"][..., 2] - psi0)
        e_th = jnp.arctan2(jnp.sin(e_th), jnp.cos(e_th))
        e_pos = jnp.hypot(th[..., 6] - Wj["tgt"][..., 3], th[..., 7] - Wj["tgt"][..., 4])
        return e_r, e_vx, e_th, e_pos

    def loss(z):
        e_r, e_vx, e_th, e_pos = errors(z)
        cap = lambda x: jnp.minimum(F.huber(x), 20.0)   # noqa: E731
        l_rv = jnp.where(cmp[None], cap(e_r / 0.3) + cap(e_vx / 0.2), 0.0).sum(1) / cmp.sum()
        l_p = (cap(e_th / 0.05) + cap(e_pos / 0.1)).mean(1)
        l = l_rv + l_p
        return jnp.mean(jnp.where(jnp.isfinite(l), l, 1e3))
    return jax.jit(jax.vmap(loss)), jax.jit(errors)


def report(errs, label):
    e_r, e_vx, e_th, e_pos = [np.asarray(e) for e in errs]
    k1, k05 = PRE + 24, PRE + 11
    rm = lambda e, k: float(np.sqrt(np.nanmean(e[:, k] ** 2)))   # noqa: E731
    return {"label": label, "r_1": rm(e_r, k1), "vx_1": rm(e_vx, k1), "yaw_deg_0.5": float(np.degrees(rm(e_th, 11))),
            "yaw_deg_1": float(np.degrees(rm(e_th, 24))), "pos_0.5": rm(e_pos, 11), "pos_1": rm(e_pos, 24),
            "median_yaw_deg_1": float(np.degrees(np.nanmedian(np.abs(e_th[:, 24])))),
            "median_pos_1": float(np.nanmedian(e_pos[:, 24]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "fit_sessions_v3.json"))
    ap.add_argument("--maxiter", type=int, default=60)
    ap.add_argument("--popsize", type=int, default=6)
    ap.add_argument("--max-windows", type=int, default=1500)
    ap.add_argument("--sessions", default=None)
    ap.add_argument("--prior", type=float, default=0.0, help="pull towards the told car: + w * mean(((z - told) / "
                    "bound width)^2) over the dynamics parameters (closest data-consistent car)")
    ap.add_argument("--bounds", default=None, help='JSON {"name": [lo, hi]}: override fit bounds (constrained refit)')
    a = ap.parse_args()
    if a.bounds:   # constrained refit (2026-11-22): does the recording stay explainable inside narrower ranges?
        ov = json.loads(a.bounds)
        assert all(k in NAMES for k in ov), ov
        PARAMS[:] = [(n, k, *ov[n]) if n in ov else (n, k, lo, hi) for n, k, lo, hi in PARAMS]
    base, told = F.base_ep()
    z0 = []
    for n, kind, lo, hi in PARAMS:
        v = 1.0 if kind == "f" else float(base[n]) if (kind == "a" and n in base) else 0.0
        z0.append(np.clip(v, lo, hi))
    z0 = np.array(z0, np.float32)
    for n, v in (("steer_asym", 0.0), ("delay_steer", 0.04), ("delay_accel", 0.04), ("obs_r_lag", 1.0),
                 ("obs_r_scale", 1.0), ("obs_vx_lag", 0.0), ("obs_vx_tau", 0.06)):
        z0[NAMES.index(n)] = v
    z0 = np.clip(z0.astype(np.float64), [p[2] + 1e-6 for p in PARAMS], [p[3] - 1e-6 for p in PARAMS])   # inside overridden bounds (float64: DE checks x0 exactly)
    by = {}
    for f, s in RC.files().items():
        by.setdefault(s, []).append(f)
    by["ALL"] = [f for fl in list(by.values()) for f in fl]
    out = json.load(open(a.out)) if os.path.exists(a.out) else {}
    rng = np.random.default_rng(0)
    bounds = [(p[2], p[3]) for p in PARAMS]
    for sess, fl in by.items():
        if (a.sessions and sess not in a.sessions.split(",")) or sess in out:
            continue
        t0 = time.time()
        recs, t_off = [], 0.0
        for f in fl:
            raw = RC.read(f)
            if not RC.consistency(raw)["ok"]:
                continue
            rec, sv, g = prepare(raw)
            recs.append((rec, t_off))
            t_off += len(rec["vx"]) * 0.04
        Wtr = F.cat([F.windows(r, blocks=(0, 1, 2), t_offset=o) for r, o in recs])
        Wva = F.cat([F.windows(r, blocks=(3,), t_offset=o) for r, o in recs])
        nmax = a.max_windows * (2 if sess == "ALL" else 1)
        if len(Wtr["t"]) > nmax:
            idx = np.sort(rng.choice(len(Wtr["t"]), nmax, replace=False))
            Wtr = {k: v[idx] for k, v in Wtr.items()}
        if len(Wva["t"]) > nmax // 2:
            idx = np.sort(rng.choice(len(Wva["t"]), nmax // 2, replace=False))
            Wva = {k: v[idx] for k, v in Wva.items()}
        lossv, _ = make_loss(base, Wtr)

        nd_ = len(DYN)
        zp = z0.copy()      # prior centre = the told car as HW's world uses it (delays: the told 0.08 s)
        for n_ in ("delay_steer", "delay_accel"):
            zp[NAMES.index(n_)] = 0.08
        width = np.array([hi - lo for _, _, lo, hi in PARAMS[:nd_]], np.float32)

        def f_data(X):
            Z = np.atleast_2d(X.T).astype(np.float32)
            return np.concatenate([np.asarray(lossv(jnp.asarray(Z[k:k + 8]))) for k in range(0, len(Z), 8)])

        def f(X):
            Z = np.atleast_2d(X.T).astype(np.float32)
            pen = a.prior * (((Z[:, :nd_] - zp[None, :nd_]) / width) ** 2).mean(1)
            return f_data(X) + pen
        res = differential_evolution(f, bounds, vectorized=True, updating="deferred", popsize=a.popsize,
                                     maxiter=a.maxiter, tol=0, atol=0, seed=0, polish=False, x0=z0, init="sobol")
        z = res.x.astype(np.float32)
        _, err_va = make_loss(base, Wva)
        rep = {"car_file_val": report(err_va(jnp.asarray(z0)), "car file"), "fit_val": report(err_va(jnp.asarray(z)), "fit")}
        fitted = {n: float(v) for n, v in zip(NAMES, z)}
        at_bound = [n for n, (lo, hi) in zip(NAMES, bounds) if min(fitted[n] - lo, hi - fitted[n]) < 0.01 * (hi - lo)]
        print(f"\n=== {sess}: {len(recs)} recordings, {t_off:.0f} s, windows {len(Wtr['t'])}/{len(Wva['t'])}; "
              f"loss {float(f(z0[:, None])[0]):.3f} -> {res.fun:.3f} ({time.time() - t0:.0f} s)")
        for r in rep.values():
            print(f"  {r['label']:9s} val: r(1s) {r['r_1']:.3f}  vx(1s) {r['vx_1']:.3f}  yaw {r['yaw_deg_0.5']:.1f}/{r['yaw_deg_1']:.1f} deg  "
                  f"pos {r['pos_0.5']:.3f}/{r['pos_1']:.3f} m  (median 1 s: {r['median_yaw_deg_1']:.1f} deg, {r['median_pos_1']:.3f} m)")
        print("  obs lags: r_lag %.2f steps (%.0f ms), r_scale %.3f, vx_lag %.2f steps, vx_tau %.3f s" % (
            fitted["obs_r_lag"], 40 * fitted["obs_r_lag"], fitted["obs_r_scale"], fitted["obs_vx_lag"], fitted["obs_vx_tau"]))
        print("  delays: steer %.3f s, accel %.3f s | at bound: %s" % (fitted["delay_steer"], fitted["delay_accel"], at_bound or "none"),
              flush=True)
        dl = float(f_data(z[:, None])[0])
        print(f"  data loss {dl:.3f} (prior {a.prior})", flush=True)
        out[sess] = {"fitted": fitted, "at_bound": at_bound, "loss": float(res.fun), "data_loss": dl, "prior": a.prior,
                     "report": rep,
                     "told": {k: float(v) for k, v in told.items()}}
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
