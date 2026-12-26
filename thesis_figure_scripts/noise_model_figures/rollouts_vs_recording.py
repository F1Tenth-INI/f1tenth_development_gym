"""Variant of fan.py: the lateral velocity v_y is part of the fitted initial state. At the end of
the pre-roll, each window's v_y gets an offset dvy from the grid DVY_GRID, the one that minimizes that window's loss;
the deterministic model parameters are refitted (differential evolution, started from fan_fit.json) with this inner
minimization. The noise levels are those of fan_fit.json. Plots: every branch with its own dvy, fitted on its first
1 s. Fit file fan_vy_fit.json.

Original description (fan.py):
Thesis figure: one recording of the physical car (2026-11-16 IPZ53 bag); from a few recorded
states, open-loop predictions of 1 s with the recorded commands:
  - noise model: K cars drawn from the disturbance model around the car fitted to the bag (disturbances.yaml v10,
    real-car centre, lambda 1), each with its own observation parameters (observation.yaml), the predicted state
    passed through the observation model (dynamics/observation.py) like the simulator's controller sees it;
  - plain Pacejka fitted to the bag (vx_branches_pacejka_fit.json, see vx_branches.py), no observation model.
Writes candidate plots (yaw rate, v_x, v_x-v_y path) for the stretch where the Pacejka predictions are worst.

    cd <gym> && PYTHONNOUSERSITE=1 JAX_PLATFORMS=cpu ~/miniconda3/envs/de/bin/python \
        thesis_figure_scripts/noise_model_figures/rollouts_vs_recording.py OUT_DIR [CHANNEL T0 SEG]
"""
import json
import os
import sys

os.environ.setdefault("FIT_CAR", "yokomo1_sysid_car_parameters.yml")
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")   # 8 CPU devices: population in parallel
HERE = os.path.dirname(os.path.abspath(__file__))
GYM = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(GYM, "RandomizedSimulator", "identification"))
import fit_real as F  # noqa: E402
import fit_real3 as F3  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import recordings as RC  # noqa: E402
from RandomizedSimulator.vehicle_model import disturbances as D  # noqa: E402
from RandomizedSimulator.vehicle_model import observation as OB  # noqa: E402

M = F.M
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
SESSION = "2026_11_16_IPZ53"
K = 16
PRE, H, SUB = F.PRE, F.H, F.SUB
PH = int(os.environ.get("FAN_PH", 4 * H))   # plotted rollouts (default 4 s); fits use 1 s, the two-factor calibration PH

rec, _, _ = F3.prepare(RC.read([f for f, s in RC.files().items() if s == SESSION][0]))
n = len(rec["vx"])
base, told = F.base_ep()


DVY_GRID = jnp.linspace(-0.6, 0.6, 13)


def rollout(ep, op, car0, buf, u, meas, key, observe, dvy=0.0):
    """Pre-roll: yaw rate, v_x, heading, pose reset to the measurement (a branch starts at the recorded state);
    returns (PRE+H, 10): the observed state (observe=True) or the true state."""
    s = M.init_state(car0, ep)
    s = dict(s, buf=buf, applied=buf[0])
    os_ = OB.init(op, jnp.asarray(car0))

    def step(c, xs):
        s, os_, key = c
        uu, mm, reset, last = xs
        key, k1, k2 = jax.random.split(key, 3)

        def sub(c2, kk):
            s, os_ = c2
            s, _ = M.step(ep, s, uu, kk)
            return (s, OB.push(os_, s["car"])), None
        (s, os_), _ = jax.lax.scan(sub, (s, os_), jax.random.split(k1, SUB))
        car = s["car"]
        th = mm[2]
        fixed = car.at[0].set((mm[0] - op["r_bias"]) / op["r_scale"]).at[1].set((mm[1] - op["vx_offset"]) / op["vx_scale"]).at[3].set(th).at[4].set(jnp.cos(th)).at[5].set(jnp.sin(th))
        fixed = fixed.at[6].set(mm[3]).at[7].set(mm[4])
        if meas.shape[1] > 5:                             # measured lateral velocity (pose-derived) and slip angle
            fixed = fixed.at[2].set(mm[5]).at[8].set(jnp.arctan2(mm[5], jnp.maximum(jnp.abs(mm[1]), 0.5)))
        car = jnp.where(reset, fixed, car)
        vy_new = car[2] + dvy                               # fitted lateral velocity at the end of the pre-roll
        car = jnp.where(last, car.at[2].set(vy_new).at[8].set(jnp.arctan2(vy_new, jnp.maximum(jnp.abs(car[1]), 0.5))), car)
        s = dict(s, car=car)
        # pre-roll: the observer's history of this control step and its EKF state are the recorded state too,
        # and the reported yaw rate / v_x are the recorded ones (a branch starts exactly at the recording)
        hist = os_["hist"]
        hist = jnp.where(reset, hist.at[:SUB].set(car), hist.at[0].set(car))
        lag = jnp.where(reset, car[jnp.array([1, 2, 0])], os_["lag"])
        os_ = dict(os_, hist=hist, lag=lag)
        o, os_ = OB.observe(op, os_, uu[0], k2)
        o = jnp.where(reset, o.at[0].set(mm[0]).at[1].set(mm[1]), o)
        return (s, os_, key), jnp.where(observe, o, car)
    hh = u.shape[0] - PRE                                  # horizon from the command sequence (static)
    meas_full = jnp.concatenate([meas, jnp.zeros((hh, meas.shape[1]))])
    reset = jnp.arange(PRE + hh) < PRE
    last = jnp.arange(PRE + hh) == PRE - 1
    _, traj = jax.lax.scan(step, (s, os_, key), (u, meas_full, reset, last))
    return traj


VY0 = bool(os.environ.get("FAN_VY0"))
_k = 3
_vxw = np.r_[np.zeros(_k), (rec["x"][2 * _k:] - rec["x"][:-2 * _k]) / (2 * _k * 0.04), np.zeros(_k)]
_vyw = np.r_[np.zeros(_k), (rec["y"][2 * _k:] - rec["y"][:-2 * _k]) / (2 * _k * 0.04), np.zeros(_k)]
VY_REC = -np.sin(rec["th"]) * _vxw + np.cos(rec["th"]) * _vyw


def window(i, h=H):
    j = i - PRE
    d0 = rec["steer"][j - 1]
    lf, lr = 0.13, 0.12
    car0 = np.array([rec["r"][j], rec["vx"][j], rec["vx"][j] * np.tan(d0) * lr / (lf + lr), rec["th"][j],
                     np.cos(rec["th"][j]), np.sin(rec["th"][j]), rec["x"][j], rec["y"][j], 0.0, d0], np.float32)
    k = j - 1 - np.arange(M.DELAY_SLOTS) // SUB
    buf = np.stack([rec["steer"][np.maximum(k, 0)], rec["acc"][np.maximum(k, 0)]], 1).astype(np.float32)
    u = np.stack([rec["steer"][j:i + h], rec["acc"][j:i + h]], 1).astype(np.float32)
    meas = np.stack([rec["r"], rec["vx"], rec["th"], rec["x"], rec["y"]], 1)[j + 1:i + 1].astype(np.float32)
    if VY0:     # (the car slides there): lateral velocity from the pose, body frame, +-3 steps
        meas = np.concatenate([meas, VY_REC[j + 1:i + 1, None].astype(np.float32)], 1)
        car0[2], car0[8] = VY_REC[j], np.arctan2(VY_REC[j], max(abs(rec["vx"][j]), 0.5))
    return car0, buf, u, meas


def batch(starts, h=H):
    w = [window(i, h) for i in starts]
    return [jnp.asarray(np.stack([x[k] for x in w])) for k in range(4)]


key0 = jax.random.PRNGKey(0)
OP_NEUTRAL = {k: jnp.float32(v) for k, v in (OB.NEUTRAL | {"on_" + g: 0.0 for g in OB.GROUPS}).items()}
# (start, car) grid: noise model observed; Pacejka true state
roll_noise = jax.jit(jax.vmap(jax.vmap(lambda ep, op, c, b, u, m, kk: rollout(ep, op, c, b, u, m, kk, True),
                                       in_axes=(0, 0, None, None, None, None, 0)),
                              in_axes=(None, None, 0, 0, 0, 0, 0)))


def fit_dvy(ep, op, observe, Wl, starts):
    """Per start, the v_y offset of DVY_GRID that minimizes the fit loss over the first 1 s (H steps)."""
    tg = np.stack([np.stack([rec[k][i + 1:i + H + 1] for k in ("r", "vx", "th", "x", "y")], 1) for i in starts]).astype(np.float32)
    Wd = {"tgt": jnp.asarray(tg), "meas": jnp.asarray(Wl[3])}
    cap = lambda x: jnp.minimum(F.huber(x), 20.0)    # noqa: E731

    def per(dv):
        tr = jax.vmap(lambda c, b, u, m: rollout(ep, op, c, b, u, m, key0, observe, dv))(*Wl)[:, PRE:PRE + H]
        e_r, e_vx, e_th, e_pos = F.window_errors(tr, Wd)
        l = (cap(e_r / 0.3) + cap(e_vx / 0.2) + cap(e_th / 0.05) + cap(e_pos / 0.1)).mean(1)
        return jnp.where(jnp.isfinite(l), l, 1e9)
    L = jax.jit(lambda: jax.lax.map(per, DVY_GRID))()
    return np.asarray(DVY_GRID)[np.asarray(jnp.argmin(L, 0))]


roll_dv = lambda ep, op, observe: jax.jit(jax.vmap(lambda c, b, u, m, dv: rollout(ep, op, c, b, u, m, key0, observe, dv)))  # noqa: E731
roll_noise_dv = jax.jit(jax.vmap(jax.vmap(lambda ep, op, c, b, u, m, kk, dv: rollout(ep, op, c, b, u, m, kk, True, dv),
                                          in_axes=(0, 0, None, None, None, None, 0, None)),
                                 in_axes=(None, None, 0, 0, 0, 0, 0, 0)))
# ================================================================================================ fits (cached)
# Parameter vector z = car parameters (fit_real.PARAMS) + deterministic observation parameters (OBS_FIT).
#   Pacejka:     only PAC_NAMES free, steering / drive extras and the observation model neutral (= gym Pacejka)
#   noise model: all free, started from the Pacejka solution (which it contains)
# Both: all training windows (blocks 0-2 of every 4 x 10 s, stride 3), the fit_real loss (yaw rate, v_x, heading,
# position over 1 s), differential evolution until the best loss improves by < 0.002 over 30 generations.
# Then the noise LEVELS of the noise model (command noise, gyro and v_x measurement noise) are fitted by the CRPS of
# NS sampled trajectories per window (common random numbers), with the deterministic parameters fixed.
from scipy.optimize import differential_evolution  # noqa: E402

OBS_FIT = [("ekf_delay", 0.0, 0.06), ("ekf_tau", 0.0, 0.08), ("r_delay", 0.0, 0.04), ("r_scale", 0.95, 1.15),
           ("r_bias", -0.05, 0.05), ("vx_scale", 0.9, 1.1), ("vx_offset", -0.1, 0.1), ("pose_delay", 0.0, 0.04)]
# noise levels (v2): per sample a perturbed car (log-normal factors on tire / inertia / steering / drive parameters,
# shifted delays) and a random residual network (disturbance group "residual"), plus command noise and measurement noise
NOISE_FIT_P = [("sigma_car", 0.0, 0.3), ("sigma_delay", 0.0, 0.04), ("res_ax", 0.0, 2.0), ("res_ay", 0.0, 2.0),
               ("res_yaw", 0.0, 5.0), ("steer_std", 0.0, 0.1), ("steer_tau", 0.02, 1.0), ("accel_std", 0.0, 2.0),
               ("accel_tau", 0.02, 1.0), ("r_std", 0.0, 0.2), ("r_noise_tau", 0.0, 0.2), ("vx_std", 0.0, 0.2)]
CAR_PERT = ["mu", "B_f", "B_r", "C_f", "C_r", "D_r", "I_z", "servo_p", "steering_multiplier", "accel_multiplier",
            "brake_multiplier"]
PAC_NAMES = ["mu", "B_f", "B_r", "C_f", "C_r", "D_r", "I_z", "servo_p", "steering_multiplier", "accel_multiplier",
             "brake_multiplier", "a_max", "c_rr", "delay_steer", "delay_accel"]
ND = len(F.PARAMS)
NAMES_ALL = F.NAMES + [o[0] for o in OBS_FIT]
BOUNDS_ALL = [(p_[2], p_[3]) for p_ in F.PARAMS] + [(lo, hi) for _, lo, hi in OBS_FIT]
FIT_FILE = os.path.join(HERE, "data", "fan_vy_fit.json")
FIT_OLD = json.load(open(os.path.join(HERE, "data", "fan_fit.json")))
NS = 16


def op_from(zo, noise=None):
    op = dict(OP_NEUTRAL)
    for k_, (nm, _, _) in enumerate(OBS_FIT):
        op[nm] = zo[k_]
    if noise is not None:
        op["r_std"], op["r_noise_tau"], op["vx_std"] = noise[9], noise[10], noise[11]
    return op


_r = np.random.default_rng(11)          # fixed standard draws per sample (common random numbers)
DRAWS = {"zc": _r.normal(size=(NS, len(CAR_PERT))), "zd": _r.normal(size=(NS, 2)),
         "w1": _r.normal(0.0, 1.0 / np.sqrt(M.RES_IN), (NS, M.RES_HIDDEN, M.RES_IN)),
         "b1": _r.normal(0.0, 0.5, (NS, M.RES_HIDDEN)), "w2": _r.normal(0.0, 1.0 / np.sqrt(M.RES_HIDDEN), (NS, 3, M.RES_HIDDEN)),
         "b2": _r.normal(0.0, 0.3, (NS, 3))}
DRAWS = {k: jnp.asarray(v, jnp.float32) for k, v in DRAWS.items()}


def ep_from(zd, noise=None, dr=None):
    """dr: one sample's draws (DRAWS[k]); with noise the car is perturbed and gets its residual network."""
    ep = F.make_ep(base, zd)
    if noise is not None:
        if dr is not None:
            for i_, p_ in enumerate(CAR_PERT):
                ep[p_] = ep[p_] * jnp.exp(noise[0] * dr["zc"][i_])
            ep["delay_steer"] = jnp.maximum(ep["delay_steer"] + noise[1] * dr["zd"][0], 0.0)
            ep["delay_accel"] = jnp.maximum(ep["delay_accel"] + noise[1] * dr["zd"][1], 0.0)
            ep["res_w1"], ep["res_b1"], ep["res_w2"], ep["res_b2"] = dr["w1"], dr["b1"], dr["w2"], dr["b2"]
            ep["res_scale"] = jnp.stack([noise[2], noise[3], noise[4]])
        # 2-D OU command noise, uncorrelated channels (disturbances.command_noise with rho 0)
        std, tau = jnp.stack([noise[5], noise[7]]), jnp.stack([noise[6], noise[8]])
        dec = jnp.exp(-M.DT / tau)
        ep = dict(ep, cmd_noise_decay=dec, cmd_noise_chol=jnp.diag(std * jnp.sqrt(1.0 - dec ** 2)))
    return ep


def jw(W):
    return {k: jnp.asarray(v) for k, v in W.items()}


def det_loss_fn(W):
    Wj = jw(W)

    def loss(z):
        ep, op = ep_from(z[:ND]), op_from(z[ND:])
        cap = lambda x: jnp.minimum(F.huber(x), 20.0)    # noqa: E731

        def per_dvy(dv):                                   # (N,) loss of every window with this v_y offset
            traj = jax.vmap(lambda c, b, u, m: rollout(ep, op, c, b, u, m, key0, True, dv))(
                Wj["car0"], Wj["buf"], Wj["u"], Wj["meas"])[:, PRE:]
            e_r, e_vx, e_th, e_pos = F.window_errors(traj, Wj)
            l = cap(e_r / 0.3) + cap(e_vx / 0.2) + cap(e_th / 0.05) + cap(e_pos / 0.1)
            fin = jnp.isfinite(l).all(1)
            return jnp.where(fin, l.mean(1), 1e3)
        L = jax.lax.map(per_dvy, DVY_GRID)                 # (G, N)
        return jnp.mean(L.min(0))                          # each window with its best v_y
    return jax.pmap(jax.vmap(loss))


NDEV = jax.local_device_count()


def chunk(lv, Z, per=2):
    """Evaluate a pmapped(vmapped) loss on the rows of Z, NDEV x per at a time."""
    Z = np.asarray(Z, np.float32)
    m = NDEV * per
    out = []
    for k in range(0, len(Z), m):
        B = Z[k:k + m]
        P = np.concatenate([B, np.repeat(B[-1:], m - len(B), 0)])
        out.append(np.asarray(lv(jnp.asarray(P.reshape(NDEV, per, -1)))).reshape(-1)[:len(B)])
    return np.concatenate(out)


def samples_fn(W, zdet, ch=(0, 1)):
    """(noise params) -> observed (r, v_x) of NS sampled trajectories per window, (NS, N, H, 2)."""
    Wj = jw(W)
    N = len(W["t"])
    keys = jax.random.split(jax.random.PRNGKey(7), NS * N).reshape(NS, N, 2)
    zd, zo = jnp.asarray(zdet[:ND]), jnp.asarray(zdet[ND:])

    def run(nz):
        op = op_from(zo, nz)

        def per_sample(dr, kk):
            ep = ep_from(zd, nz, dr)
            return jax.vmap(lambda c, b, u, m, k1: rollout(ep, op, c, b, u, m, k1, True))(
                Wj["car0"], Wj["buf"], Wj["u"], Wj["meas"], kk)
        tr = jax.vmap(per_sample)(DRAWS, keys)
        return tr[:, :, PRE:][..., jnp.array(ch)]
    return run


def crps(X, y):
    """Sample CRPS per (window, step, channel); X (NS, N, H, 2), y (N, H, 2)."""
    a = jnp.abs(X - y[None]).mean(0)
    b = jnp.abs(X[:, None] - X[None]).mean((0, 1))
    return a - 0.5 * b


def de(f_batch, bounds, x0, label, pop=8, max_gen=400, ckpt=None):
    hist = []
    best = [np.inf, None]

    def f(X):
        Z = np.atleast_2d(X.T).astype(np.float32)
        v = f_batch(Z)
        if float(np.min(v)) < best[0]:
            best[0], best[1] = float(np.min(v)), Z[int(np.argmin(v))].tolist()
        return v

    def cb(xk, convergence=None):
        hist.append(best[0])
        g = len(hist)
        if g % 10 == 0:
            print(f"  {label} gen {g}: best {best[0]:.4f}", flush=True)
            if ckpt:
                json.dump({"gen": g, "best": best[0], "x": best[1]}, open(ckpt, "w"))
        return g >= 40 and hist[-31] - hist[-1] < 0.002

    res = differential_evolution(f, bounds, vectorized=True, updating="deferred", popsize=pop, maxiter=max_gen,
                                 tol=0, atol=0, seed=0, polish=False, x0=x0, init="sobol", callback=cb)
    return res.x.astype(np.float32), float(res.fun), hist


def at_bounds(z, names, bounds):
    return [n_ for n_, v, (lo, hi) in zip(names, z, bounds) if min(v - lo, hi - v) < 0.01 * (hi - lo)]


Wtr = F.windows(rec, blocks=(0, 1, 2))
Wva = F.windows(rec, blocks=(3,))
z_neutral = []
for name, kind, lo, hi in F.PARAMS:
    v = 1.0 if kind == "f" else float(base[name]) if name in base else 0.0
    z_neutral.append(np.clip(v, lo, hi))
z_neutral = np.array(z_neutral + [0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0], np.float32)
for name, v in (("steer_offset", 0.0), ("steer_asym", 0.0), ("steer_cubic", 0.0), ("accel_deadzone", 0.0),
                ("motor_tau", 0.0), ("delay_steer", 0.04), ("delay_accel", 0.04)):
    z_neutral[NAMES_ALL.index(name)] = v
z_neutral = np.clip(z_neutral, [b_[0] for b_ in BOUNDS_ALL], [b_[1] for b_ in BOUNDS_ALL]).astype(np.float32)

FIT = json.load(open(FIT_FILE)) if os.path.exists(FIT_FILE) else {
    k: v for k, v in FIT_OLD.items() if k not in ("z_pacejka", "z_noise_det", "det", "hist_pacejka", "hist_noise",
                                                    "at_bound_pacejka", "at_bound_noise", "val", "val_cal")}
if "z_noise_det" not in FIT:
    FIT.update(session=SESSION, car=F.CAR, train_windows=int(len(Wtr["t"])), val_windows=int(len(Wva["t"])))
    print(f"windows: train {len(Wtr['t'])}, held out {len(Wva['t'])}", flush=True)
    l_tr, l_va = det_loss_fn(Wtr), det_loss_fn(Wva)
    if os.environ.get("FAN_VY_TIME"):        # cost of one batch of loss evaluations, then exit
        import time
        Z = np.repeat(np.array(FIT_OLD["z_pacejka"], np.float32)[None], NDEV * 2, 0)
        chunk(l_tr, Z)
        t0 = time.time(); v = chunk(l_tr, Z); dt_ = time.time() - t0
        print(f"profiled loss at the old Pacejka fit: {v[0]:.4f} (old loss {FIT_OLD['det']['pacejka']['train_loss']:.4f}); "
              f"{dt_:.2f} s per {len(Z)} evaluations", flush=True)
        sys.exit(0)

    # -- Pacejka (resumable)
    PART = FIT_FILE + ".partial"
    part = json.load(open(PART)) if os.path.exists(PART) else {}
    sel = np.array([NAMES_ALL.index(n_) for n_ in PAC_NAMES])

    def f_pac(Zf):
        Z = np.repeat(z_neutral[None], len(Zf), 0)
        Z[:, sel] = Zf
        return chunk(l_tr, Z)
    bp = [BOUNDS_ALL[i] for i in sel]
    if "zf" in part:
        zf, hp = np.array(part["zf"], np.float32), part["hp"]
    else:
        zf, _, hp = de(f_pac, bp, np.clip(np.array(FIT_OLD["z_pacejka"], np.float64)[sel], [b_[0] + 1e-6 for b_ in bp], [b_[1] - 1e-6 for b_ in bp]), "Pacejka")
        part.update(zf=zf.tolist(), hp=hp)
        json.dump(part, open(PART, "w"))
    z_pac_all = z_neutral.copy()
    z_pac_all[sel] = zf
    # -- noise model, deterministic part, from the Pacejka solution
    x0 = np.clip(np.array(FIT_OLD["z_noise_det"], np.float64), [b_[0] + 1e-6 for b_ in BOUNDS_ALL], [b_[1] - 1e-6 for b_ in BOUNDS_ALL])
    if "zn" in part:
        zn, hn = np.array(part["zn"], np.float32), part["hn"]
    else:
        zn, _, hn = de(lambda Z: chunk(l_tr, Z), BOUNDS_ALL, x0, "noise model")
        part.update(zn=zn.tolist(), hn=hn)
        json.dump(part, open(PART, "w"))
    rep = {}
    for nm, z in (("pacejka", z_pac_all), ("noise_model", zn)):
        rep[nm] = {"train_loss": float(chunk(l_tr, z[None])[0]), "val_loss": float(chunk(l_va, z[None])[0])}
    print("deterministic fits:", json.dumps(rep), flush=True)
    FIT.update(z_pacejka=z_pac_all.tolist(), z_noise_det=zn.tolist(), names=NAMES_ALL, det=rep,
               hist_pacejka=hp, hist_noise=hn,
               at_bound_pacejka=at_bounds(zf, PAC_NAMES, bp), at_bound_noise=at_bounds(zn, NAMES_ALL, BOUNDS_ALL))
    json.dump(FIT, open(FIT_FILE, "w"), indent=1)

# -- noise levels by CRPS (400 training windows, NS samples each)
if "z_noise_levels" not in FIT:
    zn = np.array(FIT["z_noise_det"], np.float32)
    idx = np.sort(np.random.default_rng(1).choice(len(Wtr["t"]), min(200, len(Wtr["t"])), replace=False))
    Wc_ = {k: v[idx] for k, v in Wtr.items()}
    run = samples_fn(Wc_, zn)
    y = jnp.asarray(np.stack([Wc_["tgt"][..., 0], Wc_["tgt"][..., 1]], -1))
    scale = jnp.array([0.3, 0.2])

    def crps_of(nz):
        c = crps(run(nz), y) / scale
        return jnp.where(jnp.isfinite(c), c, 10.0).mean()
    crps_p = jax.pmap(lambda Z: jax.lax.map(crps_of, Z))

    def f_noise(Zn):
        return chunk(crps_p, Zn, per=1)
    bn = [(lo, hi) for _, lo, hi in NOISE_FIT_P]
    z0_noise = np.array([1e-3, 1e-4, 1e-3, 1e-3, 1e-3, 1e-4, 0.05, 1e-3, 0.05, 1e-3, 0.0, 1e-3])
    c0 = float(f_noise(z0_noise[None].astype(np.float32))[0])
    znz, cfit, hz = de(f_noise, bn, z0_noise, "noise levels", pop=6, max_gen=60, ckpt=FIT_FILE + ".levels_partial")
    print(f"noise levels: CRPS {c0:.4f} (no noise) -> {cfit:.4f}", flush=True)
    FIT.update(z_noise_levels=znz.tolist(), noise_names=[o[0] for o in NOISE_FIT_P], crps_train_no_noise=c0,
               crps_train_fit=cfit, hist_levels=hz, at_bound_levels=at_bounds(znz, [o[0] for o in NOISE_FIT_P], bn))
    json.dump(FIT, open(FIT_FILE, "w"), indent=1)

z_pac_all = np.array(FIT["z_pacejka"], np.float32)
z_ndet = np.array(FIT["z_noise_det"], np.float32)
z_lev_fit = np.array(FIT["z_noise_levels"], np.float32)
STD_IDX = [0, 1, 2, 3, 4, 5, 7, 9, 11]          # levels (not correlation times) scaled by the spread factor


def scaled(z, c):
    z = np.array(z, np.float32)
    z[STD_IDX] *= c
    return z


def coverage(X, y):
    lo, hi = np.percentile(X, 5, axis=0), np.percentile(X, 95, axis=0)
    return float(((y >= lo) & (y <= hi)).mean())


# -- spread factor (option 2): one common factor on all fitted noise levels so that the 5-95 % band
# of the samples covers 90 % of the TRAINING windows (yaw rate and v_x, all steps of 1 s pooled); checked held out
if "spread_factor" not in FIT:
    idx = np.sort(np.random.default_rng(1).choice(len(Wtr["t"]), min(200, len(Wtr["t"])), replace=False))
    Wc_ = {k: v[idx] for k, v in Wtr.items()}
    runc = jax.jit(samples_fn(Wc_, np.array(FIT["z_noise_det"], np.float32)))
    yc = np.stack([Wc_["tgt"][..., 0], Wc_["tgt"][..., 1]], -1)
    grid = {}
    for c in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0):
        grid[c] = coverage(np.asarray(runc(jnp.asarray(scaled(z_lev_fit, c)))), yc)
        print(f"  spread factor {c}: training coverage {grid[c]:.3f}", flush=True)
    cs = sorted(grid)
    cov = [grid[c] for c in cs]
    lo_c = max([c for c in cs if grid[c] < 0.9], default=cs[0])
    hi_c = min([c for c in cs if grid[c] >= 0.9], default=cs[-1])
    for _ in range(6):                                     # bisection between the bracketing grid points
        mid = 0.5 * (lo_c + hi_c)
        cm = coverage(np.asarray(runc(jnp.asarray(scaled(z_lev_fit, mid)))), yc)
        print(f"  spread factor {mid:.3f}: training coverage {cm:.3f}", flush=True)
        lo_c, hi_c = (mid, hi_c) if cm < 0.9 else (lo_c, mid)
    FIT.update(spread_factor=float(hi_c), spread_grid={str(k): v for k, v in grid.items()})
    FIT.pop("val_cal", None)
    json.dump(FIT, open(FIT_FILE, "w"), indent=1)
print("spread factor", FIT["spread_factor"], flush=True)
# -- two spread factors (v_x spread too wide with one factor): longitudinal sources (accel command
# noise, longitudinal residual, v_x measurement noise) scaled by c_lon, lateral / yaw sources (steering noise, lateral
# and yaw residual, gyro noise) by c_lat, the shared car-parameter and delay spread by min(c_lon, c_lat); calibrated
# so that the 5-95 % band covers 90 % of v_x (c_lon) and of the yaw rate (c_lat) over the plotted horizon PH, on
# training starts; checked on held-out starts
LON_IDX, LAT_IDX, SHARED_IDX = [2, 7, 11], [3, 4, 5, 9], [0, 1]


def scaled2(z, c_lon, c_lat):
    z = np.array(z, np.float32)
    z[LON_IDX] *= c_lon
    z[LAT_IDX] *= c_lat
    z[SHARED_IDX] *= min(c_lon, c_lat)
    return z


def long_starts(pool, n, seed):
    ok = [i for i in sorted(pool) if all(i + k in pool for k in range(0, PH, H))]
    rng_ = np.random.default_rng(seed)
    return sorted(rng_.choice(ok, min(n, len(ok)), replace=False).tolist()) if ok else []


valid = set(np.round(F.windows(rec, stride=1, blocks=(0, 1, 2, 3))["t"] / 0.04).astype(int).tolist())
held = set(np.round(F.windows(rec, stride=1, blocks=(3,))["t"] / 0.04).astype(int).tolist())
cand = sorted(valid)
train_pool = set(cand) - held
CKEY = f"spread2_{PH}"
if CKEY not in FIT:
    def setup(starts):
        Wl = dict(zip(("car0", "buf", "u", "meas"), [np.asarray(x) for x in batch(starts, PH)]))
        Wl["t"] = np.array(starts, np.float32)
        y = np.stack([np.stack([rec["r"][i + 1:i + PH + 1], rec["vx"][i + 1:i + PH + 1]], 1) for i in starts])
        return jax.jit(samples_fn(Wl, z_ndet)), y
    st_tr = long_starts(train_pool, 200, 3)
    st_va = long_starts(held, 200, 4)
    run_tr, y_tr = setup(st_tr)

    def cov_ch(c_lon, c_lat, run=run_tr, y=y_tr):
        X = np.asarray(run(jnp.asarray(scaled2(z_lev_fit, c_lon, c_lat))))
        lo, hi = np.percentile(X, 5, axis=0), np.percentile(X, 95, axis=0)
        return ((y >= lo) & (y <= hi)).mean((0, 1))            # (yaw rate, v_x)

    def bisect(fn, lo=0.05, hi=4.0, it=10):
        for _ in range(it):
            mid = (lo * hi) ** 0.5                             # geometric bisection
            lo, hi = (mid, hi) if fn(mid) < 0.9 else (lo, mid)
        return hi
    c_lon, c_lat = 1.0, 1.0
    for rnd in range(2):
        c_lat = bisect(lambda c: cov_ch(c_lon, c)[0])
        c_lon = bisect(lambda c: cov_ch(c, c_lat)[1])
        print(f"  calibration round {rnd}: c_lon {c_lon:.3f}, c_lat {c_lat:.3f}, training coverage {cov_ch(c_lon, c_lat)}", flush=True)
    run_va, y_va = setup(st_va)
    cv = cov_ch(c_lon, c_lat, run_va, y_va)
    cv1 = cov_ch(1.0, 1.0, run_va, y_va)
    FIT[CKEY] = {"c_lon": c_lon, "c_lat": c_lat, "train_starts": len(st_tr), "val_starts": len(st_va),
                 "train_cov": cov_ch(c_lon, c_lat).tolist(), "val_cov": cv.tolist(), "val_cov_unscaled": cv1.tolist(),
                 "horizon_s": PH * 0.04}
    json.dump(FIT, open(FIT_FILE, "w"), indent=1)
print("two-factor calibration:", json.dumps(FIT[CKEY]), flush=True)
z_lev = scaled2(z_lev_fit, FIT[CKEY]["c_lon"], FIT[CKEY]["c_lat"])
if os.environ.get("FAN_STATS"):    # drift of the fitted Pacejka model per measured channel
    ph4 = 4 * H
    ph4 = int(os.environ.get("FAN_STATS_H", ph4))
    pool_ = {"train": set(cand) - held, "held": held}[os.environ.get("FAN_STATS_SET", "held")]
    sts = [i for i in cand if i in pool_ and all(i + k in pool_ for k in range(0, ph4, H))]
    sts = sorted(np.random.default_rng(0).choice(sts, min(400, len(sts)), replace=False).tolist())
    Wl = batch(sts, ph4)
    if os.environ.get("FAN_STATS_MODEL") == "noise":   # the noise model's car without noise, seen through its observation model
        ep_s, op_s, obs_s = ep_from(jnp.asarray(z_ndet[:ND])), op_from(jnp.asarray(z_ndet[ND:])), True
    else:
        ep_s, op_s, obs_s = ep_from(jnp.asarray(z_pac_all[:ND])), OP_NEUTRAL, False
    dv_s = fit_dvy(ep_s, op_s, obs_s, Wl, sts) if os.environ.get("FAN_VYFIT", "1") == "1" else np.zeros(len(sts), np.float32)
    print(f"fitted v_y offsets: median |dvy| {np.median(np.abs(dv_s)):.2f} m/s, at the grid edge {np.mean(np.abs(dv_s) >= 0.59):.2f}", flush=True)
    tr = np.asarray(roll_dv(ep_s, op_s, obs_s)(*Wl, jnp.asarray(dv_s, jnp.float32)))[:, PRE:]
    tgt = lambda key: np.stack([rec[key][i + 1:i + ph4 + 1] for i in sts])   # noqa: E731
    dth = np.angle(np.exp(1j * (tr[..., 3] - tgt("th"))))
    dpos = np.hypot(tr[..., 6] - tgt("x"), tr[..., 7] - tgt("y"))
    rows = {"yaw rate (rad/s)": np.abs(tr[..., 0] - tgt("r")), "v_x (m/s)": np.abs(tr[..., 1] - tgt("vx")),
            "heading (deg)": np.degrees(np.abs(dth)), "position (m)": dpos}
    scale = {"yaw rate (rad/s)": np.std(rec["r"]), "v_x (m/s)": np.std(rec["vx"]), "heading (deg)": 0, "position (m)": 0}
    print(f"{len(sts)} starts; median |error| at 0.5 / 1 / 2 / 4 s (90th pct at 4 s); signal std")
    for k, e in rows.items():
        q = [np.median(e[:, min(int(t / 0.04), ph4) - 1]) for t in (0.5, 1, 2, 4)]
        print(f"  {k:18s} " + " / ".join(f"{v:.3f}" for v in q) + f"  (p90 {np.percentile(e[:, -1], 90):.3f})  std {scale[k]:.3f}")
    dist = np.stack([np.sum(np.hypot(np.diff(rec['x'][i:i + ph4 + 1]), np.diff(rec['y'][i:i + ph4 + 1]))) for i in sts])
    print(f"  distance driven in 4 s: median {np.median(dist):.2f} m")
    sys.exit(0)
FIT.pop("val_cal", None)

# -- noise levels refitted to the POSITION: CRPS of the observed x and y of NS samples over PH on
# 200 training starts, deterministic parameters fixed, started from the (r, v_x) fit; then one spread factor so that
# the 5-95 % band covers 90 % of the recorded x and y of the training starts; checked on held-out starts
XKEY = f"xy_{PH}"
if os.environ.get("FAN_XY_PARTIAL"):      # intermediate plot from the running fit's checkpoint (no spread factor)
    _ck = json.load(open(FIT_FILE + ".xy_partial"))
    print(f"x-y checkpoint: gen {_ck['gen']}, CRPS {_ck['best']:.4f}", flush=True)
    FIT[XKEY] = {"z": _ck["x"], "factor": 1.0}
    FIT_FILE = FIT_FILE + ".partial_view"            # never overwrite the real fit file from this mode
if XKEY not in FIT:
    st_tr = long_starts(train_pool, 200, 5)
    st_va = long_starts(held, 200, 6)

    def setup_xy(starts):
        Wl = dict(zip(("car0", "buf", "u", "meas"), [np.asarray(x) for x in batch(starts, PH)]))
        Wl["t"] = np.array(starts, np.float32)
        y = np.stack([np.stack([rec["x"][i + 1:i + PH + 1], rec["y"][i + 1:i + PH + 1]], 1) for i in starts])
        return samples_fn(Wl, z_ndet, ch=(6, 7)), y
    run_xy, y_xy = setup_xy(st_tr)
    yj = jnp.asarray(y_xy)

    def crps_xy(nz):
        c = crps(run_xy(nz), yj) / 0.1
        return jnp.where(jnp.isfinite(c), c, 100.0).mean()
    crps_xy_p = jax.pmap(lambda Z: jax.lax.map(crps_xy, Z))
    bn = [(lo, hi) for _, lo, hi in NOISE_FIT_P]
    x0 = np.clip(z_lev_fit.astype(np.float64), [b_[0] + 1e-6 for b_ in bn], [b_[1] - 1e-6 for b_ in bn])
    c_start = float(chunk(crps_xy_p, x0[None], per=1)[0])
    z_xy, c_xy, h_xy = de(lambda Z: chunk(crps_xy_p, Z, per=1), bn, x0, "noise levels (x, y)", pop=6, max_gen=60,
                          ckpt=FIT_FILE + ".xy_partial")
    print(f"x-y noise fit: CRPS {c_start:.4f} (levels fitted on r, v_x) -> {c_xy:.4f}", flush=True)
    runj = jax.jit(run_xy)

    def cov_xy(c, run=runj, y=y_xy):
        X = np.asarray(run(jnp.asarray(scaled(z_xy, c))))
        lo, hi = np.percentile(X, 5, axis=0), np.percentile(X, 95, axis=0)
        return float(((y >= lo) & (y <= hi)).mean())
    lo_c, hi_c = 0.05, 4.0
    for _ in range(10):
        mid = (lo_c * hi_c) ** 0.5
        lo_c, hi_c = (mid, hi_c) if cov_xy(mid) < 0.9 else (lo_c, mid)
    run_va, y_va = setup_xy(st_va)
    run_va = jax.jit(run_va)
    X_va = np.asarray(run_va(jnp.asarray(scaled(z_xy, hi_c))))
    err_p = np.hypot(*(np.median(X_va, 0) - y_va).transpose(2, 0, 1))
    FIT[XKEY] = {"z": z_xy.tolist(), "crps_start": c_start, "crps_fit": c_xy, "hist": h_xy, "factor": float(hi_c),
                 "train_cov": cov_xy(hi_c), "val_cov": cov_xy(hi_c, run_va, y_va), "val_cov_factor1": cov_xy(1.0, run_va, y_va),
                 "val_median_pos_err_end": float(np.median(err_p[:, -1])),
                 "at_bound": at_bounds(z_xy, [o[0] for o in NOISE_FIT_P], bn), "starts": [len(st_tr), len(st_va)]}
    json.dump(FIT, open(FIT_FILE, "w"), indent=1)
print("x-y noise fit:", json.dumps({k: v for k, v in FIT[XKEY].items() if k not in ("hist",)}), flush=True)
if os.environ.get("FAN_XY"):
    z_lev = scaled(np.array(FIT[XKEY]["z"], np.float32), FIT[XKEY]["factor"])
ep_pac = ep_from(jnp.asarray(z_pac_all[:ND]))
roll_pac = jax.jit(jax.vmap(lambda c, b, u, m: rollout(ep_pac, OP_NEUTRAL, c, b, u, m, key0, False)))
op_n = op_from(jnp.asarray(z_ndet[ND:]), jnp.asarray(z_lev))
eps_k = [ep_from(jnp.asarray(z_ndet[:ND]), jnp.asarray(z_lev), {k: v[k_] for k, v in DRAWS.items()}) for k_ in range(K)]
EPS = jax.tree_util.tree_map(lambda *x: jnp.stack(x), *eps_k)            # K samples of the fitted noise model
OPS = jax.tree_util.tree_map(lambda x: jnp.stack([x] * K), op_n)
roll_centre = jax.jit(jax.vmap(lambda c, b, u, m: rollout(ep_from(jnp.asarray(z_ndet[:ND])), op_from(jnp.asarray(z_ndet[ND:])), c, b, u, m, key0, True)))

# -- calibration on the held-out windows: CRPS (fitted noise vs none vs Pacejka), 5-95 % band coverage, spread / error
for VKEY, ZL in (("val", z_lev_fit), ("val_cal", z_lev)):
  if VKEY not in FIT:
      runv = jax.jit(samples_fn(Wva, z_ndet))
      yv = np.stack([Wva["tgt"][..., 0], Wva["tgt"][..., 1]], -1)
      Xv = np.asarray(runv(jnp.asarray(ZL)))
      X0 = np.asarray(runv(jnp.asarray(np.array([0, 0, 0, 0, 0, 0, 0.05, 0, 0.05, 0, 0, 0], np.float32))))
      Wvj = jw(Wva)
      tpv = np.asarray(roll_pac(Wvj["car0"], Wvj["buf"], Wvj["u"], Wvj["meas"]))[:, PRE:, :2]
      sc = np.array([0.3, 0.2])
      lo_, hi_ = np.percentile(Xv, 5, axis=0), np.percentile(Xv, 95, axis=0)
      cov = ((yv >= lo_) & (yv <= hi_)).mean((0, 1))
      spread = Xv.std(0)
      err_mean = np.abs(Xv.mean(0) - yv)
      val = {"crps_fitted_noise": (np.asarray(crps(jnp.asarray(Xv), jnp.asarray(yv))).mean((0, 1)) / sc).tolist(),
             "crps_no_noise": (np.asarray(crps(jnp.asarray(X0), jnp.asarray(yv))).mean((0, 1)) / sc).tolist(),
             "mae_pacejka": (np.abs(tpv - yv).mean((0, 1)) / sc).tolist(),
             "coverage_5_95": cov.tolist(),
             "coverage_5_95_at_0.5s_1s": [((yv[:, k] >= lo_[:, k]) & (yv[:, k] <= hi_[:, k])).mean(0).tolist() for k in (11, 24)],
             "rms_spread_vs_rms_error_of_mean_1s": [float(np.sqrt((spread[:, 24] ** 2).mean(0))[c]) for c in (0, 1)] +
                                                   [float(np.sqrt((err_mean[:, 24] ** 2).mean(0))[c]) for c in (0, 1)],
             "channels": ["yaw rate (/0.3)", "v_x (/0.2)"]}
      FIT[VKEY] = val
      json.dump(FIT, open(FIT_FILE, "w"), indent=1)
print("held-out calibration (fitted):", json.dumps(FIT["val"]), flush=True)
print("held-out calibration (spread factor):", json.dumps(FIT["val_cal"]), flush=True)
print("fitted noise levels:", dict(zip(FIT["noise_names"], np.round(z_lev, 4).tolist())), "at bounds:",
      FIT.get("at_bound_levels"), "| det at bounds:", FIT.get("at_bound_pacejka"), FIT.get("at_bound_noise"), flush=True)

# ---- valid starts (no wall contact, no localisation jump, not standing) and Pacejka error per start
valid_W = F.windows(rec, stride=1, blocks=(0, 1, 2, 3))
valid = set(np.round(valid_W["t"] / 0.04).astype(int).tolist())
held = set(np.round(F.windows(rec, stride=1, blocks=(3,))["t"] / 0.04).astype(int).tolist())
cand = sorted(valid)
Wc = batch(cand)
tp = np.asarray(roll_pac(*Wc))
tgt = np.stack([np.stack([rec["r"][i + 1:i + H + 1], rec["vx"][i + 1:i + H + 1]], 1) for i in cand])
err_r = np.abs(tp[:, PRE:, 0] - tgt[..., 0]).mean(1)
err_v = np.abs(tp[:, PRE:, 1] - tgt[..., 1]).mean(1)
np.savez(os.path.join(OUT, "errors.npz"), cand=np.array(cand), err_r=err_r, err_v=err_v,
         held=np.array([i in held for i in cand]))
print("mean |err| over 1 s: r %.3f rad/s, vx %.3f m/s over %d starts" % (err_r.mean(), err_v.mean(), len(cand)), flush=True)

hc = [i for i in cand if i in held]                      # held-out comparison, same windows
Wh = batch(hc)
th_ = np.stack([np.stack([rec["r"][i + 1:i + H + 1], rec["vx"][i + 1:i + H + 1]], 1) for i in hc])
tch, tph = np.asarray(roll_centre(*Wh))[:, PRE:], np.asarray(roll_pac(*Wh))[:, PRE:]
held_stats = {nm: {"r_mae": float(np.abs(tr[..., 0] - th_[..., 0]).mean()), "vx_mae": float(np.abs(tr[..., 1] - th_[..., 1]).mean()),
                   "r_rms_1s": float(np.sqrt(np.mean((tr[:, -1, 0] - th_[:, -1, 0]) ** 2))),
                   "vx_rms_1s": float(np.sqrt(np.mean((tr[:, -1, 1] - th_[:, -1, 1]) ** 2)))}
              for nm, tr in (("noise_model", tch), ("pacejka", tph))}
print("held-out (%d starts):" % len(hc), json.dumps(held_stats), flush=True)
json.dump(held_stats, open(os.path.join(OUT, "held_stats.json"), "w"), indent=1)
if len(sys.argv) > 2 and sys.argv[2] == "consec":    # nb consecutive 2 s branches (20 s for nb 10), representative
    channel, nb = sys.argv[3], int(sys.argv[4])
    sc = dict(zip(cand, err_r))
    if os.environ.get("FAN_LOOP"):     # one closed loop: nb (one of 3..8) and start with the path nearly closed
        best_nb, close = None, {}
        for nb_ in range(3, 9):
            span_ = range(0, nb_ * PH, H)
            for a in cand:
                e_ = a + nb_ * PH
                if e_ < len(rec["x"]) and all(a + k in sc for k in span_):
                    close[(nb_, a)] = float(np.hypot(rec["x"][e_] - rec["x"][a], rec["y"][e_] - rec["y"][a]))
        nb = min(range(3, 9), key=lambda n_: np.percentile([d_ for (m_, _), d_ in close.items() if m_ == n_] or [1e9], 10))
        closed = {a: d_ for (m_, a), d_ in close.items() if m_ == nb and d_ < 0.3}
        print(f"loop: {nb} branches ({nb * PH * 0.04:.1f} s), {len(closed)} starts close within 0.3 m", flush=True)
    span = range(0, nb * PH, H)                             # every start and its second half must be valid
    stretches = [(float(np.mean([sc[a + k] for k in span])), a) for a in cand if all(a + k in sc for k in span)
                 and (not os.environ.get("FAN_LOOP") or a in closed)]
    errs = np.array([e for e, _ in stretches])
    med = float(np.median(errs))
    i0 = min(stretches, key=lambda x: abs(x[0] - med))[1]
    if os.environ.get("FAN_I0"):           # pin the loop start (seconds of the recording), e.g. to compare variants
        i0 = int(round(float(os.environ["FAN_I0"]) / 0.04))
    if os.environ.get("FAN_SHIFT"):        # move the start of the loop by this many seconds (same branch layout)
        i0 += int(round(float(os.environ["FAN_SHIFT"]) / 0.04))
    SEG, step = nb * PH * 0.04, PH
    starts = [i0 + k * PH for k in range(nb)]
    bad = [round(i * 0.04, 2) for i in starts if not (i in valid and i + H in valid)]
    if bad:
        print("WARNING: branch starts outside usable data:", bad, flush=True)
    print("consecutive: %d candidate stretches, Pacejka |err_r| median %.3f, chosen %.3f, held-out share %.2f" % (
        len(errs), med, dict((a_, e) for e, a_ in stretches).get(i0, float("nan")), np.mean([i in held for i in starts])))
elif len(sys.argv) > 2:
    channel, T0, SEG = sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
    i0 = int(round(T0 / 0.04))
    nb = int(sys.argv[5]) if len(sys.argv) > 5 else 4       # number of branch points, spread evenly, snapped to valid
    ok2 = np.array(sorted(i for i in valid if i + H in valid and i >= i0 and i + PH <= i0 + int(SEG / 0.04)))
    def greedy(gap):                                         # every valid start at least `gap` steps after the last
        out = [int(ok2[0])]
        for i in ok2[1:]:
            if i - out[-1] >= gap:
                out.append(int(i))
        return out
    gap = max(g for g in range(PH, len(rec["vx"])) if len(greedy(g)) >= nb)   # widest spacing that still gives nb
    starts = greedy(gap)[:nb]
    print(f"branch spacing {gap * 0.04:.2f} s (data with wall contact, saturated steering or jumps skipped)")
else:   # representative held-out stretch: 4 starts 1 s apart, mean Pacejka yaw-rate error closest to the median stretch of the whole recording
    sc = dict(zip(cand, err_r))
    stretches = [(float(np.mean([sc[i] for i in range(a, a + 150, 25)])), a) for a in cand
                 if all(i in sc for i in range(a, a + 150, 25))]
    errs = np.array([e for e, _ in stretches])
    med = float(np.median(errs))                       # median over the whole recording ...
    i0 = min([x for x in stretches if all(i in held for i in range(x[1], x[1] + 150, 25))],
             key=lambda x: abs(x[0] - med))[1]         # ... matched by a held-out stretch
    print("stretches %d, mean |err_r| median %.3f (min %.3f, max %.3f), chosen %.3f" % (
        len(errs), med, errs.min(), errs.max(), dict((a_, e) for e, a_ in stretches)[i0]))
    SEG, step, channel = 6.0, PH, "all"
    starts = [i for i in range(i0, i0 + int(SEG / 0.04), step) if i in valid]
print("stretch %.1f-%.1f s, starts %s" % (i0 * 0.04, i0 * 0.04 + SEG, [round(i * 0.04, 2) for i in starts]), flush=True)

Wb = batch(starts, PH)
keys = jax.random.split(jax.random.PRNGKey(1), len(starts) * K).reshape(len(starts), K, 2)
dv_pac = fit_dvy(ep_pac, OP_NEUTRAL, False, Wb, starts)
dv_cen = fit_dvy(ep_from(jnp.asarray(z_ndet[:ND])), op_from(jnp.asarray(z_ndet[ND:])), True, Wb, starts)
print("fitted v_y offsets per branch (m/s): Pacejka", dv_pac.tolist(), "noise model", dv_cen.tolist(), flush=True)
tn = np.asarray(roll_noise_dv(EPS, OPS, *Wb, keys, jnp.asarray(dv_cen, jnp.float32)))    # (S, K, PRE+H, 10)
tpb = np.asarray(roll_dv(ep_pac, OP_NEUTRAL, False)(*Wb, jnp.asarray(dv_pac, jnp.float32)))   # (S, PRE+H, 10)
tcb = np.asarray(roll_dv(ep_from(jnp.asarray(z_ndet[:ND])), op_from(jnp.asarray(z_ndet[ND:])), True)(*Wb, jnp.asarray(dv_cen, jnp.float32)))
np.savez(os.path.join(OUT, "fan.npz"), tn=tn, tp=tpb, starts=np.array(starts), i0=i0, seg=SEG)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

plt.rcParams.update({"font.size": 9, "font.family": "sans-serif"})
BLUE, RED = "#3b78c4", "#c0392b"
tt = np.arange(i0, starts[-1] + PH + 1)                # recorded line over the predicted range
seg = slice(PRE - 1, PRE + PH)
vy_rec = np.gradient(rec["x"], 0.04) * -np.sin(rec["th"]) + np.gradient(rec["y"], 0.04) * np.cos(rec["th"])
spec_ch = {"r": (0, rec["r"], r"yaw rate $r$ (rad/s)"), "vx": (1, rec["vx"], r"$v_x$ (m/s)"),
           "x": (6, rec["x"], r"position $x$ (m)"), "y": (7, rec["y"], r"position $y$ (m)")}
for ch in (["r", "vx", "x", "y", "vxvy"] if channel == "all" else [channel]):
    fig, ax = plt.subplots(figsize=(6.0 if SEG <= 10 else 7.2, 3.0), constrained_layout=True)
    if ch == "xy":                                          # driven path with the predicted paths branching off
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(6.0, 5.2), constrained_layout=True)
        e0 = tt[-1]                                         # close the loop: extend the recorded path (only the
        ext = np.arange(e0, min(e0 + 50, len(rec["x"]) - 1))  # black line) to its point closest to the start
        e1 = int(ext[np.argmin(np.hypot(rec["x"][ext] - rec["x"][i0], rec["y"][ext] - rec["y"][i0]))])
        tt_xy = np.arange(i0, e1 + 1)
        print(f"loop closure: gap {np.hypot(rec['x'][e0] - rec['x'][i0], rec['y'][e0] - rec['y'][i0]):.3f} m at the last branch end, "
              f"{np.hypot(rec['x'][e1] - rec['x'][i0], rec['y'][e1] - rec['y'][i0]):.3f} m after {(e1 - e0) * 0.04:.2f} s more", flush=True)
        ax.plot(rec["x"][tt_xy], rec["y"][tt_xy], color="black", lw=1.1, zorder=3)
        for b, i in enumerate(starts):
            for k in range(K):
                ax.plot(tn[b, k, seg, 6], tn[b, k, seg, 7], color=BLUE, lw=0.5, alpha=0.45, zorder=1)
            ax.plot(tpb[b, seg, 6], tpb[b, seg, 7], color=RED, lw=1.3, zorder=2)
            ax.plot(rec["x"][i], rec["y"][i], "o", ms=3.5, color="black", zorder=4)
            ax.annotate(f"{(i - i0) * 0.04:.0f} s", (rec["x"][i], rec["y"][i]), textcoords="offset points",
                        xytext=(4, 4), fontsize=7)
        ax.set_aspect("equal")
        ax.set(xlabel=r"$x$ (m)", ylabel=r"$y$ (m)")
    elif ch == "vxvy":
        ax.plot(rec["vx"][tt], vy_rec[tt], color="black", lw=1.1, zorder=3)
        for b, i in enumerate(starts):
            for k in range(K):
                ax.plot(tn[b, k, seg, 1], tn[b, k, seg, 2], color=BLUE, lw=0.5, alpha=0.45, zorder=1)
            ax.plot(tpb[b, seg, 1], tpb[b, seg, 2], color=RED, lw=1.3, zorder=2)
            ax.plot(rec["vx"][i], vy_rec[i], "o", ms=3, color="black", zorder=4)
        ax.set(xlabel=r"$v_x$ (m/s)", ylabel=r"$v_y$ (m/s)")
    else:
        c, y, lab = spec_ch[ch]
        ax.plot((tt - i0) * 0.04, y[tt], color="black", lw=1.1, zorder=3)
        for b, i in enumerate(starts):
            t = (i - i0 + np.arange(PH + 1)) * 0.04          # index PRE-1 = the recorded state at step i
            for k in range(K):
                yk = tn[b, k, seg, c]
                ax.plot(t, yk, color=BLUE, lw=0.5, alpha=0.45, zorder=1)
            ax.plot(t, tpb[b, seg, c], color=RED, lw=1.3, zorder=2)
            ax.plot((i - i0) * 0.04, y[i], "o", ms=3, color="black", zorder=4)
        ax.set(xlabel="time (s)", ylabel=lab)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend([Line2D([], [], color="black", lw=1.1), Line2D([], [], color=BLUE, lw=0.8),
               Line2D([], [], color=RED, lw=1.3)],
              ["recorded", f"noise model, fitted ({K} samples)", "Pacejka, fitted"],
              fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fan_{ch}.{ext}"), dpi=220)
    plt.close(fig)
