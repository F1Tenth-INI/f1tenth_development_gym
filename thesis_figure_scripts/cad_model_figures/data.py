"""Dataset for the residual-model experiments, physical recording 2026-11-16 (IPZ50/"IPZ53" bag).

Ground model: the plain Pacejka model fitted to the recording (noise_model_figures/data/fan_fit.json, z_pacejka:
tire, inertia, steering, drive, delay parameters; same loss and training blocks as there).

For every usable control step k (0.04 s) the ground model predicts step k+1 from the recorded state (pre-roll of
10 steps that resets yaw rate, v_x, heading, pose to the measurement, as in fan.py). The residual target is the
measurement minus that prediction in 5 channels: yaw rate, v_x, heading increment, body-frame position increment
(x along the heading, y left). Inputs ("state + action"): yaw rate, v_x, the model's v_y and wheel angle, and the
commands acting at step k according to the fitted delays (interpolated between control steps).
  cur   = (state, action) at k                                   6 dims
  last3 = (state, action) at k-2, k-1, k                         18 dims

Split: 10 s blocks, every 4th held out (as all fits on this recording); the loop of the x-y figure (104.9-113.0 s of
the recording, 2 s margin) is excluded from training. Multi-step evaluation windows (2 s) start every 5 steps in the
held-out blocks and in the loop.

    cd <gym> && PYTHONNOUSERSITE=1 JAX_PLATFORMS=cpu ~/miniconda3/envs/de/bin/python <this> OUT.npz
"""
import json
import os
import sys

GYM = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(GYM, "RandomizedSimulator", "identification"))
os.environ.setdefault("FIT_CAR", "yokomo1_sysid_car_parameters.yml")
import fit_real as F  # noqa: E402
import fit_real3 as F3  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import recordings as RC  # noqa: E402

M = F.M
PRE, SUB, DT = F.PRE, F.SUB, 0.04
HE = 50                                     # multi-step evaluation horizon (2 s)
# DATA_SESSION=IPZ20: the 2026-01-16 IPZ20 session (15 recordings joined in time order, see
# cad_ipz20_2026-12-21/ipz20_rec.py) with its own Pacejka fit (ipz20_fit.json, first 10 min); LOOP from DATA_LOOP_T0
# (seconds of the joined recording). Default: the 2026-11-16 IPZ53 recording as before.
DATA_SESSION = os.environ.get("DATA_SESSION", "IPZ53")
ND = len(F.PARAMS)
base, told = F.base_ep()
if DATA_SESSION == "IPZ20":
    IPZ20 = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, IPZ20)
    import ipz20_rec  # noqa: E402
    rec, _ = ipz20_rec.load()
    F.windows = ipz20_rec.windows       # same output, without fit_real.windows' memory blow-up on 25k rows
    FIT20 = json.load(open(os.path.join(IPZ20, os.environ.get("PAC_FIT", "ipz20_fit.json"))))
    z_pac = np.array(FIT20["z"], np.float32)
    P = dict(zip(F.NAMES, map(float, z_pac)))
    _t0 = float(os.environ.get("DATA_LOOP_T0", "0"))
    LOOP = (_t0, _t0 + 8.0)
else:
    SESSION = "2026_11_16_IPZ53"
    LOOP = (104.92, 112.92)                     # x-y figure loop (4 x 2 s branches), recording time [s]
    rec, _, _ = F3.prepare(RC.read([f for f, s in RC.files().items() if s == SESSION][0]))
    FIT = json.load(open(os.path.join(GYM, "thesis_figure_scripts", "noise_model_figures", "data", "fan_fit.json")))
    z_pac = np.array(FIT["z_pacejka"], np.float32)
    P = dict(zip(FIT["names"], map(float, z_pac)))
n = len(rec["vx"])
EP = F.make_ep(base, jnp.asarray(z_pac[:ND]))
D_STEER, D_ACCEL = P["delay_steer"] / DT, P["delay_accel"] / DT


def applied(u, d):
    """Command acting at each step: u delayed by d control steps (fractional, linear interpolation)."""
    k = np.arange(len(u)) - d
    k0 = np.clip(np.floor(k).astype(int), 0, len(u) - 1)
    k1 = np.clip(k0 + 1, 0, len(u) - 1)
    f = np.clip(k - np.floor(k), 0, 1)
    return (1 - f) * u[k0] + f * u[k1]


A_STEER, A_ACCEL = applied(rec["steer"], D_STEER), applied(rec["acc"], D_ACCEL)


def window(i, h):
    j = i - PRE
    d0 = rec["steer"][j - 1]
    lf, lr = 0.13, 0.12
    car0 = np.array([rec["r"][j], rec["vx"][j], rec["vx"][j] * np.tan(d0) * lr / (lf + lr), rec["th"][j],
                     np.cos(rec["th"][j]), np.sin(rec["th"][j]), rec["x"][j], rec["y"][j], 0.0, d0], np.float32)
    k = j - 1 - np.arange(M.DELAY_SLOTS) // SUB
    buf = np.stack([rec["steer"][np.maximum(k, 0)], rec["acc"][np.maximum(k, 0)]], 1).astype(np.float32)
    u = np.stack([rec["steer"][j:i + h], rec["acc"][j:i + h]], 1).astype(np.float32)
    meas = np.stack([rec["r"], rec["vx"], rec["th"], rec["x"], rec["y"]], 1)[j + 1:i + 1].astype(np.float32)
    return car0, buf, u, meas


def preroll(car0, buf, u, meas):
    """PRE reset steps; returns the full sim state after them and the model's car states of the pre-roll."""
    s = M.init_state(car0, EP)
    s = dict(s, buf=buf, applied=buf[0])
    key = jax.random.PRNGKey(0)

    def step(s, xs):
        uu, mm = xs

        def sub(s, _):
            s, _ = M.step(EP, s, uu, key)
            return s, None
        s, _ = jax.lax.scan(sub, s, None, length=SUB)
        th = mm[2]
        car = s["car"].at[0].set(mm[0]).at[1].set(mm[1]).at[3].set(th).at[4].set(jnp.cos(th)).at[5].set(jnp.sin(th))
        car = car.at[6].set(mm[3]).at[7].set(mm[4])
        s = dict(s, car=car)
        return s, car
    s, cars = jax.lax.scan(step, s, (u[:PRE], meas))
    return s, cars


@jax.jit
def ctrl_step(s, uu):
    """One control step (4 sim steps) of the ground model."""
    key = jax.random.PRNGKey(0)

    def sub(s, _):
        s, _ = M.step(EP, s, uu, key)
        return s, None
    s, _ = jax.lax.scan(sub, s, None, length=SUB)
    return s


preroll_v = jax.jit(jax.vmap(preroll))
ctrl_step_v = jax.jit(jax.vmap(ctrl_step))


def residual_target(car_pred, i):
    """Measurement at i+1 minus the one-step prediction from i: r, v_x, dpsi, body-frame dx, dy."""
    th_i = rec["th"][i]
    e_r = rec["r"][i + 1] - car_pred[0]
    e_v = rec["vx"][i + 1] - car_pred[1]
    e_th = np.angle(np.exp(1j * (rec["th"][i + 1] - car_pred[3])))
    ex, ey = rec["x"][i + 1] - car_pred[6], rec["y"][i + 1] - car_pred[7]
    c, s_ = np.cos(th_i), np.sin(th_i)
    return np.array([e_r, e_v, e_th, c * ex + s_ * ey, -s_ * ex + c * ey], np.float32)


def feat(car, i):
    """(state, action) at step i: r, v_x, v_y, wheel angle (model), applied steering and acceleration."""
    return np.array([car[0], car[1], car[2], car[9], A_STEER[i], A_ACCEL[i]], np.float32)


def main():
    out = sys.argv[1]
    valid = set(np.round(F.windows(rec, stride=1, blocks=(0, 1, 2, 3))["t"] / DT).astype(int).tolist())
    held = set(np.round(F.windows(rec, stride=1, blocks=(3,))["t"] / DT).astype(int).tolist())
    loop0, loop1 = int(round(LOOP[0] / DT)), int(round(LOOP[1] / DT))
    in_loop = lambda i: loop0 - 50 <= i <= loop1 + 50   # noqa: E731
    idx = sorted(i for i in valid if i - 2 in valid and i >= PRE + 10 and i + 1 < n)
    W = [window(i, 1) for i in idx]
    C, B, U, Mm = [jnp.asarray(np.stack([w[k] for w in W])) for k in range(4)]
    s, cars = preroll_v(C, B, U, Mm)
    s1 = ctrl_step_v(s, U[:, PRE])                          # one step from i with the command issued at i
    car_i = np.asarray(s["car"])
    car_prev = np.asarray(cars)                              # pre-roll cars: [-1] = step i, [-2] = i-1, [-3] = i-2
    car_next = np.asarray(s1["car"])
    X_cur = np.stack([feat(car_i[b], i) for b, i in enumerate(idx)])
    X_last3 = np.stack([np.concatenate([feat(car_prev[b, -3], i - 2), feat(car_prev[b, -2], i - 1), feat(car_i[b], i)])
                        for b, i in enumerate(idx)])
    Y = np.stack([residual_target(car_next[b], i) for b, i in enumerate(idx)])
    split = np.array(["loop" if in_loop(i) else ("test" if i in held else "train") for i in idx])
    # multi-step evaluation windows: starts every 5 steps, all steps of 2 s usable
    starts = [i for i in idx[::1] if all(i + k in valid for k in (0, 25)) and i + HE + 1 < n]
    ev = [i for i in starts if (i in held and i % 5 == 0)]
    loop_starts = [loop0 + k * 50 for k in range(4)]
    out_d = dict(idx=np.array(idx), X_cur=X_cur, X_last3=X_last3, Y=Y, split=split, t=np.array(idx) * DT,
                 d_steer=D_STEER, d_accel=D_ACCEL, A_steer=A_STEER, A_accel=A_ACCEL,
                 ev_starts=np.array(ev), loop_starts=np.array(loop_starts),
                 rec_r=rec["r"], rec_vx=rec["vx"], rec_th=rec["th"], rec_x=rec["x"], rec_y=rec["y"],
                 rec_steer=rec["steer"], rec_acc=rec["acc"])
    np.savez(out, **out_d)
    print(f"{len(idx)} transitions: train {np.sum(split == 'train')}, test {np.sum(split == 'test')}, "
          f"loop {np.sum(split == 'loop')}; eval windows {len(ev)}; delays steer {D_STEER:.2f} accel {D_ACCEL:.2f} steps")
    print("residual std (train):", np.round(Y[split == "train"].std(0), 4), " mean:", np.round(Y[split == "train"].mean(0), 4))


if __name__ == "__main__":
    main()
