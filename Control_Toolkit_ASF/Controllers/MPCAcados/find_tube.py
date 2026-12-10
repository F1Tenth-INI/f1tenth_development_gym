"""Compute the safe tube (terminal set) of the safe MPC for a map, check it and plot it.

Usage::

    JAX_PLATFORMS=cpu python -m Control_Toolkit_ASF.Controllers.MPCAcados.find_tube --map RCA1

Steps (see ``tube.py`` for the definitions):

1. arc-spline reference of the raceline; friction-limited speed bound ``v_bound(s)``;
2. exact steady cornering of the 40 ms simulator map on a ``(v, kappa)`` grid;
3. speed-scheduled tube shape ``E(v)`` and feedback gains from one SDP (cached per car, map independent);
4. tube level ``alpha(s)`` from the track width (car outline keeps the margin) and the contraction rate;
5. one-step invariance check on the simulator map: random states in the tube and on its boundary must
   stay in the tube and the car outline must not touch a border in any 10 ms sub-step;
6. closed-loop rollouts from the tube boundary; plots.

The check of step 5 samples the tube; it finds counterexamples but is not a proof.

Everything is written to the map folder, ``utilities/maps/<map>/tube/``:

* ``<map>_tube.npz``: the tube (``Tube.load``); the safe MPC loads it from here (or builds it, if missing
  or out of date, and writes this folder itself);
* ``<map>_tube.csv``: the tube along the lap (raceline, speed band, level, lateral extent, tube edges);
* ``<map>_tube_summary.json``: settings and check results;
* ``tube_<map>_map.png``, ``tube_<map>_profiles.png``, ``tube_<map>_slices.png``: the plots.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from utilities.car_files.vehicle_parameters import VehicleParameters
from utilities.Settings import Settings

from . import config as cfg
from . import tube as T
from .certifier import BorderField, make_step, outline_points
from .track import RacelineTrack, load_waypoints

# design constants (vehicle independent choices)
V_LO = 0.5                 # [m/s] slowest speed of the tube (slower plans end at standstill)
V_CAP = 8.0                # [m/s] fastest speed of the tube
V_GRID_STEP = 0.25
K_GRID_STEP = 0.025
TARGET_MARGIN = 0.15       # [m/s] the controller's target is this much below v_bound
TARGET_FRICTION_DROP = 0.05
RHO = float(os.environ.get("TUBE_RHO", 0.3))      # [1/m] designed contraction rate per metre ...
SIGMA = float(os.environ.get("TUBE_SIGMA", 0.5))  # [1/s] ... capped per second
GAMMA = float(os.environ.get("TUBE_GAMMA", 0.3))  # [1/(m/s)] relative change of the shape per speed
CAPS = (np.inf, 0.3, 0.5, 1.0, 0.15)  # level-1 extents of [n, mu, v_y, r, delta] errors (n: maximised)
U_MAX = 0.2                # feedback steering command range on the level-1 tube
LEVEL_SHARE = float(os.environ.get("TUBE_LEVEL_SHARE", 0.5))         # alpha may shrink at this share of the designed contraction
CONTROLLER = dict(speed_gain=4.0, preview=0.3, brake_factor=0.85, accel_limit=0.5)
ARC_LENGTH = float(os.environ.get("TUBE_ARC_LENGTH", 0.05))  # [m] arc-spline segment length
TAU_REF = float(os.environ.get("TUBE_TAU_REF", 0.1))  # [s] preview of the reference curvature


def vehicle():
    veh = VehicleParameters(Settings.CONTROLLER_CAR_PARAMETER_FILE)
    if Settings.FRICTION_FOR_CONTROLLER is not None:
        veh.mu = Settings.FRICTION_FOR_CONTROLLER
    return veh


def model_signature(veh=None) -> tuple:
    """Everything of the car model the tube depends on: the parameters (with the controller friction
    override), the time steps, the ODE model, the motor PID switch, the speed limit and the source of
    the JAX dynamics.  A change of any of these rebuilds the tube (and the metric)."""
    import sim.f110_sim.envs.dynamic_model_pacejka_jax as dyn
    veh = veh if veh is not None else vehicle()
    return (veh.to_np_array().round(6).tolist(), float(Settings.TIMESTEP_SIM), float(Settings.TIMESTEP_CONTROL),
            Settings.ODE_MODEL_OF_CAR_DYNAMICS, bool(Settings.MOTOR_PID_IN_CAR_MODEL), Settings.GLOBAL_SPEED_LIMIT,
            open(dyn.__file__).read())


def _key(*parts) -> str:
    return hashlib.sha1(repr(parts).encode()).hexdigest()[:12]


def geometry_key(track: RacelineTrack) -> str:
    """Fingerprint of what the tube uses of a track: raceline points and border distances (not the
    speed profile of the waypoints)."""
    return _key(np.concatenate([track.xy.ravel(), track.d_left, track.d_right]).round(4).tobytes())


def map_track(map_name: str) -> RacelineTrack:
    veh = vehicle()
    return RacelineTrack(load_waypoints(map_name), mu=veh.mu, g=veh.g, lat_acc_factor_ref=cfg.LAT_ACC_FACTOR_REF,
                         kappa_smoothing_window=cfg.KAPPA_SMOOTHING_WINDOW)


def fit_arcs(track: RacelineTrack) -> T.ArcSpline:
    """Arc spline of the raceline; depends on the map only, cached (a car change does not refit it)."""
    path = os.path.join(cfg.CODEGEN_DIR, f"tube_arcs_{_key(geometry_key(track), ARC_LENGTH, open(T.__file__).read())}.npz")
    if os.path.isfile(path):
        z = np.load(path)
        return T.ArcSpline(z["kappa"], float(z["h"]), z["p"], z["th"])
    arcs = T.ArcSpline.fit(track.xy, seg_len=ARC_LENGTH)
    os.makedirs(cfg.CODEGEN_DIR, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp.npz"
    np.savez(tmp, kappa=arcs.kappa, h=arcs.h, p=arcs.p, th=arcs.th)
    os.replace(tmp, path)
    return arcs


BLAS_THREADS = 8  # more BLAS threads slow the many mid-sized dense operations of the build down


def build_tube(track: RacelineTrack, friction_factor: float, verbose: bool = True):
    """Tube for the raceline of ``track``; returns ``(tube, context)`` (context: dynamics and border field)."""
    try:
        from threadpoolctl import threadpool_limits
        limit = threadpool_limits(BLAS_THREADS)
    except ImportError:  # optional: without it the build is only somewhat slower
        from contextlib import nullcontext
        limit = nullcontext()
    with limit:
        return _build_tube(track, friction_factor, verbose)


def _build_tube(track: RacelineTrack, friction_factor: float, verbose: bool = True):
    """Tube for the raceline of ``track``; returns ``(tube, context)`` (context: dynamics and border field)."""
    t_start = time.time()
    log = print if verbose else (lambda *a, **k: None)
    tic = [time.time()]

    def lap(what):
        now = time.time()
        log(f"[tube]   {what}: {now - tic[0]:.1f}s")
        tic[0] = now
    veh = vehicle()
    mu_g = veh.mu * veh.g
    dt_sim = float(Settings.TIMESTEP_SIM)
    n_sub = int(round(Settings.TIMESTEP_CONTROL / Settings.TIMESTEP_SIM))
    ode = Settings.ODE_MODEL_OF_CAR_DYNAMICS
    arcs = fit_arcs(track)
    log(f"[tube] track {geometry_key(track)}: arc spline {arcs.M} arcs of {arcs.h:.3f} m, |kappa| <= {np.abs(arcs.kappa).max():.3f} 1/m")

    F = jax.jit(T.period_map(dt_sim, n_sub, ode))
    params = jnp.asarray(veh.to_np_array(), jnp.float32)
    args = (params, veh.steering_multiplier, veh.brake_multiplier, veh.accel_multiplier)
    k_max = max(1.1, np.ceil(1.05 * np.abs(arcs.kappa).max() * 10) / 10)
    v_grid = np.arange(V_LO, V_CAP + 1e-9, V_GRID_STEP)
    k_grid = np.linspace(-k_max, k_max, int(round(2 * k_max / K_GRID_STEP)) + 1)
    ss = T.SteadyStates(F, *args, v_grid, k_grid)
    lap(f"arc spline and steady states ({len(v_grid)} x {len(k_grid)})")

    # metric and gains: map independent, cached per car
    mkey = _key(model_signature(veh), friction_factor, V_LO, V_CAP, k_max,
                RHO, SIGMA, GAMMA, CAPS, U_MAX, open(T.__file__).read())
    mpath = os.path.join(cfg.CODEGEN_DIR, f"tube_metric_{mkey}.npz")
    if os.path.isfile(mpath):
        z = np.load(mpath)
        metric = T.MetricDesign(z["v_knots"], z["E"], z["K_v"], z["K_k"], z["K"], float(z["size"]))
        log(f"[tube] metric loaded ({os.path.basename(mpath)})")
    else:
        t0 = time.time()
        g = T.error_map(F, *args)
        v_knots = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0])
        metric = T.design_metric(g, ss, v_knots=v_knots, mu_g=mu_g, f=friction_factor, v_lo=V_LO, rho=RHO,
                                 sigma=SIGMA, gamma=GAMMA, caps=np.array(CAPS), u_max=U_MAX,
                                 dt=float(Settings.TIMESTEP_CONTROL))
        os.makedirs(cfg.CODEGEN_DIR, exist_ok=True)
        tmp = f"{mpath}.{os.getpid()}.tmp.npz"
        np.savez(tmp, **metric._asdict())
        os.replace(tmp, mpath)
        log(f"[tube] metric SDP solved in {time.time() - t0:.0f}s")
    tic[0] = time.time()
    log(f"[tube] level-1 tube contains |n| <= {metric.size:.3f} m with |mu| <= {metric.size / 2:.3f} rad; "
        f"n extent {np.sqrt(metric.E[:, 0, 0]).min():.3f}..{np.sqrt(metric.E[:, 0, 0]).max():.3f} m over the speeds")

    s_grid, v_bound = T.speed_bound(arcs, mu_g, friction_factor, V_CAP)
    _, v_target = T.speed_bound(arcs, mu_g, friction_factor - TARGET_FRICTION_DROP, V_CAP)
    v_target = np.maximum(np.minimum(v_target, v_bound - TARGET_MARGIN), V_LO)

    consts = dict(v_lo=V_LO, mu_g=mu_g, steer_mult=veh.steering_multiplier, brake=veh.brake_multiplier,
                  accel=veh.accel_multiplier, friction_factor=friction_factor, tau_ref=TAU_REF, **CONTROLLER)
    meta = dict(key=_tube_key(track, friction_factor), car=os.path.basename(str(Settings.CONTROLLER_CAR_PARAMETER_FILE)),
                ode=ode, mu=float(veh.mu), model=_key(model_signature(veh)), track=geometry_key(track), metric=mkey, rho=RHO, sigma=SIGMA, level_share=LEVEL_SHARE, size=metric.size)
    tube = T.Tube.build(arcs, ss, metric, s_grid, v_bound, v_target, np.ones_like(s_grid), np.ones_like(s_grid),
                        consts, meta)

    field = BorderField(track)
    lap("border field")
    outline, spacing = outline_points(veh.length, veh.width, cfg.CERT_FOOTPRINT_POINTS)
    margin = cfg.LOCALIZATION_MARGIN + cfg.MARGIN_GROWTH
    s_w, alpha_w = T.width_levels(tube, field, outline, spacing, margin, V_LO)
    alpha_w_fine = np.interp(s_grid, np.append(s_w, arcs.length), np.append(alpha_w, alpha_w[0]))
    lap("width levels")
    alpha = T.level_profile(s_grid, alpha_w_fine, v_bound, RHO, SIGMA, LEVEL_SHARE)
    tube.alpha, tube.alpha_width = alpha, alpha_w_fine
    tube._data = None
    meta["margin"] = margin
    log(f"[tube] level alpha(s): min {alpha.min():.3f}, median {np.median(alpha):.3f}; "
        f"no tube (alpha = 0) on {100 * np.mean(alpha <= 0):.1f}% of the lap; built in {time.time() - t_start:.0f}s")
    return tube, dict(veh=veh, track=track, F=F, params=params, field=field, outline=outline, spacing=spacing,
                      dt_sim=dt_sim, n_sub=n_sub, ode=ode)


def _tube_key(track: RacelineTrack, friction_factor: float) -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    sources = [open(os.path.join(here, f)).read() for f in ("tube.py", "certifier.py")]
    design = (V_LO, V_CAP, V_GRID_STEP, K_GRID_STEP, TARGET_MARGIN, TARGET_FRICTION_DROP, RHO, SIGMA, GAMMA, CAPS,
              U_MAX, LEVEL_SHARE, sorted(CONTROLLER.items()), ARC_LENGTH, TAU_REF)
    return _key(geometry_key(track), friction_factor, design, model_signature(), cfg.LOCALIZATION_MARGIN,
                cfg.MARGIN_GROWTH, cfg.CERT_FOOTPRINT_POINTS, cfg.CERT_GRID_RESOLUTION, sources)


def tube_path(track: RacelineTrack, friction_factor: float) -> str:
    return os.path.join(cfg.CODEGEN_DIR, f"tube_{_tube_key(track, friction_factor)}.npz")


def map_tube_dir(map_name: str) -> str:
    return os.path.join("utilities", "maps", map_name, "tube")


def map_tube_path(map_name: str) -> str:
    return os.path.join(map_tube_dir(map_name), f"{map_name}_tube.npz")


def _load_if_current(path: str, key: str):
    if not os.path.isfile(path):
        return None
    tube = T.Tube.load(path)
    return tube if tube.meta.get("key") == key else None


def _map_track_of(track: RacelineTrack, map_name: str) -> RacelineTrack | None:
    """The full raceline of ``utilities/maps/<map_name>`` if ``track`` lies on it (the simulator may use
    a decimated copy of the waypoints), else ``None``."""
    if not os.path.isfile(os.path.join("utilities", "maps", map_name, f"{map_name}_wp.csv")):
        return None
    from scipy.spatial import cKDTree
    full = map_track(map_name)
    dist, idx = cKDTree(full.xy).query(track.xy)
    same = (dist.max() < 0.02 and np.allclose(track.d_left, full.d_left[idx], atol=0.02)
            and np.allclose(track.d_right, full.d_right[idx], atol=0.02))
    return full if same else None


def banner(title: str, lines=(), color: str = "33") -> None:
    """Eye-catching block in the terminal (yellow: building, green: ready)."""
    import shutil
    import sys
    width = min(100, shutil.get_terminal_size((100, 20)).columns)
    on, off = (f"\033[1;{color}m", "\033[0m") if sys.stdout.isatty() else ("", "")
    bar = "=" * width
    print(f"\n{on}{bar}\n  {title}", flush=False)
    for line in lines:
        print(f"    {line}")
    print(f"{bar}{off}\n", flush=True)


def rebuild_reason(track: RacelineTrack, friction_factor: float, old_path: str | None) -> list[str]:
    """Why the stored tube at ``old_path`` cannot be used (for the banner)."""
    if not old_path or not os.path.isfile(old_path):
        return [f"no tube stored yet{f' ({old_path})' if old_path else ''}"]
    try:
        old = T.Tube.load(old_path).meta
    except Exception as err:  # unreadable file
        return [f"stored tube unreadable: {err}"]
    veh, reasons = vehicle(), []
    if old.get("car") != os.path.basename(str(Settings.CONTROLLER_CAR_PARAMETER_FILE)):
        reasons.append(f"car file changed: {old.get('car')} -> {os.path.basename(str(Settings.CONTROLLER_CAR_PARAMETER_FILE))}")
    if old.get("mu") is not None and abs(old["mu"] - veh.mu) > 1e-9:
        reasons.append(f"friction changed: mu {old['mu']:g} -> {veh.mu:g}")
    if old.get("ode") not in (None, Settings.ODE_MODEL_OF_CAR_DYNAMICS):
        reasons.append(f"car model changed: {old['ode']} -> {Settings.ODE_MODEL_OF_CAR_DYNAMICS}")
    if not reasons and old.get("model") not in (None, _key(model_signature(veh))):
        reasons.append("car parameters, time steps or dynamics code changed")
    if old.get("track") != geometry_key(track):
        reasons.append("raceline or track borders changed")
    return reasons or ["tube settings or tube code changed"]


def load_or_build_tube(track: RacelineTrack, friction_factor: float, map_name: str | None = None) -> T.Tube:
    """The tube of ``track``: from the map folder or the cache if up to date; otherwise built, checked,
    plotted and written to the map folder (``find``) and the cache.

    If ``track`` lies on the raceline of ``map_name`` (also when its waypoints are decimated), the tube is
    the one of the map's full raceline, shared with ``find_tube --map <map_name>``; it is used only if
    it was built for the current car model and settings (``_tube_key``)."""
    full = _map_track_of(track, map_name) if map_name else None
    track = full if full is not None else track
    key = _tube_key(track, friction_factor)
    # a map's tube lives in its folder (with the csv and plots): that folder decides, not the cache
    paths = [map_tube_path(map_name)] if full is not None else [tube_path(track, friction_factor)]
    for path in paths:
        tube = _load_if_current(path, key)
        if tube is not None:
            print(f"[tube] loaded {path}")
            return tube
    reason = rebuild_reason(track, friction_factor, paths[0])
    if full is not None:
        return find(map_name, friction_factor, track=track, check_n=4000, n_roll=16, reason=reason)
    t0 = time.time()
    banner("BUILDING NEW SAFE TUBE (MPC terminal set) for this track", reason + ["about 10 s, ~1 min if the car changed"])
    tube, _ = build_tube(track, friction_factor)
    tube.save(tube_path(track, friction_factor))
    banner(f"NEW TUBE READY in {time.time() - t0:.0f}s", [tube_path(track, friction_factor)], color="32")
    return tube


# ------------------------------------------------------------------------ checks
def sample_tube(tube: T.Tube, n: int, rng, boundary: bool):
    """Gym states uniformly along the lap (where alpha > 0), speeds in the band, errors in (or on) the ellipsoid."""
    good = np.flatnonzero(tube.alpha > 0)
    s = tube.s_grid[rng.choice(good, n)] + rng.uniform(0, tube.s_grid[1], n)
    vb = tube.profile_np(tube.v_bound, s)
    v = rng.uniform(tube.consts["v_lo"], vb)
    alpha = tube.profile_np(tube.alpha, s)
    u = rng.normal(size=(n, T.N_E))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    r = np.ones(n) if boundary else rng.uniform(0, 1, n) ** (1 / T.N_E)
    L = np.linalg.cholesky(tube.E_np(v))
    e = np.sqrt(alpha * r)[:, None] * np.einsum("nij,nj->ni", L, u) * (1 - 1e-4)
    z = tube.steady_np(v, tube.kappa_np(s, v))
    st = T.gym_state(tube.arcs, s, z[:, 0] + e[:, 0], z[:, 1] + e[:, 1], v, z[:, 2] + e[:, 2], z[:, 3] + e[:, 3],
                     z[:, 4] + e[:, 4])
    j = np.minimum((np.mod(s, tube.length) / tube.h).astype(int), tube.arcs.M - 1)
    return st.astype(np.float32), j.astype(np.int32)


def make_one_step(tube: T.Tube, ctx):
    step = make_step(ctx["ode"], ctx["dt_sim"])
    data, params, n_sub = tube.data, ctx["params"], ctx["n_sub"]

    def one(state, j):
        m0 = T.Tube.measure(data, state, j)
        u, j0 = T.Tube.policy(data, state, j)

        def sub(s, _):
            s = step(s, u, params)
            return s, s

        end, subs = jax.lax.scan(sub, state, None, length=n_sub)
        m1 = T.Tube.measure(data, end, j0)
        return m0, m1, subs, end, m1[0]

    return jax.jit(jax.vmap(one))


def outline_clearance(ctx, states: np.ndarray) -> np.ndarray:
    """Lower bound of the distance car outline - borders, states ``(..., 10)``."""
    from utilities.state_utilities import POSE_THETA_IDX, POSE_X_IDX, POSE_Y_IDX
    out, sp = ctx["outline"], ctx["spacing"]
    th = states[..., POSE_THETA_IDX, None]
    c, sn = np.cos(th), np.sin(th)
    xy = np.stack([states[..., POSE_X_IDX, None] + c * out[:, 0] - sn * out[:, 1],
                   states[..., POSE_Y_IDX, None] + sn * out[:, 0] + c * out[:, 1]], axis=-1)
    return ctx["field"](xy).min(axis=-1) - 0.5 * sp


def check_one_step(tube: T.Tube, ctx, n: int, seed: int = 0, boundary: bool = True, batch: int = 4096):
    """Fraction of sampled tube states whose successor leaves the tube or whose outline touches a border."""
    rng = np.random.default_rng(seed)
    f = make_one_step(tube, ctx)
    ratio, v_over, v_under, clear, ratio0 = [], [], [], [], []
    for b in range(0, n, batch):
        st, j = sample_tube(tube, min(batch, n - b), rng, boundary)
        m0, m1, subs, _, _ = f(jnp.asarray(st), jnp.asarray(j))
        m0, m1 = [np.asarray(a) for a in m0], [np.asarray(a) for a in m1]
        ratio0.append(m0[2] / np.maximum(m0[3], 1e-12))
        ratio.append(m1[2] / np.maximum(m1[3], 1e-12))
        v_over.append(m1[4] - m1[5])
        v_under.append(tube.consts["v_lo"] - m1[4])
        clear.append(outline_clearance(ctx, np.asarray(subs, np.float64)).min(axis=1))
    out = {k: np.concatenate(v) for k, v in dict(ratio=ratio, v_over=v_over, v_under=v_under, clear=clear,
                                                 ratio0=ratio0).items()}
    out["violations"] = (out["ratio"] > 1) | (out["v_over"] > 0) | (out["v_under"] > 0) | (out["clear"] <= 0)
    return out


def rollouts(tube: T.Tube, ctx, states, j, steps: int):
    step = make_step(ctx["ode"], ctx["dt_sim"])
    data, params, n_sub = tube.data, ctx["params"], ctx["n_sub"]

    def run(state, j):
        def period(carry, _):
            st, jj = carry
            u, jj = T.Tube.policy(data, st, jj)
            st = jax.lax.fori_loop(0, n_sub, lambda _, s: step(s, u, params), st)
            m = T.Tube.measure(data, st, jj)
            return (st, m[0]), (st, m[1], m[2] / jnp.maximum(m[3], 1e-12), m[4], m[5])

        return jax.lax.scan(period, (state, j), None, length=steps)[1]

    return [np.asarray(a) for a in jax.jit(jax.vmap(run))(jnp.asarray(states), jnp.asarray(j))]


# ---------------------------------------------------------------------------- plots
def plot(tube: T.Tube, ctx, check, roll, out_dir: str, map_name: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from utilities.state_utilities import POSE_X_IDX, POSE_Y_IDX

    os.makedirs(out_dir, exist_ok=True)
    track, arcs = ctx["track"], tube.arcs
    s = tube.s_grid[::5]
    n_ext = lateral_extent(tube, s)
    nrm = np.stack([-np.sin(track.tangent), np.cos(track.tangent)], axis=1)
    left, right = track.xy + track.d_left[:, None] * nrm, track.xy - track.d_right[:, None] * nrm
    inner_l, inner_r = arcs.point(s, n_ext), arcs.point(s, -n_ext)

    # 1: map with the tube
    fig, ax = plt.subplots(figsize=(12, 9))
    for b in (left, right):
        ax.plot(*np.vstack([b, b[:1]]).T, color="0.2", lw=1.2)
    poly = np.vstack([inner_l, inner_r[::-1]])
    ax.fill(poly[:, 0], poly[:, 1], color="tab:green", alpha=0.25, lw=0, label="tube: |n| reachable inside the tube")
    ax.plot(*inner_l.T, color="tab:green", lw=0.8)
    ax.plot(*inner_r.T, color="tab:green", lw=0.8)
    ref = arcs.point(tube.s_grid)
    ax.plot(*ref.T, color="tab:blue", lw=0.8, label="arc-spline raceline")
    zero = tube.alpha <= 0
    if zero.any():
        ax.plot(*ref[zero].T, "r.", ms=2, label="no tube (alpha = 0)")
    states = roll[0] if roll is not None else []
    for tr in states[: min(12, len(states))]:
        ax.plot(tr[:, POSE_X_IDX], tr[:, POSE_Y_IDX], lw=0.7, alpha=0.8)
    ax.set_aspect("equal")
    ax.set_title(f"{map_name}: safe tube around the raceline (green), closed-loop runs from its boundary")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"tube_{map_name}_map.png"), dpi=150)
    plt.close(fig)

    # 2: profiles along the lap
    fig, axs = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    ax = axs[0]
    ax.fill_between(tube.s_grid, tube.consts["v_lo"], tube.v_bound, color="tab:green", alpha=0.2,
                    label="tube speed band [v_lo, v_bound(s)]")
    ax.plot(tube.s_grid, tube.v_bound, color="tab:green", lw=1)
    ax.plot(tube.s_grid, tube.v_target, color="tab:orange", lw=0.8, label="controller target")
    _, s_roll, _, v_roll, _ = roll if roll is not None else (None, [], None, None, None)
    for i in range(min(6, len(s_roll))):
        order = np.argsort(s_roll[i])
        ax.plot(s_roll[i][order], v_roll[i][order], ".", ms=1)
    ax.set_ylabel("v_x [m/s]")
    ax.legend(fontsize=8, loc="upper right")
    ax = axs[1]
    ax.plot(tube.s_grid, tube.alpha_width, color="0.6", lw=0.8, label="alpha_w(s): track width")
    ax.plot(tube.s_grid, tube.alpha, color="tab:green", lw=1.2, label="alpha(s): tube level")
    ax.set_ylabel("level")
    ax.legend(fontsize=8, loc="upper right")
    ax = axs[2]
    ax.plot(s, n_ext, color="tab:green", label="tube lateral extent |n|")
    d_l, d_r = track.d_left_at(np.interp(s, tube.s_grid, tube.s_grid)), track.d_right_at(s)
    ax.plot(s, d_l, color="0.3", lw=0.7, label="border distance (left / right) of the raceline")
    ax.plot(s, d_r, color="0.3", lw=0.7, ls="--")
    ax.set_ylabel("[m]")
    ax.set_xlabel("s [m]")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"tube_{map_name}_profiles.png"), dpi=150)
    plt.close(fig)

    # 3: slices of the level-1 shape and the one-step check
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    t = np.linspace(0, 2 * np.pi, 200)
    cmap = plt.get_cmap("viridis")
    for v in (0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0):
        E = tube.E_np(v)
        for ax, (a, b), lab in ((axs[0], (0, 1), ("n [m]", "mu error [rad]")),
                                (axs[1], (4, 3), ("delta error [rad]", "yaw-rate error [rad/s]"))):
            L = np.linalg.cholesky(E[np.ix_([a, b], [a, b])])
            xy = np.stack([np.cos(t), np.sin(t)], 1) @ L.T
            ax.plot(xy[:, 0], xy[:, 1], color=cmap(v / 8.0), label=f"v = {v} m/s")
            ax.set_xlabel(lab[0])
            ax.set_ylabel(lab[1])
    axs[0].set_title("tube projection at level 1 (scaled by alpha(s))")
    axs[0].legend(fontsize=7)
    axs[1].set_title("same, steering / yaw-rate errors")
    ax = axs[2]
    if check is not None:
        ax.hist(np.clip(check["ratio"], 0, 1.5), bins=80, color="tab:blue")
        ax.axvline(1.0, color="r")
        ax.set_title(f"one step from the tube boundary: V+/alpha (n = {len(check['ratio'])})")
        ax.set_xlabel("V(x+) / alpha(s+)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"tube_{map_name}_slices.png"), dpi=150)
    plt.close(fig)


def lateral_extent(tube: T.Tube, s: np.ndarray) -> np.ndarray:
    """Largest ``|n|`` of the tube cross-section at ``s`` (over its speed band)."""
    vb = tube.profile_np(tube.v_bound, s)
    E_band = [tube.E_np(np.arange(tube.consts["v_lo"], b + 1e-9, 0.25)) for b in vb]
    return np.sqrt(np.maximum(tube.profile_np(tube.alpha, s), 0.0)) * np.array(
        [np.sqrt(E[:, 0, 0]).max() for E in E_band])


def export_csv(tube: T.Tube, path: str, ds: float = 0.05) -> None:
    """The tube along the lap as a table (every ``ds`` metres of the arc-spline raceline)."""
    s = np.arange(0.0, tube.length, ds)
    xy = tube.arcs.point(s)
    n_ext = lateral_extent(tube, s)
    left, right = tube.arcs.point(s, n_ext), tube.arcs.point(s, -n_ext)
    cols = dict(s=s, x=xy[:, 0], y=xy[:, 1], heading=tube.arcs.heading(s), kappa=tube.arcs.curvature(s),
                v_lo=np.full_like(s, tube.consts["v_lo"]), v_bound=tube.profile_np(tube.v_bound, s),
                v_target=tube.profile_np(tube.v_target, s), alpha=tube.profile_np(tube.alpha, s),
                alpha_width=tube.profile_np(tube.alpha_width, s), n_extent=n_ext,
                left_x=left[:, 0], left_y=left[:, 1], right_x=right[:, 0], right_y=right[:, 1])
    tmp = f"{path}.{os.getpid()}.tmp"
    np.savetxt(tmp, np.column_stack(list(cols.values())), delimiter=",", header=",".join(cols), comments="",
               fmt="%.6g")
    os.replace(tmp, path)


def find(map_name: str, friction_factor: float = 0.7, track: RacelineTrack | None = None, check_n: int = 20000,
         n_roll: int = 64, roll_steps: int = 500, out_dir: str | None = None,
         reason: list[str] | None = None) -> T.Tube:
    """Build, check and plot the tube of ``map_name``; write it to the map folder and the cache."""
    import json
    t_start = time.time()
    track = track if track is not None else map_track(map_name)
    out_dir = out_dir or map_tube_dir(map_name)
    os.makedirs(out_dir, exist_ok=True)
    if reason is None:
        reason = ["requested (find_tube)"] + [f"previous tube: {r}" for r in
                                               rebuild_reason(track, friction_factor, map_tube_path(map_name))]
    banner(f"BUILDING NEW SAFE TUBE (MPC terminal set) for map {map_name}",
           reason + ["about 10 s, ~1 min if the car changed (shape solve); checks and plots follow",
                     f"output: {out_dir}"])
    tube, ctx = build_tube(track, friction_factor)
    os.makedirs(cfg.CODEGEN_DIR, exist_ok=True)
    tube.save(tube_path(track, friction_factor))
    path = os.path.join(out_dir, f"{map_name}_tube.npz")
    tube.save(path)
    export_csv(tube, os.path.join(out_dir, f"{map_name}_tube.csv"))
    print(f"[tube] saved {path} (+ csv)")

    summary = dict(map=map_name, track=geometry_key(track), friction_factor=friction_factor, length=tube.length,
                   consts=tube.consts, meta=tube.meta,
                   alpha=dict(min=float(tube.alpha.min()), median=float(np.median(tube.alpha))),
                   n_extent=dict(min=float(lateral_extent(tube, tube.s_grid[::5]).min()),
                                 max=float(lateral_extent(tube, tube.s_grid[::5]).max())))
    check = None
    if check_n > 0:
        t0 = time.time()
        for boundary in (True, False):
            res = check_one_step(tube, ctx, check_n, seed=int(boundary), boundary=boundary)
            bad = res["violations"]
            name = "boundary" if boundary else "interior"
            print(f"[check] {name}: {bad.sum()} / {len(bad)} violations; "
                  f"max V+/alpha {res['ratio'].max():.3f}, max v - v_bound {res['v_over'].max():+.3f}, "
                  f"min v - v_lo {-res['v_under'].max():+.3f}, min outline clearance {res['clear'].min():.3f} m")
            summary[f"one_step_{name}"] = dict(samples=int(len(bad)), violations=int(bad.sum()),
                                               max_level=float(res["ratio"].max()),
                                               max_v_over=float(res["v_over"].max()),
                                               min_clearance=float(res["clear"].min()))
            if boundary:
                check = res
        print(f"[check] {time.time() - t0:.0f}s")
    roll = None
    if n_roll > 0:
        rng = np.random.default_rng(7)
        st, j = sample_tube(tube, n_roll, rng, boundary=True)
        roll = rollouts(tube, ctx, st, j, roll_steps)
        states, s_r, ratio, v_r, vb_r = roll
        clear = outline_clearance(ctx, states.astype(np.float64))
        duration = roll_steps * Settings.TIMESTEP_CONTROL
        print(f"[rollouts] {n_roll} x {duration:.0f}s from the boundary: max V/alpha {ratio.max():.3f}, "
              f"max v - v_bound {(v_r - vb_r).max():+.3f}, min clearance {clear.min():.3f} m")
        summary["rollouts"] = dict(runs=n_roll, seconds=float(duration), max_level=float(ratio.max()),
                                   max_v_over=float((v_r - vb_r).max()), min_clearance=float(clear.min()))
    with open(os.path.join(out_dir, f"{map_name}_tube_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    plot(tube, ctx, check, roll, out_dir, map_name)
    print(f"[plot] tube_{map_name}_*.png written to {out_dir}")
    lines = [f"saved to {out_dir} (npz, csv, summary, plots)"]
    if "one_step_boundary" in summary:
        b = summary["one_step_boundary"]
        lines.append(f"one-step check: {100 * b['violations'] / b['samples']:.1f}% of boundary states leave the tube "
                     f"(not a proof; safety comes from the MPC's replay check)")
    if "rollouts" in summary and summary["rollouts"]["min_clearance"] < 0.03:
        lines.append(f"WARNING: rollouts from the tube boundary came within {summary['rollouts']['min_clearance']:.3f} m "
                     f"of the border")
    banner(f"NEW TUBE READY for map {map_name} in {time.time() - t_start:.0f}s", lines, color="32")
    return tube


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--map", default=Settings.MAP_NAME)
    ap.add_argument("--friction-factor", type=float, default=0.7)
    ap.add_argument("--check", type=int, default=20000, help="one-step samples (boundary and interior each)")
    ap.add_argument("--rollouts", type=int, default=64)
    ap.add_argument("--rollout-steps", type=int, default=500)
    ap.add_argument("--out", default=None, help="output directory (default: utilities/maps/<map>/tube)")
    args = ap.parse_args()
    find(args.map, args.friction_factor, check_n=args.check, n_roll=args.rollouts, roll_steps=args.rollout_steps,
         out_dir=args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
