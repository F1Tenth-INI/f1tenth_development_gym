"""Safe tube around the raceline: the terminal set of the safe MPC.

The tube is the set of car states

    T = { x :  v_lo <= v_x <= v_bound(s),   e^T P e <= alpha(s) }

* ``s, n, mu`` are Frenet coordinates of an *arc spline* reference: the raceline
  approximated by closed, tangent-continuous arcs of constant curvature (``ArcSpline``).
  On an arc the projection has a closed form and the error dynamics do not depend on the
  position along the arc, which keeps the invariance check small.
* ``e = [n, mu, v_y, r, delta] - x_ss(v_x, kappa)`` is the lateral error to the exact
  steady cornering state of the 40 ms simulator map at the current speed and curvature
  (``SteadyStates``), so every speed below ``v_bound`` has its own centre.
* ``v_bound(s)`` is a friction-limited speed profile (fraction ``f`` of mu g, braking
  combined with cornering); any lower speed down to ``v_lo`` is part of the tube.
* ``alpha(s)`` shrinks where the track is narrow, so the car outline fits between the
  borders everywhere in the tube.

Inside the tube the terminal controller ``kappa_f`` (``TubeController``) applies
``steer = delta_ss / steering_multiplier - K(v) e`` and a speed controller that keeps
``v_x`` below ``v_bound``.  ``find_tube.py`` computes everything for a map and checks
invariance on the simulator step.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import splev, splprep
from scipy.optimize import fsolve, least_squares

from utilities.state_utilities import (
    ANGULAR_VEL_Z_IDX as R_,
    LINEAR_VEL_X_IDX as VX,
    LINEAR_VEL_Y_IDX as VY,
    POSE_THETA_COS_IDX as COS,
    POSE_THETA_IDX as PSI,
    POSE_THETA_SIN_IDX as SIN,
    POSE_X_IDX as X_,
    POSE_Y_IDX as Y_,
    SLIP_ANGLE_IDX as SLIP,
    STEERING_ANGLE_IDX as DELTA,
)


N_E = 5  # lateral error [n, mu, v_y, r, delta]


def _wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


# ---------------------------------------------------------------------------- reference
class ArcSpline(NamedTuple):
    """Closed G1 chain of arcs: arc ``j`` starts at ``p[j]`` with heading ``th[j]``, curvature ``kappa[j]``, length ``h``."""
    kappa: np.ndarray  # (M,)
    h: float
    p: np.ndarray      # (M + 1, 2), p[M] == p[0]
    th: np.ndarray     # (M + 1,), th[M] == th[0] + 2 pi turns

    @property
    def M(self) -> int:
        return len(self.kappa)

    @property
    def length(self) -> float:
        return self.M * self.h

    @staticmethod
    def integrate(p0, th0, kappa, h):
        dth = kappa * h
        th = th0 + np.concatenate([[0.0], np.cumsum(dth)])
        chord = h * np.sinc(dth / (2.0 * np.pi))  # chord of an arc of length h
        mid = th[:-1] + 0.5 * dth
        steps = np.stack([chord * np.cos(mid), chord * np.sin(mid)], axis=1)
        return p0 + np.concatenate([[[0.0, 0.0]], np.cumsum(steps, axis=0)]), th

    @classmethod
    def fit(cls, xy: np.ndarray, seg_len: float = 0.2, smoothing: float = 0.02, smoothness: float = 0.5):
        """Least-squares arc chain through a closed polyline; closes exactly (position and heading)."""
        xy = np.asarray(xy, dtype=np.float64)
        if np.linalg.norm(xy[-1] - xy[0]) > 1e-6:
            xy = np.vstack([xy, xy[:1]])
        tck, _ = splprep(xy.T, s=len(xy) * smoothing ** 2, per=1)
        u = np.linspace(0.0, 1.0, 40 * len(xy) + 1)
        x, y = splev(u, tck)
        dx, dy = splev(u, tck, der=1)
        ddx, ddy = splev(u, tck, der=2)
        S = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
        curv = (dx * ddy - dy * ddx) / (dx ** 2 + dy ** 2) ** 1.5
        heading = np.unwrap(np.arctan2(dy, dx))
        turns = int(round((heading[-1] - heading[0]) / (2.0 * np.pi)))
        M = int(round(S[-1] / seg_len))
        knots = np.linspace(0.0, S[-1], M + 1)
        k0 = np.array([curv[(S >= a) & (S < b)].mean() for a, b in zip(knots[:-1], knots[1:])])
        target = np.stack([np.interp(knots, S, x), np.interp(knots, S, y)], axis=1)

        def residual(z):
            p, th = cls.integrate(target[0], heading[0], z[:M], z[M])
            return np.concatenate([
                (p - target).ravel() / 0.01,
                (p[-1] - p[0]) / 1e-5, [(th[-1] - th[0] - 2.0 * np.pi * turns) / 1e-5],
                np.diff(np.append(z[:M], z[0])) / smoothness,
            ])

        z = least_squares(residual, np.append(k0, S[-1] / M), method="trf",
                          x_scale=np.append(np.full(M, 0.1), 0.01), max_nfev=300).x
        kappa, h = z[:M], float(z[M])
        # close exactly: distribute the (tiny) remaining heading error, then rebuild
        kappa = kappa - (kappa.sum() * h - 2.0 * np.pi * turns) / (M * h)
        p, th = cls.integrate(target[0], heading[0], kappa, h)
        p[-1] = p[0]
        return cls(kappa, h, p, th)

    def point(self, s, n=0.0):
        """x/y of Frenet coordinates ``(s, n)``."""
        s = np.mod(np.asarray(s, dtype=np.float64), self.length)
        j = np.minimum((s / self.h).astype(int), self.M - 1)
        sl, k, th = s - j * self.h, self.kappa[j], self.th[j]
        ang = k * sl
        along = sl * np.sinc(ang / (2.0 * np.pi))
        cx, cy = along * np.cos(0.5 * ang), along * np.sin(0.5 * ang)  # point on the arc, arc frame
        nx, ny = -np.sin(ang), np.cos(ang)
        lx, ly = cx + n * nx, cy + n * ny
        c, sn = np.cos(th), np.sin(th)
        return np.stack([self.p[j, 0] + c * lx - sn * ly, self.p[j, 1] + sn * lx + c * ly], axis=-1)

    def heading(self, s):
        s = np.mod(np.asarray(s, dtype=np.float64), self.length)
        j = np.minimum((s / self.h).astype(int), self.M - 1)
        return self.th[j] + self.kappa[j] * (s - j * self.h)

    def curvature(self, s):
        s = np.mod(np.asarray(s, dtype=np.float64), self.length)
        return self.kappa[np.minimum((s / self.h).astype(int), self.M - 1)]

    def jax_arrays(self):
        return {"kappa": jnp.asarray(self.kappa, jnp.float32), "p": jnp.asarray(self.p[:-1], jnp.float32),
                "th": jnp.asarray(_wrap(self.th[:-1]), jnp.float32), "h": jnp.float32(self.h),
                "offsets": jnp.arange(-int(np.ceil(PROJECT_BACK / self.h)) - 1, int(np.ceil(PROJECT_AHEAD / self.h)) + 2)}


def arc_local(x, y, px, py, th, k):
    """Closed-form Frenet coordinates relative to the arc (circle or line) through ``(px, py)`` with heading ``th``.

    Returns ``(s, n, phi)``: arc length from the start, left offset, tangent rotation at the foot point.
    Valid for points closer than ``1 / |k|`` to the arc (``n < 1/k`` on the inside).
    """
    dx, dy = x - px, y - py
    c, sn = jnp.cos(th), jnp.sin(th)
    lx, ly = c * dx + sn * dy, -sn * dx + c * dy
    q = jnp.sqrt((k * lx) ** 2 + (1.0 - k * ly) ** 2)
    n = (2.0 * ly - k * (lx * lx + ly * ly)) / (1.0 + q)
    phi = jnp.arctan2(k * lx, 1.0 - k * ly)
    small = jnp.abs(k) < 1e-6
    s = jnp.where(small, lx, phi / jnp.where(small, 1.0, k))
    return s, n, phi


PROJECT_BACK, PROJECT_AHEAD = 0.25, 0.75  # [m] search window around the hint (more than one control period)


def project(arcs, state, j_hint):
    """Arc index, local ``s``, ``n`` and heading error of a gym state; searches the arcs within
    ``PROJECT_BACK`` / ``PROJECT_AHEAD`` metres of arc ``j_hint``."""
    M = arcs["kappa"].shape[0]
    js = (j_hint + arcs["offsets"]) % M
    s, n, phi = arc_local(state[X_], state[Y_], arcs["p"][js, 0], arcs["p"][js, 1], arcs["th"][js], arcs["kappa"][js])
    h = arcs["h"]
    # foot point on the arc: 0 <= s < h; otherwise the distance to the nearer end
    outside = jnp.maximum(-s, s - h)
    i = jnp.argmin(jnp.where(outside <= 0.0, jnp.abs(n), 1e3 + outside))
    j = js[i]
    mu = state[PSI] - arcs["th"][j] - phi[i]
    mu = jnp.arctan2(jnp.sin(mu), jnp.cos(mu))
    return j, s[i], n[i], mu


def gym_state(arcs: ArcSpline, s, n, mu, vx, vy, r, delta) -> np.ndarray:
    """Gym states (..., 10) from Frenet coordinates and body states."""
    s, n, mu, vx, vy, r, delta = np.broadcast_arrays(*(np.asarray(a, dtype=np.float64) for a in (s, n, mu, vx, vy, r, delta)))
    xy = arcs.point(s, n)
    psi = _wrap(arcs.heading(s) + mu)
    out = np.zeros(s.shape + (10,))
    out[..., X_], out[..., Y_], out[..., PSI] = xy[..., 0], xy[..., 1], psi
    out[..., COS], out[..., SIN] = np.cos(psi), np.sin(psi)
    out[..., VX], out[..., VY], out[..., R_], out[..., DELTA] = vx, vy, r, delta
    out[..., SLIP] = np.arctan(vy / np.maximum(vx, 1e-3))
    return out


# ------------------------------------------------------------------------- dynamics
def period_map(dt_sim: float, n_sub: int, ode_model: str):
    """One control period of the simulator: ``n_sub`` steps with a held command."""
    from .certifier import make_step  # certifier imports this module
    step = make_step(ode_model, dt_sim)

    def F(state, command, params):
        return jax.lax.fori_loop(0, n_sub, lambda _, s: step(s, command, params), state)

    return F


def esc_inverse(a, brake, accel):
    """Raw command that the ESC scaling (``tanh(25 c)`` blend) turns into acceleration ``a``; 4 Newton steps."""
    c = jnp.where(a < 0.0, a / brake, a / accel)
    for _ in range(4):
        t = jnp.tanh(25.0 * c)
        m = 0.5 * ((1.0 - t) * brake + (1.0 + t) * accel)
        dm = 12.5 * (1.0 - t * t) * (accel - brake)
        c = c - (c * m - a) / (m + c * dm)
    return c


class SteadyStates:
    """Exact steady cornering of the control-period map, on a ``(v, kappa)`` grid.

    The car circles concentrically with the reference arc (``n = 0``): after one period it has
    the same lateral offset, heading error and body state.  Unknowns ``[mu, v_y, r, delta, a]``
    (``a`` holds the speed); the steering equation holds by construction (``steer = delta / multiplier``).
    Stored as ``[n = 0, mu, v_y, r, delta, a]``.
    """

    def __init__(self, F, params, steer_mult, brake, accel, v_grid, k_grid):
        self.v, self.k = np.asarray(v_grid, float), np.asarray(k_grid, float)

        def residual(z, v, k):
            mu, vy, r, delta, a = z
            st = jnp.zeros(10).at[PSI].set(mu).at[COS].set(jnp.cos(mu)).at[SIN].set(jnp.sin(mu))
            st = st.at[VX].set(v).at[VY].set(vy).at[R_].set(r).at[DELTA].set(delta)
            nxt = F(st, jnp.array([delta / steer_mult, esc_inverse(a, brake, accel)]), params)
            _, n1, phi = arc_local(nxt[X_], nxt[Y_], 0.0, 0.0, 0.0, k)
            mu1 = jnp.arctan2(jnp.sin(nxt[PSI] - phi), jnp.cos(nxt[PSI] - phi))
            return jnp.array([n1, mu1 - mu, nxt[VX] - v, nxt[VY] - vy, nxt[R_] - r])

        self._res = jax.jit(residual)
        self._jac = jax.jit(jax.jacfwd(residual))
        table = np.full((len(self.v), len(self.k), 6), np.nan)
        self.residual = np.full((len(self.v), len(self.k)), np.nan)
        j0 = int(np.argmin(np.abs(self.k)))
        for i, v in enumerate(self.v):
            for side in (range(j0, len(self.k)), range(j0, -1, -1)):  # outwards from straight, warm start
                guess = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
                for j in side:
                    k = self.k[j]
                    z, info, ok, _ = fsolve(lambda z: np.asarray(self._res(z, v, k), float), guess,
                                            fprime=lambda z: np.asarray(self._jac(z, v, k), float), full_output=True)
                    res = float(np.max(np.abs(info["fvec"])))
                    self.residual[i, j] = res
                    if not (res < 1e-5 and abs(z[3]) < 0.95 * float(params[17])):
                        break  # beyond the grip or steering limit: tighter curves fail too
                    table[i, j] = np.concatenate([[0.0], z])
                    guess = z
        self.valid = np.all(np.isfinite(table), axis=-1)
        if not self.valid[:, j0].all():
            raise RuntimeError("no steady state on a straight line at some grid speed")
        # beyond the grip limit: value of the nearest valid curvature (only used by interpolation corners)
        for i in range(len(self.v)):
            ok = np.flatnonzero(self.valid[i])
            table[i] = table[i, ok[np.argmin(np.abs(np.arange(len(self.k))[:, None] - ok[None]), axis=1)]]
        self.table = table

    def __call__(self, v, k):
        """Bilinear interpolation, ``(..., 6)``: ``[n, mu, v_y, r, delta, a]``."""
        return bilinear(self.table, self.v, self.k, v, k)


def bilinear(table, xg, yg, x, y):
    xp = jnp if isinstance(x, jax.Array) else np
    a = xp.clip((x - xg[0]) / (xg[1] - xg[0]), 0.0, len(xg) - 1.0001)
    b = xp.clip((y - yg[0]) / (yg[1] - yg[0]), 0.0, len(yg) - 1.0001)
    i, j = a.astype(int), b.astype(int)
    a, b = (a - i)[..., None], (b - j)[..., None]
    return ((1 - a) * (1 - b) * table[i, j] + a * (1 - b) * table[i + 1, j]
            + (1 - a) * b * table[i, j + 1] + a * b * table[i + 1, j + 1])


def error_map(F, params, steer_mult, brake, accel):
    """Lateral error after one period on a circle of curvature ``k``, relative to the steady state ``z`` at speed ``v``.

    ``e1 = g(e, du, v, k, z)``; the speed is held by the steady-state command ``z[5]``.
    """
    def g(e, du, v, k, z):
        n, mu, vy, r, delta = z[:5] + e
        st = jnp.zeros(10).at[Y_].set(n).at[PSI].set(mu).at[COS].set(jnp.cos(mu)).at[SIN].set(jnp.sin(mu))
        st = st.at[VX].set(v).at[VY].set(vy).at[R_].set(r).at[DELTA].set(delta)
        nxt = F(st, jnp.array([z[4] / steer_mult + du, esc_inverse(z[5], brake, accel)]), params)
        _, n1, phi = arc_local(nxt[X_], nxt[Y_], 0.0, 0.0, 0.0, k)
        mu1 = jnp.arctan2(jnp.sin(nxt[PSI] - phi), jnp.cos(nxt[PSI] - phi))
        return jnp.array([n1, mu1, nxt[VY], nxt[R_], nxt[DELTA]]) - z[:5]

    return jax.jit(g)


def linearise(g, ss: SteadyStates, v, k, step=(2e-3, 2e-3, 1e-2, 2e-2, 2e-3), du=2e-3):
    """``A, B`` of the lateral error for one period at steady state ``(v, k)`` by central differences.

    Finite differences on purpose: at the exact steady state the servo error is zero and the
    simulator's servo mask ``|diff| > deadband`` has a zero derivative.
    """
    z = jnp.asarray(ss(np.float64(v), np.float64(k)))
    A = np.zeros((N_E, N_E))
    for i, h in enumerate(step):
        d = np.zeros(N_E)
        d[i] = h
        A[:, i] = (np.asarray(g(jnp.asarray(d), 0.0, v, k, z)) - np.asarray(g(jnp.asarray(-d), 0.0, v, k, z))) / (2 * h)
    zero = jnp.zeros(N_E)
    B = ((np.asarray(g(zero, du, v, k, z)) - np.asarray(g(zero, -du, v, k, z))) / (2 * du)).reshape(N_E, 1)
    return A, B


# --------------------------------------------------------------------- speed profile
def speed_bound(arcs: ArcSpline, mu_g: float, f: float, v_cap: float, ds: float = 0.02):
    """Friction-limited speed profile on a fine grid: ``v^2 |kappa| <= f mu g`` and braking within the
    remaining part of the circle ``f mu g`` (backward pass, periodic).  Returns ``(s, v)``."""
    n = int(np.ceil(arcs.length / ds))
    s = np.arange(n) * arcs.length / n
    step = arcs.length / n
    k = np.abs(arcs.curvature(s))
    a_tot = f * mu_g
    v = np.minimum(v_cap, np.sqrt(a_tot / np.maximum(k, 1e-9)))
    for _ in range(3):  # periodic: repeat the backward pass
        for i in range(n - 1, -1, -1):
            v_next = v[(i + 1) % n]
            lat = v_next ** 2 * max(k[i], k[(i + 1) % n])
            a_brake = np.sqrt(max(a_tot ** 2 - lat ** 2, 0.0))
            v[i] = min(v[i], np.sqrt(v_next ** 2 + 2.0 * a_brake * step))
    return s, v


# ------------------------------------------------------------------- metric design (SDP)
SCALE = np.array([0.1, 0.1, 0.5, 1.0, 0.1])  # typical [n, mu, v_y, r, delta] errors; conditions the SDP


class MetricDesign(NamedTuple):
    v_knots: np.ndarray  # (Kv,) speeds of the shape knots
    E: np.ndarray        # (Kv, 5, 5) level-1 tube {e : e^T E(v)^-1 e <= 1}; E(v) piecewise linear in v
    K_v: np.ndarray      # gain table speeds
    K_k: np.ndarray      # gain table curvatures
    K: np.ndarray        # (len(K_v), len(K_k), 5) steering feedback gains [command / error]
    size: float          # the level-1 tube contains every (n, mu) with (n / size)^2 + (mu / (size / 2))^2 <= 1


SDP_EPS = 1e-4  # SCS tolerance of the metric SDP (1e-6 gives the same tube within 1e-4, 2.3x slower)


def design_metric(g, ss: SteadyStates, *, v_knots, mu_g: float, f: float, v_lo: float, rho: float, sigma: float,
                  gamma: float, caps, u_max: float, dt: float, v_step: float = 0.5, k_step: float = 0.1,
                  verbose: bool = False) -> MetricDesign:
    """Speed-scheduled ellipsoidal tube and feedback gains from one SDP (Tearle et al. 2021 style, with ``E(v)``).

    At every grid point ``(v_i, kappa_i)`` with ``v_i^2 |kappa_i| <= 1.1 f mu g`` the linearised error
    dynamics ``e+ = (A_i - B_i K_i) e`` must contract the level sets of ``V = e^T E(v_i)^-1 e`` at the rate
    ``min(rho v_i, sigma)`` [1/s] (per metre at low speed, per second at high speed):

        (A_cl E A_cl^T) <= (1 - c_i dt) E   <=>   -c_i E - (M E + E M^T) - dt M E M^T >= 0,  M = (A_cl - I) / dt,

    written as one LMI in ``E`` and ``Y_i = K_i E`` (well conditioned although ``A_cl`` is close to ``I``).
    ``E`` is piecewise linear in ``v`` with ``(1 - gamma dv) E_k <= E_k+1 <= (1 + gamma dv) E_k`` so that
    the tube changes slowly with the speed.  The feedback stays within ``u_max`` on the level-1 tube, the
    errors of ``mu, v_y, r, delta`` within ``caps``.  Maximises the guaranteed ``(n, mu)`` extent.
    """
    import cvxpy as cp
    D, Di = np.diag(SCALE), np.diag(1.0 / SCALE)
    dv, dk = ss.v[1] - ss.v[0], ss.k[1] - ss.k[0]
    iv = [i for i, v in enumerate(ss.v) if v >= v_lo - 1e-9 and abs((v - v_lo) / v_step - round((v - v_lo) / v_step)) < 1e-6]
    ik = [j for j, k in enumerate(ss.k) if abs(k / k_step - round(k / k_step)) < 1e-6]
    if v_step % dv > 1e-9 and abs(v_step % dv - dv) > 1e-9:
        raise ValueError("v_step must be a multiple of the steady-state grid")
    v_knots = np.asarray(v_knots, float)
    Ek = [cp.Variable((N_E, N_E), symmetric=True) for _ in v_knots]
    t = cp.Variable()
    inner = Di @ np.diag([1.0, 0.25, 0.0, 0.0, 0.0]) @ Di
    cons = []
    for E in Ek:
        cons += [E - t * inner >> 0] + [E[i, i] <= (caps[i] / SCALE[i]) ** 2 for i in range(1, N_E)]
    for a, b, h in zip(Ek[:-1], Ek[1:], np.diff(v_knots)):
        cons += [b - (1.0 - gamma * h) * a >> 0, (1.0 + gamma * h) * a - b >> 0]
    points, Ys = [], []
    for i in iv:
        v = ss.v[i]
        q = int(np.clip(np.searchsorted(v_knots, v, side="right") - 1, 0, len(v_knots) - 2))
        w = (v - v_knots[q]) / (v_knots[q + 1] - v_knots[q])
        E = (1.0 - w) * Ek[q] + w * Ek[q + 1]
        for j in ik:
            if not ss.valid[i, j] or v * v * abs(ss.k[j]) > 1.1 * f * mu_g:
                continue
            A, B = linearise(g, ss, v, ss.k[j])
            A, B = Di @ A @ D, Di @ B
            Y = cp.Variable((1, N_E))
            ME = ((A - np.eye(N_E)) @ E - B @ Y) / dt
            X = cp.bmat([[-min(rho * v, sigma) * E - ME - ME.T, np.sqrt(dt) * ME], [np.sqrt(dt) * ME.T, E]])
            Z = cp.bmat([[np.array([[u_max ** 2]]), Y], [Y.T, E]])
            cons += [0.5 * (X + X.T) >> 0, 0.5 * (Z + Z.T) >> 0]
            points.append((i, j, E))
            Ys.append(Y)
    prob = cp.Problem(cp.Maximize(t), cons)
    prob.solve(solver="SCS", max_iters=200000, eps=SDP_EPS, verbose=verbose)
    if prob.status not in ("optimal", "optimal_inaccurate") or t.value is None or t.value <= 0:
        raise RuntimeError(f"tube metric SDP failed: {prob.status}")
    K = np.full((len(iv), len(ik), N_E), np.nan)
    for (i, j, E), Y in zip(points, Ys):
        K[iv.index(i), ik.index(j)] = (Y.value @ np.linalg.inv(E.value) @ Di).ravel()
    for a in range(len(iv)):  # beyond the grip limit: gain of the nearest curvature
        ok = np.flatnonzero(np.isfinite(K[a, :, 0]))
        K[a] = K[a, ok[np.argmin(np.abs(np.arange(len(ik))[:, None] - ok[None]), axis=1)]]
    E_val = np.array([D @ E.value @ D for E in Ek])
    return MetricDesign(v_knots, 0.5 * (E_val + E_val.transpose(0, 2, 1)), ss.v[iv], ss.k[ik], K, float(np.sqrt(t.value)))


def smooth_curvature(arcs: ArcSpline, s_grid) -> np.ndarray:
    """Curvature interpolated linearly between the arc midpoints (continuous, periodic)."""
    mid = (np.arange(arcs.M) + 0.5) * arcs.h
    return np.interp(np.mod(s_grid, arcs.length), np.concatenate([[mid[-1] - arcs.length], mid, [mid[0] + arcs.length]]),
                     np.concatenate([[arcs.kappa[-1]], arcs.kappa, [arcs.kappa[0]]]))


# ---------------------------------------------------------------------------------- tube
class Tube:
    """The tube (terminal set) and its controller ``kappa_f``; see the module docstring.

    Membership and the controller are pure JAX functions of ``Tube.data`` (jnp arrays) so they run inside
    jitted rollouts: ``Tube.policy(data, state, j_hint)``, ``Tube.measure(data, state, j_hint)``.
    """

    ARRAYS = ("kappa", "p", "th", "ss_v", "ss_k", "ss", "v_knots", "E", "K_v", "K_k", "K",
              "s_grid", "kappa_ref", "v_bound", "v_target", "alpha", "alpha_width")

    def __init__(self, **kw):
        for name in self.ARRAYS:
            setattr(self, name, np.asarray(kw.pop(name), float))
        self.h = float(kw.pop("h"))
        self.consts = dict(kw.pop("consts"))
        self.meta = dict(kw.pop("meta", {}))
        if kw:
            raise TypeError(f"unknown fields {sorted(kw)}")
        self.arcs = ArcSpline(self.kappa, self.h, self.p, self.th)
        self._data = None

    @classmethod
    def build(cls, arcs: ArcSpline, ss: SteadyStates, metric: MetricDesign, s_grid, v_bound, v_target, alpha,
              alpha_width, consts: dict, meta: dict | None = None) -> "Tube":
        return cls(kappa=arcs.kappa, h=arcs.h, p=arcs.p, th=arcs.th, ss_v=ss.v, ss_k=ss.k, ss=ss.table,
                   v_knots=metric.v_knots, E=metric.E, K_v=metric.K_v, K_k=metric.K_k, K=metric.K,
                   s_grid=s_grid, kappa_ref=smooth_curvature(arcs, s_grid), v_bound=v_bound, v_target=v_target, alpha=alpha, alpha_width=alpha_width,
                   consts=consts, meta=meta or {})

    def save(self, path: str) -> None:
        import json
        import os
        tmp = f"{path}.{os.getpid()}.tmp.npz"
        np.savez(tmp, **{k: getattr(self, k) for k in self.ARRAYS}, h=self.h,
                 consts=json.dumps(self.consts), meta=json.dumps(self.meta))
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> "Tube":
        import json
        z = np.load(path)
        return cls(**{k: z[k] for k in cls.ARRAYS}, h=float(z["h"]), consts=json.loads(str(z["consts"])),
                   meta=json.loads(str(z["meta"])))

    @property
    def length(self) -> float:
        return self.arcs.length

    @property
    def data(self):
        if self._data is None:
            f32 = lambda a: jnp.asarray(a, jnp.float32)
            self._data = {
                "arcs": self.arcs.jax_arrays(), "length": jnp.float32(self.length),
                "ss": f32(self.ss), "ss_v": f32(self.ss_v), "ss_k": f32(self.ss_k),
                "v_knots": f32(self.v_knots), "E": f32(self.E),
                "K": f32(self.K), "K_v": f32(self.K_v), "K_k": f32(self.K_k),
                "ds": jnp.float32(self.s_grid[1] - self.s_grid[0]),
                "v_bound": f32(self.v_bound), "v_target": f32(self.v_target), "alpha": f32(self.alpha),
                "kappa_ref": f32(self.kappa_ref),
                "c": {k: jnp.float32(v) for k, v in self.consts.items()},
            }
        return self._data

    # ---------------------------------------------------------------- numpy helpers
    def profile_np(self, table, s):
        q = np.mod(np.asarray(s, float), self.length) / (self.s_grid[1] - self.s_grid[0])
        i = np.floor(q).astype(int)
        a = q - i
        n = len(table)
        return (1.0 - a) * table[i % n] + a * table[(i + 1) % n]

    def E_np(self, v):
        """Shape ``E(v)``, ``(..., 5, 5)``."""
        v = np.clip(np.asarray(v, float), self.v_knots[0], self.v_knots[-1])
        q = np.clip(np.searchsorted(self.v_knots, v, side="right") - 1, 0, len(self.v_knots) - 2)
        w = ((v - self.v_knots[q]) / (self.v_knots[q + 1] - self.v_knots[q]))[..., None, None]
        return (1.0 - w) * self.E[q] + w * self.E[q + 1]

    def kappa_np(self, s, v):
        """Reference curvature used for the steady state at ``s`` and speed ``v``."""
        return self.profile_np(self.kappa_ref, np.asarray(s) + np.maximum(v, 0.0) * self.consts["tau_ref"])

    def steady_np(self, v, k):
        return bilinear(self.ss, self.ss_v, self.ss_k, np.clip(v, self.ss_v[0], self.ss_v[-1]), k)

    # ------------------------------------------------------------------- JAX functions
    @staticmethod
    def profile(data, table, s):
        n = table.shape[0]
        q = jnp.mod(s, data["length"]) / data["ds"]
        i = jnp.floor(q).astype(jnp.int32)
        a = q - i
        return (1.0 - a) * table[i % n] + a * table[(i + 1) % n]

    @staticmethod
    def shape(data, v):
        vk = data["v_knots"]
        v = jnp.clip(v, vk[0], vk[-1])
        q = jnp.clip(jnp.searchsorted(vk, v, side="right") - 1, 0, vk.shape[0] - 2)
        w = (v - vk[q]) / (vk[q + 1] - vk[q])
        return (1.0 - w) * data["E"][q] + w * data["E"][q + 1]

    @staticmethod
    def errors(data, state, j_hint):
        """``j, s, e, v, z, kappa``: arc, arc length, lateral error, speed, steady state and curvature."""
        arcs = data["arcs"]
        j, s_loc, n, mu = project(arcs, state, j_hint)
        v = state[VX]
        s = j * arcs["h"] + s_loc
        # reference: steady cornering at the (continuous) raceline curvature a little ahead
        k = Tube.profile(data, data["kappa_ref"], s + jnp.maximum(v, 0.0) * data["c"]["tau_ref"])
        z = bilinear(data["ss"], data["ss_v"], data["ss_k"], jnp.clip(v, data["ss_v"][0], data["ss_v"][-1]), k)
        e = jnp.array([n, mu, state[VY], state[R_], state[DELTA]]) - z[:5]
        e = e.at[1].set(jnp.arctan2(jnp.sin(e[1]), jnp.cos(e[1])))
        return j, s, e, v, z, k

    @staticmethod
    def measure(data, state, j_hint):
        """``j, s, V, alpha(s), v, v_bound(s)``; the state is in the tube iff
        ``V <= alpha(s)`` and ``v_lo <= v <= v_bound(s)``."""
        j, s, e, v, _, _ = Tube.errors(data, state, j_hint)
        V = e @ jnp.linalg.solve(Tube.shape(data, v), e)
        return j, s, V, Tube.profile(data, data["alpha"], s), v, Tube.profile(data, data["v_bound"], s)

    @staticmethod
    def evaluate(data, state, j_hint, brake):
        """One projection for everything: ``(command, braking command, j, V / alpha(s), v in band)``.

        The braking command uses the same steering and brakes with ``brake`` (a fraction) of the
        grip left by cornering."""
        c = data["c"]
        j, s, e, v, z, k = Tube.errors(data, state, j_hint)
        K = bilinear(data["K"], data["K_v"], data["K_k"], jnp.clip(v, data["K_v"][0], data["K_v"][-1]), k)
        steer = z[4] / c["steer_mult"] - K @ e
        # speed: lowest target over the preview, braking within the grip left by cornering
        lat = v * v * jnp.abs(k)
        budget = jnp.sqrt(jnp.maximum((c["brake_factor"] * c["mu_g"]) ** 2 - lat * lat, 0.0))
        ahead = jnp.maximum(v, 0.0) * c["preview"]
        prof = lambda d: Tube.profile(data, data["v_target"], s + d)
        v_tgt = jnp.maximum(jnp.minimum(jnp.minimum(prof(0.0), prof(0.5 * ahead)), prof(ahead)), c["v_lo"])
        a_des = jnp.clip(c["speed_gain"] * (v_tgt - v), -budget, jnp.minimum(c["accel_limit"], budget))
        # feed-forward: thrust that holds the *target* speed (it grows steeply with the speed in the
        # ks/Pacejka blend, so the current speed would feed back positively)
        hold = lambda u: bilinear(data["ss"][..., 5:], data["ss_v"], data["ss_k"],
                                  jnp.clip(u, data["ss_v"][0], data["ss_v"][-1]), k)[0]
        accel = esc_inverse(hold(jnp.minimum(v, v_tgt)) + a_des, c["brake"], c["accel"])
        a_brake = -brake * jnp.sqrt(jnp.maximum(c["mu_g"] ** 2 - lat * lat, 0.0))
        accel_brake = esc_inverse(hold(0.0) + a_brake, c["brake"], c["accel"])
        V = e @ jnp.linalg.solve(Tube.shape(data, v), e)
        level = V / Tube.profile(data, data["alpha"], s)
        band = (v >= c["v_lo"]) & (v <= Tube.profile(data, data["v_bound"], s))
        return (jnp.array([steer, accel]).astype(jnp.float32), jnp.array([steer, accel_brake]).astype(jnp.float32),
                j, level, band)

    @staticmethod
    def policy(data, state, j_hint):
        """Terminal controller ``kappa_f``: ``(command, j)``."""
        command, _, j, _, _ = Tube.evaluate(data, state, j_hint, 0.0)
        return command, j


# ----------------------------------------------------------------------------- tube size
def projected_ring(E: np.ndarray, n_dir: int = 64) -> np.ndarray:
    """Boundary of the union over the shapes ``E`` of the level-1 tube projected on ``(n, mu)``, ``(n_dir, 2)``."""
    t = np.linspace(0.0, 2.0 * np.pi, n_dir, endpoint=False)
    u = np.stack([np.cos(t), np.sin(t)], axis=1)
    inv2 = np.linalg.inv(E[:, :2, :2])                                    # (K, 2, 2)
    r = 1.0 / np.sqrt(np.einsum("di,kij,dj->kd", u, inv2, u))             # (K, n_dir)
    return u * r.max(axis=0)[:, None]


def width_levels(tube_like, field, outline: np.ndarray, spacing: float, margin: float, v_lo: float,
                 ds: float = 0.05, iterations: int = 16):
    """Largest level ``alpha_w(s) <= 1`` such that every pose of the tube cross-section at ``s`` keeps
    ``margin`` between the car outline and the borders (lower-bound distance field ``field``).

    The cross-section is the union over the speed band ``[v_lo, v_bound(s)]`` of the projected
    ellipses, shifted by the steady heading error ``mu_ss``; it is sampled on its boundary, at half
    size and at its centre (nested sets: the check is monotone in the level).
    """
    tb = tube_like
    s = np.arange(0.0, tb.length, ds)
    vb = tb.profile_np(tb.v_bound, s)
    v_samples = np.arange(v_lo, tb.v_knots[-1] + 1e-9, 0.25)
    # (n, mu_e) ring per s: union of shapes for the speeds in the band (shapes at the samples)
    E_all = tb.E_np(v_samples)                                            # (V, 5, 5)
    rings = np.stack([projected_ring(E_all[v_samples <= max(b, v_lo) + 1e-9]) for b in vb])  # (S, R, 2)
    mu_ss = np.stack([tb.steady_np(np.full_like(s, v), tb.kappa_np(s, v))[:, 1] for v in v_samples], axis=1)
    mu_ss = np.where(v_samples[None] <= vb[:, None] + 1e-9, mu_ss, np.nan)
    mu_lo, mu_hi = np.nanmin(mu_ss, axis=1), np.nanmax(mu_ss, axis=1)
    pts_unit = np.concatenate([rings, 0.5 * rings, np.zeros((len(s), 1, 2))], axis=1)       # (S, P, 2)
    th0 = tb.arcs.heading(s)

    def clearance(alpha, idx):
        p = np.sqrt(alpha)[:, None, None] * pts_unit[idx]
        n = np.concatenate([p[..., 0], p[..., 0]], axis=1)
        mu = np.concatenate([mu_lo[idx, None] + p[..., 1], mu_hi[idx, None] + p[..., 1]], axis=1)
        xy = tb.arcs.point(np.broadcast_to(s[idx, None], n.shape), n)
        th = th0[idx, None] + mu
        c, sn = np.cos(th)[..., None], np.sin(th)[..., None]
        corners = xy[..., None, :] + np.stack([c * outline[:, 0] - sn * outline[:, 1],
                                               sn * outline[:, 0] + c * outline[:, 1]], axis=-1)
        return field(corners).min(axis=(1, 2)) - 0.5 * spacing

    def bisect(idx):
        """Bisection for the positions ``idx`` (independent per position: chunks run in parallel)."""
        lo, hi = np.zeros(len(idx)), np.ones(len(idx))
        lo[clearance(hi, idx) >= margin] = 1.0
        for _ in range(iterations):
            mid = 0.5 * (lo + hi)
            ok = clearance(mid, idx) >= margin
            lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid)
        lo[clearance(np.zeros(len(idx)), idx) < margin] = 0.0
        return lo

    from concurrent.futures import ThreadPoolExecutor
    import os
    chunks = np.array_split(np.arange(len(s)), max(1, min(len(s) // 16, 4 * (os.cpu_count() or 1))))
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as ex:
        return s, np.concatenate(list(ex.map(bisect, chunks)))


def level_profile(s, alpha_w, v_bound, rho: float, sigma: float, share: float):
    """``alpha(s) <= alpha_w(s)``, shrinking ahead of narrow parts no faster than ``share`` of the
    designed contraction ``min(rho, sigma / v)`` per metre (periodic backward pass)."""
    alpha = np.asarray(alpha_w, float).copy()
    ds = s[1] - s[0]
    rate = share * np.minimum(rho, sigma / np.maximum(v_bound, 1e-3))
    grow = np.exp(rate * ds)
    n = len(s)
    for _ in range(3):
        for i in range(n - 1, -1, -1):
            alpha[i] = min(alpha[i], alpha[(i + 1) % n] * grow[i])
    return alpha
