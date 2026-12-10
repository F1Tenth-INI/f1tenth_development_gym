"""Falsification of the tube invariance on the simulator step (random and adversarial search).

Usage::

    JAX_PLATFORMS=cpu python -m Control_Toolkit_ASF.Controllers.MPCAcados.verify_tube --map RCA1

The invariance conditions for one control period from a tube state ``x``
(``V = e^T E(v)^-1 e``, level ``alpha(s)``, speed band ``[v_lo, v_bound(s)]``):

1. ``V(x+) <= alpha(s+)``;
2. ``v_lo <= v(x+) <= v_bound(s+)``;
3. the car outline does not touch a border in any 10 ms sub-step.

Random search samples the tube (boundary and interior).  Adversarial search maximises the
violation of (1) and (2) by gradient ascent through the JAX simulator over the position
along the lap, the speed and the error direction on the tube boundary.  Neither is a proof.
"""

from __future__ import annotations

import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np

from utilities.state_utilities import (
    ANGULAR_VEL_Z_IDX as R_,
    LINEAR_VEL_X_IDX as VX,
    LINEAR_VEL_Y_IDX as VY,
    POSE_THETA_COS_IDX as COS,
    POSE_THETA_IDX as PSI,
    POSE_THETA_SIN_IDX as SIN,
    POSE_X_IDX as X_,
    POSE_Y_IDX as Y_,
    STEERING_ANGLE_IDX as DELTA,
)

from . import find_tube as FT
from . import tube as T
from .certifier import make_step


def _arc_pose(data, s, n):
    """JAX: x, y, heading of Frenet coordinates on the arc spline."""
    arcs = data["arcs"]
    M = arcs["kappa"].shape[0]
    s = jnp.mod(s, data["length"])
    j = jnp.minimum(jnp.floor(s / arcs["h"]).astype(jnp.int32), M - 1)
    sl, k, th = s - j * arcs["h"], arcs["kappa"][j], arcs["th"][j]
    ang = k * sl
    along = sl * jnp.sinc(ang / jnp.pi / 2.0)
    lx = along * jnp.cos(0.5 * ang) - n * jnp.sin(ang)
    ly = along * jnp.sin(0.5 * ang) + n * jnp.cos(ang)
    c, sn = jnp.cos(th), jnp.sin(th)
    return arcs["p"][j, 0] + c * lx - sn * ly, arcs["p"][j, 1] + sn * lx + c * ly, th + ang, j


def tube_state(data, s, v_frac, w, radius):
    """JAX: gym state of the tube point at arc length ``s``, speed ``v_lo + v_frac (v_bound - v_lo)``,
    error ``sqrt(radius alpha(s)) L(v) w / |w|``.  Returns ``(state, j)``."""
    c = data["c"]
    vb = T.Tube.profile(data, data["v_bound"], s)
    v = c["v_lo"] + jnp.clip(v_frac, 0.0, 1.0) * (vb - c["v_lo"])
    alpha = T.Tube.profile(data, data["alpha"], s)
    L = jnp.linalg.cholesky(T.Tube.shape(data, v))
    e = jnp.sqrt(alpha * radius) * (L @ (w / jnp.linalg.norm(w))) * (1.0 - 1e-4)
    k = T.Tube.profile(data, data["kappa_ref"], s + v * c["tau_ref"])
    z = T.bilinear(data["ss"], data["ss_v"], data["ss_k"], jnp.clip(v, data["ss_v"][0], data["ss_v"][-1]), k)
    x, y, th, j = _arc_pose(data, s, z[0] + e[0])
    psi = th + z[1] + e[1]
    psi = jnp.arctan2(jnp.sin(psi), jnp.cos(psi))
    st = jnp.zeros(10).at[X_].set(x).at[Y_].set(y).at[PSI].set(psi).at[COS].set(jnp.cos(psi))
    st = st.at[SIN].set(jnp.sin(psi)).at[VX].set(v).at[VY].set(z[2] + e[2]).at[R_].set(z[3] + e[3])
    st = st.at[DELTA].set(z[4] + e[4])
    return st.astype(jnp.float32), j


def make_objective(tube: T.Tube, ctx):
    step = make_step(ctx["ode"], ctx["dt_sim"])
    data, params, n_sub = tube.data, ctx["params"], ctx["n_sub"]

    def successor(st, j):
        u, j0 = T.Tube.policy(data, st, j)
        end = jax.lax.fori_loop(0, n_sub, lambda _, x: step(x, u, params), st)
        return end, j0

    def violation(s, v_frac, w, radius):
        """``max(V+/alpha+ - 1, (v+ - v_bound+) / 0.1, (v_lo - v+) / 0.1)``: > 0 is a counterexample."""
        st, j = tube_state(data, s, v_frac, w, radius)
        end, j0 = successor(st, j)
        _, _, V, a, v, vb = T.Tube.measure(data, end, j0)
        return jnp.maximum(jnp.maximum(V / jnp.maximum(a, 1e-9) - 1.0, (v - vb) / 0.1), (data["c"]["v_lo"] - v) / 0.1)

    return violation, successor


def adversarial(tube: T.Tube, ctx, starts, iters: int = 150, lr: float = 0.05):
    """Projected gradient ascent (Adam) on the violation over ``(s, v_frac, w)`` on the tube boundary."""
    violation, _ = make_objective(tube, ctx)
    f = lambda p: violation(p[0], p[1], p[2:], 1.0)
    vg = jax.jit(jax.vmap(jax.value_and_grad(f)))
    p = jnp.asarray(starts, jnp.float32)
    m, v2 = jnp.zeros_like(p), jnp.zeros_like(p)
    best, best_p = jnp.full(p.shape[0], -jnp.inf), p
    scale = jnp.concatenate([jnp.array([0.2, 0.1]), jnp.ones(T.N_E)])  # step size per parameter
    for it in range(iters):
        val, g = vg(p)
        g = jnp.nan_to_num(g)
        better = val > best
        best = jnp.where(better, val, best)
        best_p = jnp.where(better[:, None], p, best_p)
        m = 0.9 * m + 0.1 * g
        v2 = 0.999 * v2 + 0.001 * g * g
        p = p + lr * scale * (m / (1 - 0.9 ** (it + 1))) / (jnp.sqrt(v2 / (1 - 0.999 ** (it + 1))) + 1e-8)
        p = p.at[:, 1].set(jnp.clip(p[:, 1], 0.0, 1.0))
    return np.asarray(best), np.asarray(best_p)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--map", default=None)
    ap.add_argument("--friction-factor", type=float, default=0.7)
    ap.add_argument("--random", type=int, default=200000, help="random one-step samples (boundary and interior each)")
    ap.add_argument("--adversarial", type=int, default=512, help="adversarial searches")
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    from utilities.Settings import Settings
    map_name = args.map or Settings.MAP_NAME
    tube, ctx = FT.build_tube(FT.map_track(map_name), args.friction_factor)

    t0 = time.time()
    worst = []
    for boundary in (True, False):
        res = FT.check_one_step(tube, ctx, args.random, seed=args.seed + int(boundary), boundary=boundary)
        bad = res["violations"]
        print(f"[random] {'boundary' if boundary else 'interior'}: {bad.sum()} / {len(bad)} violations "
              f"({100 * bad.mean():.3f}%); max V+/alpha {res['ratio'].max():.4f}, "
              f"max v - v_bound {res['v_over'].max():+.4f}, min v - v_lo {-res['v_under'].max():+.4f}, "
              f"min outline clearance {res['clear'].min():.4f} m")
    print(f"[random] {time.time() - t0:.0f}s")

    if args.adversarial > 0:
        t0 = time.time()
        rng = np.random.default_rng(args.seed + 7)
        good = np.flatnonzero(tube.alpha > 0)
        s0 = tube.s_grid[rng.choice(good, args.adversarial)]
        starts = np.column_stack([s0, rng.uniform(0, 1, args.adversarial), rng.normal(size=(args.adversarial, T.N_E))])
        best, best_p = adversarial(tube, ctx, starts, iters=args.iters)
        order = np.argsort(-best)
        print(f"[adversarial] {args.adversarial} searches x {args.iters} steps in {time.time() - t0:.0f}s: "
              f"{np.sum(best > 0)} counterexamples; largest violation {best[order[0]]:+.4f}")
        violation, _ = make_objective(tube, ctx)
        for i in order[:5]:
            s, vf, w = best_p[i, 0], best_p[i, 1], best_p[i, 2:]
            print(f"   s = {s % tube.length:7.2f} m, v_frac = {vf:.2f}, violation {best[i]:+.4f} "
                  f"(re-evaluated {float(violation(s, vf, jnp.asarray(w), 1.0)):+.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
