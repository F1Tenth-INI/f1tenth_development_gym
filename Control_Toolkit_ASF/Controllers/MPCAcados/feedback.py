"""Gain-scheduled LQR for the lateral error [n, mu, v_y, r, delta] of the OCP model.

``steer_cmd = steer_plan - K(v, kappa) (e - e_plan)``; linearised at steady cornering.
"""

from __future__ import annotations

import casadi as ca
import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.optimize import fsolve

from utilities.Settings import Settings

from .model import IX_DELTA, IX_MU, IX_N, IX_R, IX_VY, NX_CAR, euler_substep

LATERAL = [IX_N, IX_MU, IX_VY, IX_R, IX_DELTA]
Q = np.diag([10.0, 5.0, 0.1, 0.1, 0.1])
R = np.array([[5.0]])


class LateralFeedback:
    def __init__(self, veh, dt: float, n_sub: int, kappa_max: float):
        self.v = np.linspace(1.0, veh.v_max, 19)
        self.kappa = np.linspace(-1.05 * kappa_max, 1.05 * kappa_max, 43)
        self.K = self._build(veh, dt, n_sub)

    def _build(self, veh, dt, n_sub):
        x, u, k = ca.SX.sym("x", NX_CAR), ca.SX.sym("u", 2), ca.SX.sym("k")
        xk = x
        for _ in range(n_sub):
            xk = euler_substep(veh, {"kappa": lambda s: k}, xk, u, dt / n_sub, Settings.ODE_MODEL_OF_CAR_DYNAMICS)
        step = ca.Function("step", [x, u, k], [xk])
        jac = ca.Function("step_jacobians", [x, u, k], [ca.jacobian(xk, x)[LATERAL, LATERAL], ca.jacobian(xk, u)[LATERAL, 0]])

        def point(z, v):
            mu, vy, r, delta = z
            return np.array([0.0, 0.0, mu, v, vy, r, delta]), np.array([delta / veh.steering_multiplier, 0.0])

        gains = np.full((len(self.v), len(self.kappa), len(LATERAL)), np.nan)
        for i, v in enumerate(self.v):
            for j, kap in enumerate(self.kappa):
                if v * v * abs(kap) > 0.95 * veh.mu * veh.g:
                    continue

                def residual(z):
                    x0, u0 = point(z, v)
                    return (np.asarray(step(x0, u0, kap)).ravel() - x0)[[IX_N, IX_MU, IX_VY, IX_R]]

                z, _, ok, _ = fsolve(residual, [0.0, 0.0, v * kap, np.arctan((veh.lf + veh.lr) * kap)],
                                     full_output=True)
                if ok != 1 or not veh.s_min < z[3] < veh.s_max:
                    continue
                A, B = (np.asarray(m) for m in jac(*point(z, v), kap))
                try:
                    P = solve_discrete_are(A, B, Q, R)
                except (np.linalg.LinAlgError, ValueError):
                    continue
                gains[i, j] = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A).ravel()
            # beyond the friction limit: gain of the nearest valid curvature
            valid = np.flatnonzero(np.isfinite(gains[i, :, 0]))
            if len(valid) == 0:
                raise RuntimeError(f"no LQR gain at v = {v:.1f} m/s")
            for j in range(len(self.kappa)):
                gains[i, j] = gains[i, valid[np.argmin(np.abs(valid - j))]]
        return gains

    def __call__(self, v, kappa) -> np.ndarray:
        """Bilinear interpolation; ``v`` and ``kappa`` are arrays, returns ``(len(v), 5)``."""
        a = np.clip((np.asarray(v) - self.v[0]) / (self.v[1] - self.v[0]), 0.0, len(self.v) - 1.001)
        b = np.clip((np.asarray(kappa) - self.kappa[0]) / (self.kappa[1] - self.kappa[0]), 0.0,
                    len(self.kappa) - 1.001)
        i, j = a.astype(int), b.astype(int)
        a, b = (a - i)[:, None], (b - j)[:, None]
        return ((1 - a) * (1 - b) * self.K[i, j] + a * (1 - b) * self.K[i + 1, j]
                + (1 - a) * b * self.K[i, j + 1] + a * b * self.K[i + 1, j + 1])
