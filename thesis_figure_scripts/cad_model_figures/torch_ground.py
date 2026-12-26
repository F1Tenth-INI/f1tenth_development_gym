"""Differentiable torch version of the fitted Pacejka ground model (for multi-step training of residuals).
Physics: plant_core.core (torch port of vehicle_model/model.step); parameters: the JAX episode dict of data.EP (fitted Pacejka); delay line exactly as model.step: every 10 ms the
command is pushed into a 32-slot buffer (newest first) and slot round(delay / 0.01) is applied.
verify(): same windows, 2 s, JAX ctrl_step vs this -> max |difference|.
"""
import os
import sys

import numpy as np
import torch

import plant_core as PL  # noqa: E402

DEV = PL.DEV
SUB = 4


class Ground:
    def __init__(self, ep_jax):
        self.ep = {k: torch.tensor(float(np.asarray(v)), device=DEV, dtype=torch.float32)
                   for k, v in ep_jax.items() if np.asarray(v).ndim == 0}
        self.slot = [int(round(float(ep_jax["delay_steer"]) / 0.01)), int(round(float(ep_jax["delay_accel"]) / 0.01))]

    def p(self, k):
        return self.ep[k]

    def step(self, car, buf, a_act, u):
        """One control step (4 x 10 ms) with command u (B, 2) issued now. Returns car, buf, a_act."""
        mu = self.p("mu")
        for _ in range(SUB):
            buf = torch.cat([u[:, None, :], buf[:, :-1]], 1)
            delayed = torch.stack([buf[:, self.slot[0], 0], buf[:, self.slot[1], 1]], -1)
            car, a_act = PL.core(self.p, car, delayed, a_act, mu)
        return car, buf, a_act


def verify():
    import jax.numpy as jnp
    import data as D
    d = np.load("data.npz")
    starts = d["ev_starts"]
    W = [D.window(int(i), D.HE) for i in starts]
    C, B, U, Mm = [jnp.asarray(np.stack([w[k] for w in W])) for k in range(4)]
    s, _ = D.preroll_v(C, B, U, Mm)
    G = Ground(D.EP)
    car = torch.tensor(np.asarray(s["car"]), device=DEV)
    buf = torch.tensor(np.asarray(s["buf"]), device=DEV)
    a_act = torch.tensor(np.asarray(s["a_act"]), device=DEV)
    Ut = torch.tensor(np.asarray(U), device=DEV)
    err = 0.0
    sj = s
    for k in range(D.HE):
        sj = D.ctrl_step_v(sj, U[:, D.PRE + k])
        car, buf, a_act = G.step(car, buf, a_act, Ut[:, D.PRE + k])
        cj = np.asarray(sj["car"])
        e = np.abs(cj[:, [0, 1, 2, 6, 7, 9]] - car.cpu().numpy()[:, [0, 1, 2, 6, 7, 9]]).max()
        err = max(err, float(e))
    pos = np.hypot(np.asarray(sj["car"])[:, 6] - car.cpu().numpy()[:, 6], np.asarray(sj["car"])[:, 7] - car.cpu().numpy()[:, 7])
    print(f"torch vs JAX over 2 s, {len(starts)} windows: max |diff| (r, vx, vy, x, y, delta) {err:.2e}, "
          f"final position max {pos.max():.2e} m")
    return err


if __name__ == "__main__":
    verify()
