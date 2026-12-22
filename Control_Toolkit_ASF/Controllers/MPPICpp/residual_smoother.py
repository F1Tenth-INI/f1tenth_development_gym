"""Offline (delayed) state estimation for the residual's training data: extended Kalman filter forward, Rauch-Tung-Striebel
smoother backward over a finished stretch of driving, so every state is estimated from the measurements before AND after it.
Process model: the controller's car model plus, once there is one, the current residual (as a known offset per step). The noise levels are
estimated from the data by a few EM iterations."""
import numpy as np

IX = np.array([0, 1, 2, 3, 6, 7, 9])                       # yaw rate, v_x, v_y, heading, x, y, steering of the 10-dim state
Q0 = np.array([0.3, 0.06, 0.06, 0.005, 0.005, 0.005, 0.02])  # start: process std per step (error of the car model)
R0 = np.full(7, 0.03)                                      # start: measurement std
QMIN = np.array([1e-2, 3e-3, 3e-3, 1e-3, 1e-3, 1e-3, 1e-3])
RMIN = np.full(7, 1e-3)
EPS = np.array([1e-2, 1e-2, 1e-2, 1e-3, 1e-2, 1e-2, 1e-3], np.float32)


def full(z):
    """(..., 7) -> (..., 10) state"""
    s = np.zeros(z.shape[:-1] + (10,), np.float32)
    s[..., IX] = z
    s[..., 3] = np.angle(np.exp(1j * z[..., 3]))
    s[..., 4], s[..., 5] = np.cos(z[..., 3]), np.sin(z[..., 3])
    s[..., 8] = np.arctan2(z[..., 2], np.maximum(z[..., 1], 1e-3))
    return s


def _diff(a, b):
    d = a - b
    d[..., 3] = np.angle(np.exp(1j * d[..., 3]))
    return d


def _predict(model, z, P, u, off, Q):
    """EKF prediction: mean (model + offset), covariance, Jacobian by central differences"""
    Z = np.concatenate([z[None], z + np.diag(EPS), z - np.diag(EPS)])
    N = model(full(Z), np.repeat(np.asarray(u, np.float32)[None], 15, 0))[:, IX].astype(float)
    N[:, 3] = Z[:, 3] + np.angle(np.exp(1j * (N[:, 3] - Z[:, 3])))
    F = ((N[1:8] - N[8:]) / (2 * EPS[:, None])).T
    return N[0] + off, F @ P @ F.T + Q, F


def _update(mp, Pp, y, R):
    K = np.linalg.solve(Pp + R, Pp).T
    A = np.eye(7) - K
    return mp + K @ _diff(y, mp), A @ Pp @ A.T + K @ R @ K.T


def _pass(Y, U, model, off, q, r):
    """filter + smoother; returns smoothed means, filtered means, and the EM updates of q and r"""
    n = len(Y)
    Q, R = np.diag(q ** 2), np.diag(r ** 2)
    m, P, mp, Pp, F = np.zeros((n, 7)), np.zeros((n, 7, 7)), np.zeros((n, 7)), np.zeros((n, 7, 7)), np.zeros((n, 7, 7))
    m[0], P[0] = Y[0], R
    for t in range(1, n):
        mp[t], Pp[t], F[t] = _predict(model, m[t - 1], P[t - 1], U[t - 1], off[t], Q)
        m[t], P[t] = _update(mp[t], Pp[t], Y[t], R)
    ms, Ps = m.copy(), P.copy()
    qq = np.zeros(7)
    for t in range(n - 2, -1, -1):
        G = np.linalg.solve(Pp[t + 1], F[t + 1] @ P[t]).T
        ms[t] = m[t] + G @ _diff(ms[t + 1], mp[t + 1])
        Ps[t] = P[t] + G @ (Ps[t + 1] - Pp[t + 1]) @ G.T
        C = Ps[t + 1] @ G.T                                # cov(z_{t+1}, z_t) given everything
        # z_{t+1} - f(z_t), f linear around the filtered state
        w = _diff(ms[t + 1], mp[t + 1] + F[t + 1] @ (ms[t] - m[t]))
        V = Ps[t + 1] - C @ F[t + 1].T - F[t + 1] @ C.T + F[t + 1] @ Ps[t] @ F[t + 1].T
        qq += w ** 2 + np.diag(V)
    rr = (_diff(Y, ms) ** 2 + np.diagonal(Ps, axis1=1, axis2=2)).mean(0)
    return ms, m, np.maximum(np.sqrt(np.maximum(qq / (n - 1), 0)), QMIN), np.maximum(np.sqrt(rr), RMIN)


def smooth(S, U, model, residual=None, q=None, r=None, iters=4):
    """S (n, 10) observed states, U (n, 2) commands applied during them, model(states, cmds) -> next states (car model),
    residual(states, cmds) -> (n, 10-dim offsets of the predicted states 0 .. n-1) or None.
    Returns smoothed states (n, 10), filtered states, q, r (std, to start the next call from)."""
    Y = np.asarray(S, float)[:, IX]
    Y[:, 3] = np.unwrap(Y[:, 3])
    q, r = Q0.copy() if q is None else q, R0.copy() if r is None else r
    off = np.zeros_like(Y) if residual is None else residual(np.asarray(S, np.float32), U)[:, IX]
    for k in range(iters):
        ms, m, q, r = _pass(Y, U, model, off, q, r)
        if residual is not None:
            off = residual(full(ms), U)[:, IX]
    return full(ms), full(m), q, r
