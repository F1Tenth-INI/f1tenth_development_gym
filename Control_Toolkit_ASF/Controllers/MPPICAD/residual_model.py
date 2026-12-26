"""Residual of the Pacejka model (torch): CAD or MLP, with the network that corrects the start state. As in the thesis.

    next state = Pacejka step(state, command) + correction(last 3 states, last 3 applied commands)

State (10): yaw rate, v_x, v_y, heading, cos, sin, x, y, slip angle (not used), steering angle. Command: steering, acceleration as they
act on the car during the step (i.e. after the known delay).
Input of the networks (18): yaw rate, v_x, v_y, steering angle and both commands of the last three control steps, oldest first, normalized.
Correction (6): yaw rate, v_x, heading, x and y in the car frame, v_y.

CAD  An embedding network phi maps the input to 20 numbers. The memory holds past transitions: input and what Pacejka got wrong there
     (residual). Kernel k_j = exp(-|phi(x) - phi(x_j)| / T); every key is divided by its density d_j = 1 + sum of its kernel to the other
     keys (neighbours in time excluded), so that places visited often do not dominate. The correction is the mean of the stored residuals
     with weights k_j / d_j, normalized to one. 1 / sum_j k_j is the epistemic uncertainty.
MLP  Two hidden layers, the last layer starts at zero (= Pacejka alone).
Offset network  Predicts from the same input how far the measured start state is off (yaw rate, v_x, v_y, heading, x, y), in units of
     the measurement noise and bounded; the last three states are moved by it before a rollout.

C version for the MPPI rollouts: c/residual.h (compared in check.py).
"""
from __future__ import annotations

import os

import numpy as np
import torch

NIN, NOUT = 18, 6


def move(state, off):
    """state (B, 10) moved by off (B, 6): yaw rate, v_x, v_y, heading, x, y"""
    th = state[:, 3] + off[:, 3]
    return torch.cat([state[:, :3] + off[:, :3], th[:, None], torch.cos(th)[:, None], torch.sin(th)[:, None],
                      state[:, 6:8] + off[:, 4:], state[:, 8:]], 1)


def add_correction(nxt, state, corr):
    """nxt: the state after the Pacejka step from state; corr (B, 6), x and y in the car frame of state"""
    th0, th = state[:, 3], nxt[:, 3] + corr[:, 2]
    x = nxt[:, 6] + torch.cos(th0) * corr[:, 3] - torch.sin(th0) * corr[:, 4]
    y = nxt[:, 7] + torch.sin(th0) * corr[:, 3] + torch.cos(th0) * corr[:, 4]
    return torch.cat([nxt[:, :2] + corr[:, :2], nxt[:, 2:3] + corr[:, 5:6], th[:, None], torch.cos(th)[:, None],
                      torch.sin(th)[:, None], x[:, None], y[:, None], nxt[:, 8:]], 1)


def residual(nxt_measured, nxt_pacejka, state):
    """what the correction should have been (B, 6)"""
    d = nxt_measured - nxt_pacejka
    c, s = torch.cos(state[:, 3]), torch.sin(state[:, 3])
    return torch.stack([d[:, 0], d[:, 1], torch.atan2(torch.sin(d[:, 3]), torch.cos(d[:, 3])),
                        c * d[:, 6] + s * d[:, 7], -s * d[:, 6] + c * d[:, 7], d[:, 2]], 1)


class Pacejka:
    """The Pacejka model of the controller (c/mppi.c pacejka_lane, ODE:pacejka) in torch, differentiable: one control step."""

    def __init__(self, car_params, dt=0.04, substeps=2):
        self.p, self.n, self.h = [float(v) for v in car_params], int(substeps), dt / substeps

    def __call__(self, state, command, aux=None):
        for _ in range(self.n):
            state = self.substep(state, command)
        return state, aux

    def substep(self, S, u):
        (mu, lf, lr, h_cg, m, I_z, g, Bf, Cf, Df, Ef, Br, Cr, Dr, Er, servo, s_min, s_max, sv_min, sv_max, a_min, a_max, v_min, v_max,
         v_switch, sdl, c_rr, v_dead, curve, brake, accel, steer) = self.p
        dt, atan, sin, cos = self.h, torch.atan, torch.sin, torch.cos
        r, vx, vy, psi, x, y, delta = S[:, 0], S[:, 1], S[:, 2], S[:, 3], S[:, 6], S[:, 7], S[:, 9]
        zero = torch.zeros_like(r)
        diff = u[:, 0] * steer - delta
        rate = torch.where(diff.abs() > sdl, diff * servo, zero).clamp(sv_min, sv_max)
        rate = torch.where(((delta <= s_min) & (rate <= 0)) | ((delta >= s_max) & (rate >= 0)), zero, rate).clamp(sv_min, sv_max)
        t = torch.tanh(25.0 * u[:, 1])
        neg, pos = 0.5 * (1 - t), 0.5 * (1 + t)
        a = u[:, 1] * (neg * brake + pos * accel + torch.relu(1 - neg - pos))
        vel = torch.where(vx == 0, torch.full_like(vx, 1e-4), vx)
        limit = torch.where(vel > v_switch, a_max * v_switch / vel, torch.full_like(vx, a_max))
        a = torch.where(((vx < v_min) & (a < 0)) | ((vx > v_max) & (a > 0)), zero, a)
        a = torch.minimum(a.clamp(min=a_min), limit)
        mf = mu * g
        a = a.clamp(-mf, mf)
        ssign = vx / torch.sqrt(vx * vx + v_dead * v_dead)
        a = (a - c_rr * g * ssign).clamp(-mf, mf)
        vxs = vx.abs().clamp(min=1e-3)
        af = -atan((vy + r * lf) / vxs) + torch.sign(vx) * delta
        ar = -atan((vy - r * lr) / vxs)
        Fzf, Fzr = m * (-a * h_cg + g * lr) / (lr + lf), m * (a * h_cg + g * lf) / (lr + lf)
        bf, br = Bf * af, Br * ar
        Fyf = mu * Fzf * Df * sin(Cf * atan(bf - Ef * (bf - atan(bf))))
        Fyr = mu * Fzr * Dr * sin(Cr * atan(br - Er * (br - atan(br))))
        lat = torch.sqrt((1 - (a / mf) ** 2).clamp(min=1e-4))
        Fyf, Fyr = Fyf * lat, Fyr * lat
        a2 = (a - curve * torch.sqrt(Fyf * Fyf + Fyr * Fyr + 1e-12) / m * ssign).clamp(-mf, mf)
        n_vx = vx + dt * (a2 - Fyf * sin(delta) / m + vy * r)
        n_vy = vy + dt * ((Fyr + Fyf * cos(delta)) / m - vx * r)
        n_r = r + dt * (-lr * Fyr + lf * Fyf * cos(delta)) / I_z
        n_psi = psi + dt * r
        n_psi = torch.atan2(sin(n_psi), cos(n_psi))
        n_x = x + dt * (vx * cos(psi) - vy * sin(psi))
        n_y = y + dt * (vx * sin(psi) + vy * cos(psi))
        slip = atan(n_vy / torch.where(n_vx < 1e-3, torch.full_like(n_vx, 1e-3), n_vx))
        return torch.stack([n_r, n_vx, n_vy, n_psi, cos(n_psi), sin(n_psi), n_x, n_y, slip, (delta + dt * rate).clamp(s_min, s_max)], 1)


def _net(sizes):
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [torch.nn.Linear(a, b), torch.nn.ReLU()]
    return torch.nn.Sequential(*layers[:-1])


class ResidualModel(torch.nn.Module):
    def __init__(self, cfg, out_std, device="cpu"):
        """cfg: config/live_residual.yaml as a dict; out_std (6,): scale of the correction (std. of the first residuals)"""
        super().__init__()
        self.cfg, self.kind = cfg, cfg["model"]
        seed, off = int(cfg["training"]["seed"]), cfg["offset_network"]
        reg = lambda name, v: self.register_buffer(name, torch.as_tensor(np.asarray(v, np.float32)))   # noqa: E731
        reg("xm", cfg["data"]["input_mean"]), reg("xs", cfg["data"]["input_std"]), reg("ys", out_std)
        reg("noise", off["noise_levels"])
        torch.manual_seed(seed)
        if self.kind == "cad":
            c = cfg["cad"]
            self.net = _net([NIN, int(c["hidden"]), int(c["embedding"])])
            self.T, self.overlap = float(c["temperature"]), int(c["exclude_rows"])
        elif self.kind == "mlp":
            self.net = _net([NIN, *[int(h) for h in cfg["mlp"]["hidden"]], NOUT])
            torch.nn.init.zeros_(self.net[-1].weight), torch.nn.init.zeros_(self.net[-1].bias)
        else:
            raise ValueError(f"model: cad | mlp, not {self.kind!r}")
        self.offset = None
        if off["enabled"]:
            torch.manual_seed(seed + 1000)
            self.offset = _net([NIN, int(off["hidden"]), NOUT])
            torch.nn.init.zeros_(self.offset[-1].weight), torch.nn.init.zeros_(self.offset[-1].bias)
            self.max_offset = float(off["max_offset"])
        self.set_memory(torch.zeros(0, NIN), torch.zeros(0, NOUT), torch.zeros(0, dtype=torch.long))
        self.to(device)

    # --------------------------------------------------------------------------------------------- inputs
    def inputs(self, hist, cmds):
        """hist: the last three states [(B, 10)] x 3, cmds (B, 3, 2) the commands applied during their steps -> normalized (B, 18)"""
        x = torch.cat([v for j, h in enumerate(hist) for v in (h[:, :3], h[:, 9:10], cmds[:, j])], 1)
        return (x - self.xm) / self.xs

    # --------------------------------------------------------------------------------------------- memory of CAD
    def set_memory(self, X, V, t):
        """X normalized inputs (M, 18), V residuals / ys (M, 6), t control step of each transition (M,)"""
        dev = self.xm.device
        self.memX, self.memV, self.memt = X.to(dev), V.to(dev), t.to(dev)
        self._keys = None

    def keys(self):
        """embedded memory (with gradient) and the density of every key (without)"""
        K = self.net(self.memX)
        with torch.no_grad():
            k = torch.exp(-torch.cdist(K, K) / self.T)
            k = k * ((self.memt[:, None] - self.memt[None]).abs() > self.overlap)
            return K, 1.0 + k.sum(-1)

    @torch.no_grad()
    def choose_memory(self, X, t, old, new, size):
        """Which transitions to keep: old, new = index lists into X, t. While the memory is not full every transition enters; afterwards
        a new one enters only if its density is below that of the densest stored one, which it replaces."""
        if len(old) + len(new) <= size:
            return old + new
        r = old + new
        ix = torch.as_tensor(r, device=X.device)
        K, tt = self.net(X[ix]), t[ix]
        k = torch.exp(-torch.cdist(K, K) / self.T)
        k[(tt[:, None] - tt[None]).abs() <= self.overlap] = 0.0
        k = k.double().cpu().numpy()
        act, d = np.arange(len(old)), None
        for c in range(len(old), len(r)):
            if len(act) < size:
                act = np.append(act, c)
                continue
            if d is None:
                d = 1.0 + k[np.ix_(act, act)].sum(1)
            j = int(np.argmax(d))
            to_all = k[c, act].sum()
            if 1.0 + to_all < d[j]:
                without = 1.0 + to_all - k[c, act[j]]
                d = d - k[act, act[j]] + k[act, c]
                act[j], d[j] = c, without
        return [r[a] for a in act]

    # --------------------------------------------------------------------------------------------- prediction
    def correction(self, x, mask=None):
        """x: normalized inputs (B, 18) -> correction (B, 6) in physical units; mask (B, 2): memory of the control steps from .. to is hidden"""
        if self.kind == "mlp":
            return self.net(x) * self.ys
        return self.attend(x, mask)[0] * self.ys

    def attend(self, x, mask=None):
        """CAD: correction / ys (B, 6), kernel sum n (B,) (epistemic uncertainty = 1 / n)"""
        if not len(self.memX):
            return x.new_zeros(len(x), NOUT), x.new_zeros(len(x))
        K, dens = self._keys or self.keys()
        k = torch.exp(-torch.cdist(self.net(x), K) / self.T)
        if mask is not None:
            k = k * ((self.memt[None] < mask[:, :1]) | (self.memt[None] > mask[:, 1:]))
        w = k / dens
        w = w / w.sum(-1, keepdim=True).clamp_min(1e-12)
        c = self.memV.mean(0)
        return w @ (self.memV - c) + c, k.sum(-1)

    def corrected_start(self, hist, cmds):
        """the last three states moved by the offset network; returns (states, squared offset in noise levels (B,))"""
        if self.offset is None:
            return hist, hist[-1].new_zeros(len(hist[-1]))
        o = self.max_offset * torch.tanh(self.offset(self.inputs(hist, cmds)) / self.max_offset)
        d = o * self.noise
        c, s = torch.cos(hist[-1][:, 3]), torch.sin(hist[-1][:, 3])     # x, y offsets are in the car frame
        d = torch.cat([d[:, :4], (c * d[:, 4] - s * d[:, 5])[:, None], (s * d[:, 4] + c * d[:, 5])[:, None]], 1)
        return [move(h, d) for h in hist], (o ** 2).sum(-1)

    def rollout(self, pacejka, hist, cmds, steps, aux=None, mask=None):
        """hist: the last three states, cmds (B, 2 + steps, 2): commands from two steps before the start on.
        Returns the states 0 .. steps (B, steps + 1, 10) and the squared offsets."""
        hist, pen = self.corrected_start(hist, cmds[:, :3])
        self._keys = self.keys() if self.kind == "cad" and len(self.memX) else None
        out = [hist[-1]]
        for k in range(steps):
            corr = self.correction(self.inputs(hist, cmds[:, k:k + 3]), mask)
            nxt, aux = pacejka(hist[-1], cmds[:, k + 2], aux)
            hist = [hist[1], hist[2], add_correction(nxt, hist[-1], corr)]
            out.append(hist[-1])
        self._keys = None
        return torch.stack(out, 1), pen

    # --------------------------------------------------------------------------------------------- export to C, files
    @torch.no_grad()
    def export(self):
        """numpy arrays for c/residual.h"""
        a = lambda v: np.ascontiguousarray(v.detach().cpu().numpy(), dtype=np.float32)   # noqa: E731
        lin = [m for m in self.net if isinstance(m, torch.nn.Linear)]
        e = dict(kind=self.kind, xm=a(self.xm), xs=a(self.xs), ys=a(self.ys), sizes=[NIN] + [m.out_features for m in lin])
        for i, m in enumerate(lin):
            e[f"W{i}"], e[f"b{i}"] = a(m.weight), a(m.bias)
        if self.offset is not None:
            e.update(oW0=a(self.offset[0].weight), ob0=a(self.offset[0].bias), oW1=a(self.offset[2].weight), ob1=a(self.offset[2].bias),
                     noise=a(self.noise), max_offset=self.max_offset)
        if self.kind == "cad":
            K, dens = self.keys() if len(self.memX) else (self.memX[:, :0], self.memX[:, 0])
            e.update(T=self.T, K=a(K), V=a(self.memV), dens=a(dens))
        return e

    def save(self, path):
        torch.save(dict(cfg=self.cfg, state=self.state_dict(), memory=(self.memX.cpu(), self.memV.cpu(), self.memt.cpu())), path + ".tmp")
        os.replace(path + ".tmp", path)

    @staticmethod
    def load(path, device="cpu", cfg=None):
        d = torch.load(path, map_location="cpu", weights_only=True)
        m = ResidualModel(cfg or d["cfg"], d["state"]["ys"].numpy(), device)
        m.load_state_dict(d["state"])
        m.set_memory(*d["memory"])
        return m
