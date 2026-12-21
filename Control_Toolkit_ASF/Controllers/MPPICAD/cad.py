"""CAD (Convex Attention Dynamics) residual over the Pacejka model of MPPI, trained live on the car's observed
transitions (no multi-step training). Inference runs in C (c/cad.h) inside the MPPI rollouts; this
file holds the torch reference model and the trainer.

Model (the best one-step setting of the thesis experiments, cad_residual_2026-12-18: last 3 states, embedding
dimension 20, encoder hidden 32, temperature 1, AdamW lr 3e-4 / weight decay 1e-4, leave-one-out NLL with the two
temporal neighbours excluded, early stopping on 20 % held-out transitions):
  input   x = [r, v_x, v_y, delta, steer, accel] of the states t-2, t-1, t, the commands applied during those steps
  target  y = observed state t+1 minus the Pacejka step from the observed state t:
              [yaw rate, v_x, heading (wrapped), body-frame dx, dy]
  memory  the stored transitions; prediction = kernel-weighted mean of their residuals (Gaussian CAD, models.CAD)
"""
from __future__ import annotations

import atexit
import threading
import time

import numpy as np
import torch

NIN, NOUT = 18, 5


class Norm:
    def __init__(self, X, Y):
        self.xm, self.xs = X.mean(0), X.std(0) + 1e-8
        self.ym, self.ys = Y.mean(0), Y.std(0) + 1e-8


class CADModel:
    """models.CAD of the thesis experiments (one-step Gaussian), with an optional warm start."""

    def __init__(self, dim=20, hidden=32, temp=1.0, lr=3e-4, wd=1e-4, exclude=2, seed=0, device="cpu"):
        self.d, self.h, self.T, self.lr, self.wd, self.ex, self.seed = dim, hidden, temp, lr, wd, exclude, seed
        self.dev = torch.device(device)
        self.enc = None

    def _t(self, a):
        return torch.as_tensor(np.asarray(a), dtype=torch.float32, device=self.dev)

    def _density(self, k, mask=None):
        kern = torch.exp(-torch.cdist(k, k) / self.T)
        if mask is not None:
            kern = kern * mask
        return kern.sum(-1).clamp_min(1.0)

    def _weights(self, q, k, dens, mask=None, exact=False):
        dist = torch.cdist(q, k, compute_mode="donot_use_mm_for_euclid_dist") if exact else torch.cdist(q, k)
        kern = torch.exp(-dist / self.T)
        if mask is not None:
            kern = kern * mask
        n_soft = kern.sum(-1)
        w = kern / dens[None, :]
        w = w / w.sum(-1, keepdim=True).clamp_min(1e-12)
        return w, n_soft

    @staticmethod
    def _gauss(w, n_soft, V):
        mu = w @ V
        var = w @ (V ** 2) - mu ** 2
        var = var.clamp_min(0) * (1.0 + 1.0 / n_soft.clamp_min(1.0))[:, None] + 1e-4
        return mu, var

    def fit(self, X, Y, t_index, steps=40000, patience=80, stop=None):
        """X (N, 18), Y (N, 5), t_index (N,) control-step index of each transition. Encoder by leave-one-out NLL
        on 80 % of the transitions, early stopping on the NLL of the other 20 % (checked every 50 steps); keeps
        the current encoder as the start (warm start) if it exists. Afterwards the memory holds all transitions."""
        torch.manual_seed(self.seed)
        self.n = Norm(X, Y)
        Xn_all, V_all = self._t((X - self.n.xm) / self.n.xs), self._t((Y - self.n.ym) / self.n.ys)
        N = len(Xn_all)
        if self.enc is None:
            self.enc = torch.nn.Sequential(torch.nn.Linear(X.shape[1], self.h), torch.nn.ReLU(),
                                           torch.nn.Linear(self.h, self.d)).to(self.dev)
        ti_all = self._t(t_index)
        g = torch.Generator().manual_seed(self.seed)
        perm = torch.randperm(N, generator=g).to(self.dev)
        nv = max(int(0.2 * N), 4)
        va, fi = perm[:nv], perm[nv:]
        Xn, V, ti = Xn_all[fi], V_all[fi], ti_all[fi]
        loo = ((ti[:, None] - ti[None, :]).abs() > self.ex).float()
        vmask = ((ti_all[va][:, None] - ti[None, :]).abs() > self.ex).float()
        opt = torch.optim.AdamW(self.enc.parameters(), lr=self.lr, weight_decay=self.wd)
        best, best_sd, bad, it = float("inf"), {k: t.clone() for k, t in self.enc.state_dict().items()}, 0, 0
        for it in range(steps + 1):
            if it % 50 == 0:
                with torch.no_grad():
                    K = self.enc(Xn)
                    dens = self._density(K, loo)
                    w, ns = self._weights(self.enc(Xn_all[va]), K, dens, vmask)
                    mu, var = self._gauss(w, ns, V)
                    v = (0.5 * (((V_all[va] - mu) ** 2) / var + torch.log(var)).sum(-1).mean()).item()
                if v < best - 1e-4:
                    best, best_sd, bad = v, {k: t.clone() for k, t in self.enc.state_dict().items()}, 0
                else:
                    bad += 1
                    if bad > patience:
                        break
                if stop is not None and stop():
                    break
            if it == steps:
                break
            K = self.enc(Xn)
            dens = self._density(K, loo)
            w, ns = self._weights(K, K, dens, loo)
            mu, var = self._gauss(w, ns, V)
            nll = 0.5 * (((V - mu) ** 2) / var + torch.log(var)).sum(-1).mean()
            opt.zero_grad()
            nll.backward()
            opt.step()
        self.enc.load_state_dict(best_sd)
        self.best_val, self.steps_run = best, it
        self.set_memory(X, Y)
        return self

    @torch.no_grad()
    def set_memory(self, X, Y):
        """memory = these transitions (encoded with the current encoder and normalization)"""
        self.V = self._t((Y - self.n.ym) / self.n.ys)
        self.K = self.enc(self._t((X - self.n.xm) / self.n.xs))
        self.dens = self._density_exact(self.K)

    def _density_exact(self, K):
        return torch.exp(-torch.cdist(K, K, compute_mode="donot_use_mm_for_euclid_dist") / self.T).sum(-1).clamp_min(1.0)

    @torch.no_grad()
    def predict(self, X):
        """Reference of the C inference: corrections (N, 5) in physical units (mean of the Gaussian CAD)."""
        q = self.enc(self._t((X - self.n.xm) / self.n.xs))
        w, _ = self._weights(q, self.K, self.dens, exact=True)
        return (w @ self.V).cpu().numpy() * self.n.ys + self.n.ym

    def export(self):
        """arrays for mppi_cad_publish"""
        f = lambda t: np.ascontiguousarray(t.detach().cpu().numpy(), dtype=np.float32)   # noqa: E731
        l1, l2 = self.enc[0], self.enc[2]
        return dict(M=len(self.K), d=self.d, h=self.h, T=float(self.T), W1=f(l1.weight), b1=f(l1.bias), W2=f(l2.weight),
                    b2=f(l2.bias), xm=np.float32(self.n.xm), xs=np.float32(self.n.xs), ym=np.float32(self.n.ym),
                    ys=np.float32(self.n.ys), K=f(self.K), V=f(self.V), dens=f(self.dens))


def residual_target(s_next, s_pred, th0):
    """observed next state minus the Pacejka prediction: yaw rate, v_x, heading (wrapped), body-frame dx, dy"""
    e_th = np.angle(np.exp(1j * (s_next[3] - s_pred[3])))
    ex, ey = s_next[6] - s_pred[6], s_next[7] - s_pred[7]
    c, s = np.cos(th0), np.sin(th0)
    return np.array([s_next[0] - s_pred[0], s_next[1] - s_pred[1], e_th, c * ex + s * ey, -s * ex + c * ey], np.float32)


def feature_row(states, cmds):
    """states (3, 10) t-2, t-1, t and the commands applied during them (3, 2) -> (18,)"""
    return np.concatenate([np.r_[s[[0, 1, 2, 9]], u] for s, u in zip(states, cmds)]).astype(np.float32)


class LiveTrainer:
    """Collects transitions and refits the CAD encoder in a background thread; every finished fit is published."""

    def __init__(self, publish, memory=1000, min_transitions=150, refit_every=100, steps=2000, patience=20,
                 threads=2, device="cpu", train_set=800, **model_kw):
        self.publish, self.memory, self.min_n, self.every = publish, memory, min_transitions, refit_every
        self.train_set = train_set        # the encoder is fitted on the most recent train_set transitions (cost ~ n^2)
        self.steps, self.patience = steps, patience
        self.model = CADModel(device=device, **model_kw)
        self.X, self.Y, self.T = [], [], []
        self.lock = threading.Lock()
        self.new = 0
        self.fits = 0
        self.last = {}
        self._stop = False
        self.threads = threads
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        atexit.register(self.close)                     # end a running fit before the interpreter exits

    def add(self, x, y, t):
        with self.lock:
            self.X.append(x), self.Y.append(y), self.T.append(t)
            self.new += 1

    def _run(self):
        torch.set_num_threads(self.threads)
        while not self._stop:
            with self.lock:
                ready = len(self.X) >= self.min_n and (self.fits == 0 or self.new >= self.every)
                if ready:
                    X = np.array(self.X[-self.memory:]); Y = np.array(self.Y[-self.memory:]); T = np.array(self.T[-self.memory:])
                    self.new = 0
            if not ready:
                time.sleep(0.05)
                continue
            t0 = time.time()
            n = self.train_set
            self.model.fit(X[-n:], Y[-n:], T[-n:], steps=self.steps, patience=self.patience, stop=lambda: self._stop)
            self.model.set_memory(X, Y)                    # the rollouts retrieve from all stored transitions
            self.last = dict(n=len(X), fitted_on=min(len(X), n), val_nll=round(self.model.best_val, 3),
                             steps=self.model.steps_run, secs=round(time.time() - t0, 1))
            self.publish(self.model.export())
            self.fits += 1
            print(f"[CAD] fit {self.fits}: memory {len(X)}, fitted on {min(len(X), n)}, held-out NLL {self.model.best_val:.3f}, "
                  f"{self.model.steps_run} steps, {time.time() - t0:.1f} s", flush=True)

    def close(self):
        """stop the trainer; waits for a running fit to end (it checks every 50 steps)"""
        self._stop = True
        if self.thread.is_alive() and threading.current_thread() is not self.thread:
            self.thread.join(timeout=30)
