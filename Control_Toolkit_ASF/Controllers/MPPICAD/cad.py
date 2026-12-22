"""CAD (Convex Attention Dynamics) residual over the Pacejka model of MPPI, trained live on the car's observed
transitions (no multi-step training). Inference runs in C (c/cad.h) inside the MPPI rollouts; this
file holds the torch reference model and the trainer.

Model: networks.LLD with the config of utilities/Settings.py (CADModel below; T 0.1, overlap-excluded density,
Student-t, the training rule of the LLD learner), on the residual of the Pacejka model instead of g:
  input   x = [r, v_x, v_y, delta, steer, accel] of the states t-2, t-1, t, the commands applied during those steps
  target  y = observed state t+1 minus the Pacejka step from the observed state t:
              [yaw rate, v_x, heading (wrapped), body-frame dx, dy]
  memory  the stored transitions; the rollouts use the mean of the LLD distribution (key-weighted mean)
"""
from __future__ import annotations

import atexit
import threading
import time

import numpy as np
import torch

from TrainingLite.hwm.models import networks as N

NIN, NOUT = 18, 5


class Norm:
    def __init__(self, X, Y):
        self.xm, self.xs = X.mean(0), X.std(0) + 1e-8
        self.ym, self.ys = Y.mean(0), Y.std(0) + 1e-8


class _Ops(torch.nn.Module):
    """networks.LLD's own methods (key weights, neighbour Gaussian, Cholesky, memory logits), bound to an object
    that carries only what they read."""

    def __init__(self, p, T):
        super().__init__()
        self.prediction_dim = p
        self.attention_temperature = T

    key_weights = staticmethod(N.LLD._key_weights)
    gauss = N.LLD._shared_neighbor_gaussian
    _scaled_cholesky = N.LLD._scaled_cholesky
    logits = N.LLD._memory_logits


class CADModel:
    """networks.LLD with the Settings config (as benchmark_results/cad_residual_2026-12-18/lldcad.py), g = 0:
    HWM_LLD_ATTENTION_TEMPERATURE 0.1; key density = 1 + kernel sum over keys more than S = HWM_SUPER_STATE_SIZE
    rows away, no gradient (HWM_MEMORY_BANK_EXCLUDE_OVERLAP); key weights / weighted covariance / Student-t
    (nu = max(5, n_soft - d), n_soft detached) or Gaussian x (1 + 1/n) are the functions of networks.py itself;
    training: random batches of HWM_LLD_BATCH_SIZE 32 queries, Adam lr 3e-4, gradient clip 1.0, retrieval rule
    with HWM_LLD_TRAIN_FUTURE_MARGIN 25; encoder Linear-ReLU-Linear (d 20, hidden 32: the thesis sweep).
    Live additions: warm start from the previous fit, early stopping on the NLL of 20 % held-out queries."""

    def __init__(self, dim=20, hidden=32, temp=0.1, S=3, margin=25, lr=3e-4, batch=32, clip=1.0, min_dof=5.0,
                 student_t=True, eval_every=100, seed=0, device="cpu"):
        self.d, self.h, self.T, self.S, self.margin = dim, hidden, temp, S, margin
        self.lr, self.batch, self.clip, self.min_dof, self.student_t = lr, batch, clip, min_dof, student_t
        self.eval_every, self.seed = eval_every, seed
        self.dev = torch.device(device)
        self.enc = None

    def _t(self, a):
        return torch.as_tensor(np.asarray(a), dtype=torch.float32, device=self.dev)

    def _valid(self, tq, tk):
        """networks retrieval rule for training queries at rows tq against keys at rows tk"""
        S = self.S
        older = tk[None, :] + 1 < (tq[:, None] - (S - 1))
        later = (tk[None, :] - (S - 1)) >= (tq[:, None] + 2 + self.margin)
        return older | later

    def _density(self, K, tk):
        """memory_manager._bank_recompute_density with HWM_MEMORY_BANK_EXCLUDE_OVERLAP (no gradient)"""
        with torch.no_grad():
            kern = torch.exp(-torch.cdist(K, K, compute_mode="donot_use_mm_for_euclid_dist") / self.T)
            kern = kern.masked_fill((tk[:, None] - tk[None, :]).abs() <= self.S, 0.0)
            return 1.0 + kern.sum(1)

    def _dist(self, q, K, V, dens, valid):
        w, n_soft, _ = self.ops.key_weights(self.ops.logits(q, K, valid), dens)
        if not self.student_t:
            mu, factor = self.ops.gauss(V, w, torch.sqrt(1.0 + 1.0 / n_soft.clamp_min(1.0)))
            return torch.distributions.MultivariateNormal(loc=mu, scale_tril=factor)
        mu, factor = self.ops.gauss(V, w, n_soft.new_ones(len(q)))
        df = torch.clamp(n_soft.detach() - float(V.shape[1]), min=self.min_dof)
        return N.MultivariateStudentT(loc=mu, scale_tril=factor, df=df)

    def fit(self, X, Y, t_index, steps=2000, patience=5, stop=None):
        """X (N, 18), Y (N, 5), t_index (N,) control-step index. Warm start from the current encoder if any."""
        torch.manual_seed(self.seed)
        self.n = Norm(X, Y)
        Xa, Va = self._t((X - self.n.xm) / self.n.xs), self._t((Y - self.n.ym) / self.n.ys)
        ta = torch.as_tensor(np.asarray(t_index), device=self.dev)
        self.ops = _Ops(Y.shape[1], self.T).to(self.dev)
        if self.enc is None:
            self.enc = torch.nn.Sequential(torch.nn.Linear(X.shape[1], self.h), torch.nn.ReLU(),
                                           torch.nn.Linear(self.h, self.d)).to(self.dev)
        g = torch.Generator().manual_seed(self.seed)
        perm = torch.randperm(len(Xa), generator=g).to(self.dev)
        nv = max(int(0.2 * len(Xa)), 4)
        va, fi = perm[:nv], perm[nv:]
        Xm, Vm, tm = Xa[fi], Va[fi], ta[fi]
        vvalid = self._valid(ta[va], tm)
        opt = torch.optim.Adam(self.enc.parameters(), lr=self.lr)
        gen = torch.Generator(device=self.dev).manual_seed(self.seed)
        best, best_sd, bad, it = float("inf"), {k: x.clone() for k, x in self.enc.state_dict().items()}, 0, 0
        for it in range(steps + 1):
            if it % self.eval_every == 0:
                with torch.no_grad():
                    K = self.enc(Xm)
                    v = float(-self._dist(self.enc(Xa[va]), K, Vm, self._density(K, tm), vvalid).log_prob(Va[va]).mean())
                if v < best - 1e-4:
                    best, best_sd, bad = v, {k: x.clone() for k, x in self.enc.state_dict().items()}, 0
                else:
                    bad += 1
                    if bad > patience:
                        break
                if stop is not None and stop():
                    break
            if it == steps:
                break
            b = torch.randint(len(Xm), (self.batch,), generator=gen, device=self.dev)
            K = self.enc(Xm)
            loss = -self._dist(self.enc(Xm[b]), K, Vm, self._density(K, tm), self._valid(tm[b], tm)).log_prob(Vm[b]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.enc.parameters(), self.clip)
            opt.step()
        self.enc.load_state_dict(best_sd)
        self.best_val, self.steps_run = best, it
        self.set_memory(X, Y, t_index)
        return self

    @torch.no_grad()
    def set_memory(self, X, Y, t_index):
        """memory = these transitions (encoded with the current encoder and normalization)"""
        self.V = self._t((Y - self.n.ym) / self.n.ys)
        self.K = self.enc(self._t((X - self.n.xm) / self.n.xs))
        self.dens = self._density(self.K, torch.as_tensor(np.asarray(t_index), device=self.dev))

    @torch.no_grad()
    def predict(self, X):
        """Reference of the C inference: the mean (loc) of networks.LLD's distribution, physical units."""
        q = self.enc(self._t((X - self.n.xm) / self.n.xs))
        logits = -torch.cdist(q, self.K, compute_mode="donot_use_mm_for_euclid_dist") / self.T
        w, n_soft, _ = self.ops.key_weights(logits, self.dens)
        mu, _ = self.ops.gauss(self.V, w, n_soft.new_ones(len(q)))
        return mu.cpu().numpy() * self.n.ys + self.n.ym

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
            self.model.set_memory(X, Y, T)                 # the rollouts retrieve from all stored transitions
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
