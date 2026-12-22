"""Learns the error of mppi-cpp's car model while driving: a small MLP, trained in a background thread and sent to the C++
rollouts (cpp/mppi_core/residual.hpp) after every fit. See "Learned residual" in README.md.

  input   [yaw rate, v_x, v_y, steering angle, steering command, acceleration command] of the last 3 control steps
  target  observed next state minus the car model's step from the observed state:
          [yaw rate, v_x, heading, dx, dy (frame of the car before the step), v_y]
"""
from __future__ import annotations

import atexit
import os
import threading
import time

import numpy as np
import torch

from Control_Toolkit_ASF.Controllers.MPPICpp.residual_smoother import smooth

FEATURES = [0, 1, 2, 9]              # yaw rate, v_x, v_y, steering angle of the 10-dim state
NIN, NH, NOUT = 18, 64, 6            # as in residual.hpp
MIN_SPEED = 0.5                      # [m/s] slower transitions are not used (residual.hpp fades the correction out there)
MAX_POSITION_RESIDUAL = 0.5          # [m] transitions with a larger one-step error are glitches
MIN_TRANSITIONS = 150                # first fit (6 s of driving)
REFIT_EVERY = 100                    # new transitions between fits (4 s)
OVERLAP = 25                         # control steps before and after a transition that its smoothing uses


def feature_rows(S, U):
    """states (n, 10), controls (n, 2) -> (n - 2, 18): the inputs for the steps 2 .. n-1"""
    f = np.concatenate([S[:, FEATURES], U], 1).astype(np.float32)
    return np.concatenate([f[:-2], f[1:-1], f[2:]], 1)


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


class MLP:
    """18 -> 64 -> 64 -> 6 (ReLU) on normalized data: minibatch AdamW on the Huber loss, learning rate decaying to 0
    (cosine), keeping the weights that are best on 20 % held-out blocks of 10 consecutive transitions (neighbours are
    nearly equal). Every fit starts from the last one. Predictions are clipped to the range of the residuals seen.

    Uncertainty: Bayesian linear regression on the last layer. For phi = (second hidden layer, 1) the variance of a
    prediction is proportional to phi^T (Phi^T Phi + I)^-1 phi, Phi: the rows phi of the training data, so it is large
    where little data activated the same features. Scaled so that its square root is 1 at the 90 % quantile of the data."""

    def __init__(self, lr=2e-3, weight_decay=1e-4, batch=512, steps=5000, seed=0):
        self.lr, self.wd, self.batch, self.steps, self.seed = lr, weight_decay, batch, steps, seed
        self.net, self.norm, self.R = None, None, None

    def _renormalize(self, new):
        """new normalization, same function"""
        t = lambda a: torch.as_tensor(a, dtype=torch.float32)   # noqa: E731
        old, l1, l3 = self.norm, self.net[0], self.net[4]
        with torch.no_grad():
            l1.bias += l1.weight @ t((new["xm"] - old["xm"]) / old["xs"])
            l1.weight *= t(new["xs"] / old["xs"])
            l3.weight *= t(old["ys"] / new["ys"])[:, None]
            l3.bias.copy_((l3.bias * t(old["ys"]) + t(old["ym"] - new["ym"])) / t(new["ys"]))

    @staticmethod
    def _new_net():
        L = torch.nn.Linear
        return torch.nn.Sequential(L(NIN, NH), torch.nn.ReLU(), L(NH, NH), torch.nn.ReLU(), L(NH, NOUT))

    def fit(self, X, Y, stop=lambda: False):
        """returns the held-out loss"""
        torch.manual_seed(self.seed)
        norm = dict(xm=X.mean(0), xs=X.std(0) + 1e-6, ym=Y.mean(0), ys=Y.std(0) + 1e-8)
        if self.net is None:
            self.net = self._new_net()
        else:
            self._renormalize(norm)
        X = torch.as_tensor((X - norm["xm"]) / norm["xs"], dtype=torch.float32)
        Y = torch.as_tensor((Y - norm["ym"]) / norm["ys"], dtype=torch.float32)
        norm["lo"], norm["hi"] = Y.min(0).values.numpy(), Y.max(0).values.numpy()
        self.norm = norm
        block = np.arange(len(X)) // 10
        n = block[-1] + 1
        held = torch.as_tensor(np.isin(block, np.random.default_rng(self.seed).permutation(n)[:max(1, n // 5)]))
        Xf, Yf, Xv, Yv = X[~held], Y[~held], X[held], Y[held]
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        loss = torch.nn.functional.smooth_l1_loss
        best, best_weights = float("inf"), None
        for it in range(self.steps + 1):
            if it % 50 == 0:
                with torch.no_grad():
                    v = loss(self.net(Xv), Yv).item()
                if best_weights is None or v < best:
                    best, best_weights = v, {k: t.clone() for k, t in self.net.state_dict().items()}
                if stop() or it == self.steps:
                    break
            opt.param_groups[0]["lr"] = self.lr * 0.5 * (1 + np.cos(np.pi * it / self.steps))
            i = torch.randint(len(Xf), (min(self.batch, len(Xf)),))
            opt.zero_grad()
            loss(self.net(Xf[i]), Yf[i]).backward()
            opt.step()
        self.net.load_state_dict(best_weights)
        self.fit_uncertainty(X)
        return best

    @torch.no_grad()
    def _phi(self, X):
        """normalized inputs -> last layer features"""
        h = self.net[:4](X).double()
        return torch.cat([h, torch.ones(len(h), 1, dtype=torch.double)], 1)

    def fit_uncertainty(self, X):
        """X: normalized inputs of the training data. uncertainty = |R phi|"""
        P = self._phi(X)
        L = torch.linalg.cholesky(P.T @ P + torch.eye(NH + 1, dtype=torch.double))
        R = torch.linalg.solve_triangular(L, torch.eye(NH + 1, dtype=torch.double), upper=False)
        self.R = (R / torch.quantile((P @ R.T).norm(dim=1), 0.9)).numpy()

    def uncertainty(self, X):
        x = torch.as_tensor((X - self.norm["xm"]) / self.norm["xs"], dtype=torch.float32)
        return np.linalg.norm(self._phi(x).numpy() @ self.R.T, axis=1)

    @torch.no_grad()
    def predict(self, X):
        n = self.norm
        y = self.net(torch.as_tensor((X - n["xm"]) / n["xs"], dtype=torch.float32)).numpy()
        return np.clip(y, n["lo"], n["hi"]) * n["ys"] + n["ym"]

    def arrays(self):
        """arguments of Planner.set_residual"""
        w = dict(zip(("A1", "a1", "A2", "a2", "A3", "a3"), (t.detach().numpy() for t in self.net.state_dict().values())))
        return {k: np.array(v, dtype=np.float32, order="C") for k, v in {**w, **self.norm, "R": self.R}.items()}


class ResidualLearner:
    def __init__(self, publish, model_steps, nominal, smoothing=False, memory=20000, save_file=None, load_file=None, threads=1, learn=True):
        """publish(arrays): called with MLP.arrays() after every fit, in the trainer thread.
        model_steps(states, controls) -> next states of the car model alone.
        nominal: numbers that identify that car model; a saved residual only fits the model it was trained over.
        learn: False drives with the network of load_file as it is: nothing is recorded, trained or saved."""
        if not learn and not load_file:
            raise ValueError("MPPI_CPP_RESIDUAL_LEARN = False needs MPPI_CPP_RESIDUAL_LOAD_FILE")
        self.learn = learn
        if not learn:
            save_file = None
        if save_file and os.path.exists(save_file) and not (load_file and os.path.exists(load_file)
                                                            and os.path.samefile(save_file, load_file)):
            raise FileExistsError(f"MPPI_CPP_RESIDUAL_SAVE_FILE {save_file} exists and would be overwritten: load it too "
                                  "(MPPI_CPP_RESIDUAL_LOAD_FILE) to continue it, or choose another name")
        self.publish, self.model_steps, self.nominal = publish, model_steps, np.asarray(nominal, np.float32)
        self.smoothing, self.save_file, self.threads = smoothing, save_file, threads
        self.model, self.fits = MLP(), 0
        self.memory = int(memory)                      # most recent transitions a fit uses
        self.log = []                                  # (step index, observed state, applied control), not yet used
        self.X, self.Y = np.zeros((0, NIN), np.float32), np.zeros((0, NOUT), np.float32)
        self.used = -1                                 # step index up to which the log is in X, Y
        self.k, self.new, self.noise = 0, 0, None      # noise: std of process and measurement (smoother), from the last fit
        self.lock = threading.Lock()
        self._stop = False
        if load_file:
            self._load(load_file)
        self.thread = threading.Thread(target=self._run, daemon=True)
        if learn:
            self.thread.start()
        atexit.register(self.close)

    def observe(self, state, control):
        """once per control step: observed state and the control applied from now until the next step"""
        if not self.learn:
            return
        with self.lock:
            self.log.append((self.k, np.array(state, np.float32), np.array(control, np.float32)))
            self.new += abs(state[1]) >= MIN_SPEED
        self.k += 1

    def reset(self):
        """a new episode: the next state does not follow from the last one"""
        self.k += 10

    def close(self):
        self._stop = True
        if self.thread.is_alive() and threading.current_thread() is not self.thread:
            self.thread.join(timeout=30)

    # ---------------------------------------------------------------------------------------- trainer thread
    def _offsets(self, S, U):
        """the residual as offsets of the predicted states 0 .. n-1 (for the smoother)"""
        o = np.zeros((len(S), 10), np.float32)
        s = S[2:-1]
        y = self.model.predict(feature_rows(S, U)[:-1]) * np.clip((np.abs(s[:, 1:2]) - 0.5) / 0.5, 0, 1)
        c, sn = np.cos(s[:, 3]), np.sin(s[:, 3])
        o[3:, 0], o[3:, 1], o[3:, 2], o[3:, 3] = y[:, 0], y[:, 1], y[:, 5], y[:, 2]
        o[3:, 6], o[3:, 7] = c * y[:, 3] - sn * y[:, 4], sn * y[:, 3] + c * y[:, 4]
        return o

    def _add_transitions(self, log):
        """log -> X, Y: the transitions not used yet, except the last ones, which wait for the measurements after them"""
        k, S, U = (np.array(a) for a in zip(*log))
        noise, first, last = [], self.fits == 0, k[-1] - (OVERLAP if self.smoothing else 0)
        for seg in np.split(np.arange(len(k)), np.where(np.diff(k) != 1)[0] + 1):     # one stretch per episode
            if len(seg) < 20:
                continue
            s, u = S[seg], U[seg]
            if self.smoothing:
                s, _, q, r = smooth(s, u, self.model_steps, None if first else self._offsets, *(self.noise or (None, None)),
                                    iters=6 if first else 2)
                noise.append((len(seg), q, r))
            a, b = s[2:-1], s[3:]
            p = self.model_steps(a, u[2:-1])
            c, sn = np.cos(a[:, 3]), np.sin(a[:, 3])
            ex, ey = b[:, 6] - p[:, 6], b[:, 7] - p[:, 7]
            y = np.stack([b[:, 0] - p[:, 0], b[:, 1] - p[:, 1], wrap(b[:, 3] - p[:, 3]), c * ex + sn * ey, -sn * ex + c * ey,
                          b[:, 2] - p[:, 2]], 1)
            ok = (np.minimum(np.abs(a[:, 1]), np.abs(b[:, 1])) >= MIN_SPEED) & (np.hypot(ex, ey) <= MAX_POSITION_RESIDUAL)
            ok &= (k[seg][3:] > self.used) & (k[seg][3:] <= last)
            self.X = np.concatenate([self.X, feature_rows(s, u)[:-1][ok]])[-self.memory:].astype(np.float32)
            self.Y = np.concatenate([self.Y, y[ok]])[-self.memory:].astype(np.float32)
        self.used = last
        if noise:
            w = [n[0] for n in noise]
            self.noise = tuple(np.average([n[j] for n in noise], axis=0, weights=w) for j in (1, 2))

    def _run(self):
        torch.set_num_threads(self.threads)
        while not self._stop:
            with self.lock:
                ready = self.new >= (MIN_TRANSITIONS if self.fits == 0 else REFIT_EVERY)
                if ready:
                    self.new = 0
                    log = list(self.log)
            if not ready:
                time.sleep(0.02)
                continue
            t0 = time.time()
            self._add_transitions(log)
            with self.lock:                            # keep the overlap for the next call
                self.log = [e for e in self.log if e[0] > self.used - OVERLAP]
            if len(self.X) < 100:                      # only short stretches so far
                continue
            loss = self.model.fit(self.X, self.Y, stop=lambda: self._stop)
            if self._stop:
                return
            self.publish(self.model.arrays())
            self.fits += 1
            print(f"[residual] fit {self.fits}: {len(self.X)} transitions, held-out loss {loss:.3f}, {time.time() - t0:.1f} s", flush=True)
            if self.save_file:
                try:
                    self._save()
                except OSError as e:                   # full disk, ...: keep driving and learning
                    print(f"[residual] NOT saved: {e}", flush=True)

    # ---------------------------------------------------------------------------------------- file
    def _save(self):
        t = lambda a: torch.as_tensor(np.array(a))     # noqa: E731
        path = os.path.abspath(self.save_file)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(dict(nominal=t(self.nominal), fits=self.fits, net=self.model.net.state_dict(),
                        norm={n: t(v) for n, v in self.model.norm.items()}, X=t(self.X), Y=t(self.Y),
                        noise=None if self.noise is None else [t(v) for v in self.noise]), path + ".tmp")
        os.replace(path + ".tmp", path)                # never a half-written file

    def _load(self, path):
        d = torch.load(path, map_location="cpu", weights_only=True)
        old = d["nominal"].numpy()
        if old.shape != self.nominal.shape or not np.allclose(old, self.nominal):
            raise ValueError(f"{path} was trained over another car model (CONTROLLER_CAR_PARAMETER_FILE, friction, control "
                             "delay or time step)")
        self.model.net = MLP._new_net()
        self.model.net.load_state_dict(d["net"])
        self.model.norm = {n: v.numpy() for n, v in d["norm"].items()}
        self.fits, self.noise = int(d["fits"]), None if d["noise"] is None else tuple(v.numpy() for v in d["noise"])
        self.X, self.Y = d["X"].numpy()[-self.memory:], d["Y"].numpy()[-self.memory:]
        n = self.model.norm
        self.model.fit_uncertainty(torch.as_tensor((self.X - n["xm"]) / n["xs"], dtype=torch.float32))
        self.publish(self.model.arrays())
        print(f"[residual] loaded {path}: {self.fits} fits, {len(self.X)} transitions", flush=True)
