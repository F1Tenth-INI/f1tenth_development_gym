"""Live training of the residual (CAD or MLP) while the car drives: multi-step rollouts with a floating initial state, as in the thesis.

Learner       the model with its optimizer: one gradient step on a batch of rollouts, choice of CAD's memory
Recording     everything driven so far: states, commands, one-step residuals of Pacejka, possible rollout starts
LiveTrainer   add(k, state, command) after every control step; per second of driving the new transitions are added, `steps_per_s` gradient
              steps are made on random rollouts of everything driven so far, and the model is handed to publish(model.export()).
              Runs in a background thread on the car, inside remote.py on a training server, or step by step in replay.py.

The gradient step: the last three measured states are moved by the offset network (floating initial state: the measurement is noisy, so the
rollout may start somewhere else, at a cost), Pacejka + correction is rolled out for up to 1 s with the recorded commands, and the squared
error to the measured states at five points of the rollout is differentiated through the whole rollout.
"""
from __future__ import annotations

import atexit
import os
import queue
import threading
import time

import numpy as np
import torch
import yaml

from Control_Toolkit_ASF.Controllers.MPPICAD.residual_model import NOUT, Pacejka, ResidualModel, residual

CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config", "live_residual.yaml")
HISTORY = 3                              # transitions that must be valid before the start of a rollout (as in the thesis)


def observed(s):
    """yaw rate, v_x, heading, x, y, v_y of states (..., 10)"""
    return torch.cat([s[..., :2], s[..., 3:4], s[..., 6:8], s[..., 2:3]], -1)


def load_config(path=None):
    with open(path or CONFIG) as f:
        return yaml.safe_load(f)


class Learner:
    def __init__(self, cfg, out_std=None, device="cpu", model=None):
        t = cfg["training"]
        self.cfg, self.t = cfg, t
        self.model = model or ResidualModel(cfg, out_std, device)
        self.device = self.model.xm.device
        off = list(self.model.offset.parameters()) if self.model.offset is not None else []
        self.params = list(self.model.net.parameters()) + off
        self.opt = torch.optim.Adam([dict(params=list(self.model.net.parameters()), lr=float(t["learning_rate"]))]
                                    + ([dict(params=off, lr=float(cfg["offset_network"]["learning_rate"]))] if off else []))
        s = t["loss_scales"]
        self.scale = torch.tensor([s[k] for k in ("yaw_rate", "v_x", "heading", "x", "y", "v_y")], device=self.device)
        self.gen = torch.Generator().manual_seed(int(t["seed"]))
        self.steps = self.skipped = 0
        self.kept = []                                     # CAD: indices of the transitions in the memory

    def horizon(self):
        a, b = self.t["horizon"]
        return min(b, a + self.steps * (b - a) // int(self.t["horizon_growth_steps"]))

    def loss(self, batch, H):
        """squared error per rollout (B,), without the penalty of the offsets, and that penalty"""
        t = batch["t"]
        m = int(self.t["mask_rows"])
        mask = torch.stack([t - m, t + H + m], 1) if self.model.kind == "cad" else None
        traj, pen = self.model.rollout(batch["pacejka"], batch["hist"], batch["cmds"], H, batch.get("aux"), mask)
        L = 0.0
        for q in self.t["loss_points"]:
            k = max(1, int(round(q * H)))
            d = observed(traj[:, k]) - batch["target"][:, k]
            d = torch.cat([d[:, :2], torch.atan2(torch.sin(d[:, 2:3]), torch.cos(d[:, 2:3])), d[:, 3:]], 1)
            L = L + ((d / self.scale) ** 2).sum(-1) / len(self.t["loss_points"])
        return L, pen

    def step(self, n_starts, get_batch, recent_from=None):
        """one gradient step on random rollouts; get_batch(indices, horizon) builds the batch. recent_from: the share training.recent.share of
        the batch is drawn from the rollouts recent_from .. n_starts only"""
        self.steps += 1
        H = self.horizon()
        B = int(self.t["batch"])
        ix = torch.randint(n_starts, (B,), generator=self.gen)
        if recent_from and n_starts - recent_from >= B:
            n = int(round(float(self.t["recent"]["share"]) * B))
            ix[:n] = torch.randint(recent_from, n_starts, (n,), generator=self.gen)
        for _ in range(2):                                 # rollouts that diverge are left out and the batch is redone without them
            L, pen = self.loss(get_batch(ix, H), H)
            if self.model.offset is not None:
                L = L + float(self.cfg["offset_network"]["penalty"]) * pen
            ok = torch.isfinite(L)
            if ok.all() or ok.sum() < 2:
                break
            ix = ix[ok.cpu()]
        if not ok.all():
            self.skipped += 1
            return None
        self.opt.zero_grad()
        L.mean().backward()
        torch.nn.utils.clip_grad_norm_(self.params, float(self.t["grad_clip"]))
        self.opt.step()
        return float(L.mean().detach())

    def remember(self, X, V, t, new, size):
        """CAD: offers the transitions `new` (indices into X normalized inputs, V residuals / ys, t control steps) to the memory"""
        self.kept = self.model.choose_memory(X, t, self.kept, list(new), size)
        ix = torch.as_tensor(sorted(self.kept), device=X.device)
        self.model.set_memory(X[ix], V[ix], t[ix])


class Recording:
    def __init__(self, cfg, pacejka, device):
        self.cfg, self.pacejka, self.dev = cfg["data"], pacejka, device
        self.H = int(cfg["training"]["horizon"][1])
        self.n = 0                                         # rows stored
        self.cap = 4096
        z = lambda *s, dtype=torch.float32: torch.zeros(self.cap, *s, dtype=dtype, device=device)   # noqa: E731
        self.k, self.S, self.U = z(dtype=torch.long), z(10), z(2)
        self.trans = torch.zeros(0, dtype=torch.long, device=device)      # rows i of the usable transitions i -> i + 1
        self.X, self.Y = torch.zeros(0, 18, device=device), torch.zeros(0, NOUT, device=device)    # inputs (raw), residuals
        self.ok = np.zeros(0, bool)                        # usable transition per row
        self.starts = np.zeros(0, np.int64)                # rows at which a full rollout can start
        self._scan = 0

    def __len__(self):
        return len(self.trans)

    def add(self, k, S, U):
        """rows: control step k (N,), state (N, 10), command applied during the step (N, 2)"""
        m = len(k)
        while self.n + m > self.cap:
            for name in ("k", "S", "U"):
                a = getattr(self, name)
                setattr(self, name, torch.cat([a, torch.zeros_like(a)]))
            self.cap *= 2
        lo, self.n = self.n, self.n + m
        f = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=self.dev)   # noqa: E731
        self.k[lo:self.n] = torch.as_tensor(np.asarray(k, np.int64), device=self.dev)
        self.S[lo:self.n], self.U[lo:self.n] = f(S), f(U)
        i = torch.arange(max(lo - 1, 0), self.n - 1, device=self.dev)      # transitions that are complete now
        self.ok = np.concatenate([self.ok, np.zeros(len(i), bool)])
        j = i[i >= 2]
        if len(j):
            j = j[(self.k[j + 1] - self.k[j - 2]) == 3]    # no gap
        if len(j):
            with torch.no_grad():
                y = residual(self.S[j + 1], self.pacejka(self.S[j], self.U[j])[0], self.S[j])
            x = torch.cat([torch.cat([self.S[j - d][:, [0, 1, 2, 9]], self.U[j - d]], 1) for d in (2, 1, 0)], 1)
            good = (torch.isfinite(x).all(1) & torch.isfinite(y).all(1) & (torch.hypot(y[:, 3], y[:, 4]) <= float(self.cfg["max_position_residual"]))
                    & (torch.minimum(self.S[j, 1].abs(), self.S[j + 1, 1].abs()) >= float(self.cfg["min_speed"])))
            self.trans = torch.cat([self.trans, j[good]])
            self.X, self.Y = torch.cat([self.X, x[good]]), torch.cat([self.Y, y[good]])
            self.ok[j[good].cpu().numpy()] = True
        # rollout starts: every transition from HISTORY steps before to H steps after the start is usable
        hi = len(self.ok) - self.H                         # exclusive
        lo = max(self._scan, HISTORY)
        if hi > lo:
            run = np.concatenate([[0], np.cumsum(self.ok)])
            s = np.arange(lo, hi)
            need = HISTORY + self.H + 1
            self.starts = np.concatenate([self.starts, s[run[s + self.H + 1] - run[s - HISTORY] == need]])
            self._scan = hi

    def batch(self, ix, H, starts=None):
        s = torch.as_tensor((self.starts if starts is None else starts)[np.asarray(ix)], device=self.dev)
        rows = s[:, None] + torch.arange(H + 1, device=self.dev)
        return dict(t=self.k[s], hist=[self.S[s - 2], self.S[s - 1], self.S[s]], cmds=self.U[s[:, None] + torch.arange(-2, H, device=self.dev)],
                    target=observed(self.S[rows]), pacejka=self.pacejka)


class LiveTrainer:
    def __init__(self, publish, cfg, car_params, dt=0.04, substeps=2, device="cpu", threads=2, memory=None, background=True):
        self.publish, self.cfg, self.dt = publish, cfg, dt
        self.dev = torch.device(device)
        self.rec = Recording(cfg, Pacejka(car_params, dt, substeps), self.dev)
        self.per_second = int(round(1.0 / dt))
        self.memory = min(int(memory or cfg["cad"]["memory"]), int(cfg["cad"]["memory"]))
        self.learner, self.seen = None, 0
        self.seconds = 0                                   # seconds of driving received
        self.fits, self.last = 0, {}
        self._saved = 0
        if cfg["files"]["load"]:
            self._start_from(cfg["files"]["load"])
        self.threads, self._stop = threads, False
        self.q = queue.Queue()
        self.thread = None
        if background:
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()
            atexit.register(self.close)

    # ------------------------------------------------------------------------------------------------ driving side
    def add(self, k, state, command):
        """control step k: measured state (10,) and the command that acts on the car during this step (2,)"""
        self.q.put((int(k), np.array(state, np.float32), np.array(command, np.float32)))

    def close(self):
        if self._stop:
            return
        self._stop = True
        if self.thread is not None and self.thread.is_alive() and threading.current_thread() is not self.thread:
            self.thread.join(timeout=30)
        self._save(force=True)

    # ------------------------------------------------------------------------------------------------ training
    def _start_from(self, path):
        model = ResidualModel.load(path, self.dev, self.cfg)
        self.learner = Learner(self.cfg, model=model)
        self.old = (model.memX, model.memV, model.memt - model.memt.max() - 10 ** 6 if len(model.memt) else model.memt)
        self.learner.kept = list(range(len(self.old[0])))
        self.learner.steps = int(self.cfg["training"]["horizon_growth_steps"])     # full horizon from the start
        self.publish(model.export())
        print(f"[residual] continuing from {path}", flush=True)

    def _run(self):
        torch.set_num_threads(self.threads)
        rows = []
        while not self._stop:
            try:
                rows.append(self.q.get(timeout=0.1))
                while True:
                    rows.append(self.q.get_nowait())
            except queue.Empty:
                pass
            if len(rows) >= self.per_second:
                try:
                    self.advance(rows)
                except Exception as e:                     # driving goes on with the last model
                    import traceback
                    traceback.print_exc()
                    print(f"[residual] training stopped: {e}", flush=True)
                    return
                rows = []

    def advance(self, rows):
        """rows [(k, state, command)], normally one second of driving: store them, train, publish"""
        t0 = time.time()
        c = self.cfg["training"]
        self.rec.add(*(np.array(a) for a in zip(*rows)))
        self.seconds += len(rows) * self.dt
        R = self.rec
        if self.learner is None:
            if self.seconds < float(c["start_after_s"]) - 1e-6 or len(R) < 50:
                return
            self.learner = Learner(self.cfg, R.Y.cpu().numpy().std(0) + 1e-6, self.dev)
        L, m = self.learner, self.learner.model
        if m.kind == "cad" and len(R) > self.seen:
            X, V, t = (R.X - m.xm) / m.xs, R.Y / m.ys, R.k[R.trans]
            n0 = 0
            if hasattr(self, "old"):
                X, V, t = torch.cat([self.old[0], X]), torch.cat([self.old[1], V]), torch.cat([self.old[2], t])
                n0 = len(self.old[0])
            L.remember(X, V, t, range(n0 + self.seen, n0 + len(R)), self.memory)
            self.seen = len(R)
        losses = []
        if len(R.starts) >= int(c["batch"]):               # behind schedule (slow computer): at most two seconds' worth of steps
            recent = c.get("recent") or {}
            first = None
            if float(recent.get("share", 0)) > 0:          # rollouts that end within the last seconds
                first = int(np.searchsorted(R.starts + R.H + 1, R.n - float(recent["seconds"]) / self.dt))
            for _ in range(int(round(min(len(rows) * self.dt, 2.0) * float(c["steps_per_s"])))):
                losses.append(L.step(len(R.starts), lambda ix, H: R.batch(ix.numpy(), H), first))
        if L.steps == 0:
            return
        e = m.export()
        finite = all(np.isfinite(v).all() for v in e.values() if isinstance(v, np.ndarray))
        assert finite, "weights are not finite"
        self.fits += 1
        ls = [v for v in losses if v is not None]
        self.last = dict(driven_s=round(self.seconds, 1), transitions=len(R), memory=len(m.memX), gradient_steps=L.steps, skipped=L.skipped,
                         loss=round(float(np.mean(ls)), 3) if ls else None, train_ms=round(1e3 * (time.time() - t0)))
        self.publish(e)
        if self.fits % 10 == 1:
            print(f"[residual] {m.kind}: {self.last}", flush=True)
        self._save()

    def _save(self, force=False):
        path = self.cfg["files"]["save"]
        if path and self.learner is not None and (force or self.seconds - self._saved >= float(self.cfg["files"]["save_every_s"])):
            self._saved = self.seconds
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            self.learner.model.save(path)
