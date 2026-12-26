"""Residual models on the GPU (torch, float64 where it matters). All work in normalized space (train mean/std).

MLP   : ReLU MLP, Adam + weight decay, early stopping on a 20 % validation split of the training transitions.
GP    : exact GP regression per output channel, ARD squared-exponential kernel + white noise, hyperparameters by
        maximizing the log marginal likelihood (Adam on log-parameters); prediction = the standard GP posterior
        mean/variance (checked against sklearn's GaussianProcessRegressor with the same hyperparameters, gp_check).
CAD   : convex attention dynamics (thesis Ch. 12, as TrainingLite/hwm/models/networks.LLD with g = 0 on top of the
        ground model): learned encoder phi (in -> hidden -> d), kernel k = exp(-|phi(q) - phi(k_j)| / T), each key
        divided by its own density (kernel sum over the memory), weights normalized; prediction = weighted mean of
        the stored residuals (a convex combination), variance = weighted variance x (1 + 1/n), n = unnormalized
        kernel mass (epistemic support). The encoder is trained by leave-one-out Gaussian NLL on the training set
        (a key never retrieves itself or its +-2-step neighbours, which share the last-3 inputs).
"""
from __future__ import annotations

import math

import numpy as np
import torch

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Norm:
    def __init__(self, X, Y):
        self.xm, self.xs = X.mean(0), X.std(0) + 1e-8
        self.ym, self.ys = Y.mean(0), Y.std(0) + 1e-8

    def x(self, X):
        return (X - self.xm) / self.xs

    def y(self, Y):
        return (Y - self.ym) / self.ys

    def y_inv(self, Yn):
        return Yn * self.ys + self.ym


def _t(a, dtype=torch.float32):
    return torch.as_tensor(np.asarray(a), dtype=dtype, device=DEV)


# ---------------------------------------------------------------------------------------------------------- MLP
class MLP:
    def __init__(self, hidden=128, layers=2, wd=1e-4, lr=1e-3, steps=4000, seed=0):
        self.h, self.l, self.wd, self.lr, self.steps, self.seed = hidden, layers, wd, lr, steps, seed

    def fit(self, X, Y):
        g = torch.Generator().manual_seed(self.seed)
        torch.manual_seed(self.seed)
        self.n = Norm(X, Y)
        Xn, Yn = _t(self.n.x(X)), _t(self.n.y(Y))
        N = len(Xn)
        perm = torch.randperm(N, generator=g).to(DEV)
        nv = max(int(0.2 * N), 4)
        va, tr = perm[:nv], perm[nv:]
        dims = [X.shape[1]] + [self.h] * self.l
        mods = []
        for a, b in zip(dims[:-1], dims[1:]):
            mods += [torch.nn.Linear(a, b), torch.nn.ReLU()]
        mods.append(torch.nn.Linear(dims[-1], Y.shape[1]))
        self.net = torch.nn.Sequential(*mods).to(DEV)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        best, best_sd, bad = 1e9, None, 0
        bs = min(256, len(tr))
        for it in range(self.steps):
            b = tr[torch.randint(len(tr), (bs,), generator=g).to(DEV)]
            loss = ((self.net(Xn[b]) - Yn[b]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if it % 25 == 0:
                with torch.no_grad():
                    v = ((self.net(Xn[va]) - Yn[va]) ** 2).mean().item()
                if v < best - 1e-5:
                    best, best_sd, bad = v, {k: t.clone() for k, t in self.net.state_dict().items()}, 0
                else:
                    bad += 1
                    if bad > 40:
                        break
        self.net.load_state_dict(best_sd)
        return self

    @torch.no_grad()
    def predict(self, X):
        return self.n.y_inv(self.net(_t(self.n.x(X))).cpu().numpy()), None


# ----------------------------------------------------------------------------------------------------------- GP
class GP:
    """Independent exact GP per output, ARD SE kernel + white noise, float64."""

    def __init__(self, steps=300, lr=0.05, seed=0):
        self.steps, self.lr, self.seed = steps, lr, seed

    @staticmethod
    def _k(A, B, ls, sf2):
        d = (A[:, None, :] - B[None, :, :]) / ls
        return sf2 * torch.exp(-0.5 * (d * d).sum(-1))

    def fit(self, X, Y):
        torch.manual_seed(self.seed)
        self.n = Norm(X, Y)
        Xn, Yn = _t(self.n.x(X), torch.float64), _t(self.n.y(Y), torch.float64)
        self.X = Xn
        D, P = Xn.shape[1], Yn.shape[1]
        self.params = []
        self.alpha, self.L = [], []
        for p in range(P):
            log_ls = torch.zeros(D, dtype=torch.float64, device=DEV, requires_grad=True)
            log_sf2 = torch.zeros((), dtype=torch.float64, device=DEV, requires_grad=True)
            log_sn2 = torch.tensor(math.log(0.1), dtype=torch.float64, device=DEV, requires_grad=True)
            opt = torch.optim.Adam([log_ls, log_sf2, log_sn2], lr=self.lr)
            y = Yn[:, p]
            for _ in range(self.steps):
                K = self._k(Xn, Xn, log_ls.exp(), log_sf2.exp()) + (log_sn2.exp() + 1e-6) * torch.eye(len(Xn), dtype=torch.float64, device=DEV)
                L = torch.linalg.cholesky(K)
                a = torch.cholesky_solve(y[:, None], L)[:, 0]
                nlml = 0.5 * (y @ a) + torch.log(torch.diagonal(L)).sum()
                opt.zero_grad()
                nlml.backward()
                opt.step()
            with torch.no_grad():
                ls, sf2, sn2 = log_ls.exp(), log_sf2.exp(), log_sn2.exp() + 1e-6
                K = self._k(Xn, Xn, ls, sf2) + sn2 * torch.eye(len(Xn), dtype=torch.float64, device=DEV)
                L = torch.linalg.cholesky(K)
                self.L.append(L)
                self.alpha.append(torch.cholesky_solve(y[:, None], L)[:, 0])
                self.params.append((ls, sf2, sn2))
        return self

    @torch.no_grad()
    def predict(self, X):
        Q = _t(self.n.x(X), torch.float64)
        mu, var = [], []
        for (ls, sf2, sn2), L, a in zip(self.params, self.L, self.alpha):
            Ks = self._k(Q, self.X, ls, sf2)
            mu.append(Ks @ a)
            v = torch.cholesky_solve(Ks.T, L)
            var.append(sf2 - (Ks * v.T).sum(-1) + sn2)
        mu = torch.stack(mu, -1).cpu().numpy()
        var = torch.stack(var, -1).cpu().numpy()
        return self.n.y_inv(mu), var * self.n.ys ** 2


def gp_check():
    """Same hyperparameters in sklearn -> same posterior mean/variance (to float precision)."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3))
    Y = np.stack([np.sin(X[:, 0]) + 0.1 * rng.normal(size=60), X[:, 1] ** 2], 1)
    g = GP(steps=100).fit(X, Y)
    Q = rng.normal(size=(20, 3))
    mu, var = g.predict(Q)
    for p, (ls, sf2, sn2) in enumerate(g.params):
        k = ConstantKernel(sf2.item(), "fixed") * RBF(ls.cpu().numpy(), "fixed") + WhiteKernel(sn2.item(), "fixed")
        sk = GaussianProcessRegressor(k, optimizer=None, alpha=1e-12).fit(g.n.x(X), g.n.y(Y)[:, p])
        m, s = sk.predict(g.n.x(Q), return_std=True)
        assert np.allclose(g.n.y_inv(np.stack([m] * 2, 1))[:, p], mu[:, p], atol=1e-6), "GP mean mismatch"
        assert np.allclose(s ** 2 * g.n.ys[p] ** 2, var[:, p], rtol=1e-4, atol=1e-8), "GP variance mismatch"
    return True


# ---------------------------------------------------------------------------------------------------------- CAD
class CAD:
    def __init__(self, dim=8, hidden=32, temp=1.0, steps=8000, lr=3e-3, wd=1e-4, exclude=2, seed=0, patience=20,
                 overlap_density=None):
        self.d, self.h, self.T, self.steps, self.lr, self.wd, self.ex, self.seed = dim, hidden, temp, steps, lr, wd, exclude, seed
        self.patience = patience
        # overlap_density = S (2026-12-22, as networks.LLD with HWM_MEMORY_BANK_EXCLUDE_OVERLAP): a key's density is
        # 1 + its kernel sum over the keys more than S rows away, without gradient. None: the earlier density
        # (kernel sum over the memory / the leave-one-out keys, with gradient, at least 1)
        self.ov = overlap_density

    def _enc(self, x):
        return self.enc(x)

    def _weights(self, q, k, mask=None):
        dist = torch.cdist(q, k)
        kern = torch.exp(-dist / self.T)
        if mask is not None:
            kern = kern * mask
        n_soft = kern.sum(-1)
        w = kern / self.dens[None, :]
        w = w / w.sum(-1, keepdim=True).clamp_min(1e-12)
        return w, n_soft

    def _density(self, k, mask=None, t=None):
        if self.ov is not None:
            with torch.no_grad():
                kern = torch.exp(-torch.cdist(k, k) / self.T)
                kern = kern * ((t[:, None] - t[None, :]).abs() > self.ov).float()
                return 1.0 + kern.sum(-1)
        kern = torch.exp(-torch.cdist(k, k) / self.T)
        if mask is not None:
            kern = kern * mask
        return kern.sum(-1).clamp_min(1.0)

    def _gauss(self, w, n_soft):
        mu = w @ self.V
        var = w @ (self.V ** 2) - mu ** 2
        var = var.clamp_min(0) * (1.0 + 1.0 / n_soft.clamp_min(1.0))[:, None] + 1e-4   # as networks.LLD: n floored at 1
        return mu, var

    def fit(self, X, Y, t_index=None):
        """Encoder by leave-one-out NLL on 80 % of the transitions (memory = those), early stopping on the NLL of
        the other 20 % as queries against that memory (training longer overfits); afterwards the
        memory holds all transitions."""
        torch.manual_seed(self.seed)
        self.n = Norm(X, Y)
        Xn_all, V_all = _t(self.n.x(X)), _t(self.n.y(Y))
        N = len(Xn_all)
        if getattr(self, "enc_fn", None) is not None:        # custom encoder (transformer sweep, 2026-12-21)
            self.enc = self.enc_fn(X.shape[1]).to(DEV)
        else:
            self.enc = torch.nn.Sequential(torch.nn.Linear(X.shape[1], self.h), torch.nn.ReLU(),
                                           torch.nn.Linear(self.h, self.d)).to(DEV)
        ti_all = _t(np.arange(N) if t_index is None else t_index)
        g = torch.Generator().manual_seed(self.seed)
        perm = torch.randperm(N, generator=g).to(DEV)
        nv = max(int(0.2 * N), 4)
        va, fi = perm[:nv], perm[nv:]
        Xn, self.V, ti = Xn_all[fi], V_all[fi], ti_all[fi]
        loo = ((ti[:, None] - ti[None, :]).abs() > self.ex).float()   # no self / temporal-neighbour retrieval
        vmask = ((ti_all[va][:, None] - ti[None, :]).abs() > self.ex).float()
        opt = torch.optim.AdamW(self.enc.parameters(), lr=self.lr, weight_decay=self.wd)
        best, best_sd, bad = float("inf"), {k: t.clone() for k, t in self.enc.state_dict().items()}, 0
        for it in range(self.steps + 1):
            if it % 50 == 0:                                  # validation NLL against the fit memory
                with torch.no_grad():
                    K = self.enc(Xn)
                    self.dens = self._density(K, loo, ti)
                    w, ns = self._weights(self.enc(Xn_all[va]), K, vmask)
                    mu, var = self._gauss(w, ns)
                    v = (0.5 * (((V_all[va] - mu) ** 2) / var + torch.log(var)).sum(-1).mean()).item()
                if v < best - 1e-4:
                    best, best_sd, bad = v, {k: t.clone() for k, t in self.enc.state_dict().items()}, 0
                    self.best_it, self.best_val = it, v
                else:
                    bad += 1
                    if bad > self.patience:
                        break
            if it == self.steps:
                break
            K = self.enc(Xn)
            self.dens = self._density(K, loo, ti)
            w, ns = self._weights(K, K, loo)
            mu, var = self._gauss(w, ns)
            nll = 0.5 * (((self.V - mu) ** 2) / var + torch.log(var)).sum(-1).mean()
            opt.zero_grad()
            nll.backward()
            opt.step()
        if self.patience < 10 ** 9:                           # early stopping: best validation checkpoint
            self.enc.load_state_dict(best_sd)                 # (patience 1e9 = fixed steps, final weights)
        self.stopped_at = it
        with torch.no_grad():                                 # memory = all transitions
            self.V = V_all
            self.K = self.enc(Xn_all)
            self.dens = self._density(self.K, None, ti_all)
        return self

    @torch.no_grad()
    def predict(self, X, return_n=False):
        q = self.enc(_t(self.n.x(X)))
        w, ns = self._weights(q, self.K)
        mu, var = self._gauss(w, ns)
        out = (self.n.y_inv(mu.cpu().numpy()), var.cpu().numpy() * self.n.ys ** 2)
        return (*out, ns.cpu().numpy()) if return_n else out


# ------------------------------------------------------------------------------------------------- stacking
class Stack:
    """first model on Y, second model on the first model's out-of-fold residuals (5-fold cross-fitting, so the
    second model learns what the first misses on unseen data, not its training-set residuals)."""

    def __init__(self, make_first, make_second, Xs_first, Xs_second, folds=5, seed=0):
        self.mf, self.ms, self.f1, self.f2, self.folds, self.seed = make_first, make_second, Xs_first, Xs_second, folds, seed

    def fit(self, Xd, Y, t_index=None):
        X1, X2 = Xd[self.f1], Xd[self.f2]
        N = len(Y)
        oof = np.zeros_like(Y)
        fold = np.random.default_rng(self.seed).permutation(N) % self.folds
        for f in range(self.folds):
            m = self.mf().fit(X1[fold != f], Y[fold != f])
            oof[fold == f] = m.predict(X1[fold == f])[0]
        self.first = self.mf().fit(X1, Y)
        R = Y - oof
        self.second = self.ms()
        self.second.fit(X2, R, t_index) if isinstance(self.second, CAD) else self.second.fit(X2, R)
        return self

    def predict(self, Xd):
        m1 = self.first.predict(Xd[self.f1])[0]
        m2, v2 = self.second.predict(Xd[self.f2])
        return m1 + m2, v2


class CADg(CAD):
    """CAD with its own residual net g, trained jointly as TrainingLite/hwm/models/networks.LLD:
    mean = g(q) + sum_j w_j (delta_j - g(k_j)), tokens delta_j - g(k_j) detached; g: hidden layers of `g_hidden`,
    last layer initialized at zero (training starts at the plain attention model). Encoder and g by the leave-one-out
    NLL, early stopping on held-out queries as CAD."""

    def __init__(self, dim=20, hidden=32, g_hidden=32, g_layers=1, **kw):
        super().__init__(dim, hidden, **kw)
        self.gh, self.gl = g_hidden, g_layers

    def _gnet(self, din, dout):
        layers, w = [], din
        for _ in range(self.gl):
            layers += [torch.nn.Linear(w, self.gh), torch.nn.ReLU()]
            w = self.gh
        layers.append(torch.nn.Linear(w, dout))
        net = torch.nn.Sequential(*layers).to(DEV)
        torch.nn.init.zeros_(net[-1].weight)
        torch.nn.init.zeros_(net[-1].bias)
        return net

    def _pred(self, xq, Kq, Kmem, Xmem, Vmem, mask=None):
        kern = torch.exp(-torch.cdist(Kq, Kmem) / self.T)
        if mask is not None:
            kern = kern * mask
        ns = kern.sum(-1)
        w = kern / self.dens[None, :]
        w = w / w.sum(-1, keepdim=True).clamp_min(1e-12)
        tok = (Vmem - self.g(Xmem)).detach()
        mu_t = w @ tok
        var = (w @ tok ** 2 - mu_t ** 2).clamp_min(0) * (1 + 1 / ns.clamp_min(1.0))[:, None] + 1e-4   # n floored at 1 (networks.LLD)
        return self.g(xq) + mu_t, var, ns

    def fit(self, X, Y, t_index=None):
        torch.manual_seed(self.seed)
        self.n = Norm(X, Y)
        Xa, Va = _t(self.n.x(X)), _t(self.n.y(Y))
        N = len(Xa)
        self.enc = torch.nn.Sequential(torch.nn.Linear(X.shape[1], self.h), torch.nn.ReLU(),
                                       torch.nn.Linear(self.h, self.d)).to(DEV)
        self.g = self._gnet(X.shape[1], Y.shape[1])
        ta = _t(np.arange(N) if t_index is None else t_index)
        gen = torch.Generator().manual_seed(self.seed)
        perm = torch.randperm(N, generator=gen).to(DEV)
        nv = max(int(0.2 * N), 4)
        va, fi = perm[:nv], perm[nv:]
        Xf, Vf, tf = Xa[fi], Va[fi], ta[fi]
        loo = ((tf[:, None] - tf[None, :]).abs() > self.ex).float()
        vmask = ((ta[va][:, None] - tf[None, :]).abs() > self.ex).float()
        params = list(self.enc.parameters()) + list(self.g.parameters())
        opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=self.wd)
        sd = lambda: ({k: t.clone() for k, t in self.enc.state_dict().items()},   # noqa: E731
                      {k: t.clone() for k, t in self.g.state_dict().items()})
        best, best_sd, bad = float("inf"), sd(), 0
        for it in range(self.steps + 1):
            if it % 50 == 0:
                with torch.no_grad():
                    K = self.enc(Xf)
                    self.dens = self._density(K, loo)
                    mu, var, _ = self._pred(Xa[va], self.enc(Xa[va]), K, Xf, Vf, vmask)
                    v = (0.5 * (((Va[va] - mu) ** 2) / var + torch.log(var)).sum(-1).mean()).item()
                if v < best - 1e-4:
                    best, best_sd, bad = v, sd(), 0
                else:
                    bad += 1
                    if bad > 20:
                        break
            if it == self.steps:
                break
            K = self.enc(Xf)
            self.dens = self._density(K, loo)
            mu, var, _ = self._pred(Xf, K, K, Xf, Vf, loo)
            nll = 0.5 * (((Vf - mu) ** 2) / var + torch.log(var)).sum(-1).mean()
            opt.zero_grad()
            nll.backward()
            opt.step()
        self.enc.load_state_dict(best_sd[0])
        self.g.load_state_dict(best_sd[1])
        self.stopped_at = it
        with torch.no_grad():
            self.Xm, self.V = Xa, Va
            self.K = self.enc(Xa)
            self.dens = self._density(self.K)
        return self

    @torch.no_grad()
    def predict(self, X, return_n=False):
        xq = _t(self.n.x(X))
        mu, var, ns = self._pred(xq, self.enc(xq), self.K, self.Xm, self.V)
        out = (self.n.y_inv(mu.cpu().numpy()), var.cpu().numpy() * self.n.ys ** 2)
        return (*out, ns.cpu().numpy()) if return_n else out
