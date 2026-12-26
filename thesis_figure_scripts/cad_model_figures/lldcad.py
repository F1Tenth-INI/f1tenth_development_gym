"""CAD exactly as TrainingLite/hwm/models/networks.LLD with the settings of the last Settings.py that defines them
with g = 0 (no g):

  HWM_LLD_STANDALONE_ENCODER = True   encoder trained only on its own likelihood (weighted mean + covariance of
                                      the stored tokens, no g)
  HWM_LLD_STUDENT_T = True            one multivariate Student-t, scale = weighted covariance (no 1 + 1/n),
  HWM_LLD_T_MIN_DOF = 5               nu = max(5, n_soft - d_out), n_soft detached (HWM_LLD_T_GRAD_THROUGH_N False)
  HWM_LLD_ATTENTION_TEMPERATURE = 0.1 kernel exp(-L2 distance in the embedding / 0.1)
  HWM_MEMORY_BANK_EXCLUDE_OVERLAP     key density = 1 + kernel sum over keys more than S rows away (stored, no grad)
  HWM_LLD_TRAIN_FUTURE_MARGIN = 25    training: a query at row t sees keys whose next row is before its superstate
                                      start (L + 1 < t - (S - 1)) or that start at least t + 2 + 25
  HWM_LEARNING_RATE = 3e-4, HWM_LLD_BATCH_SIZE = 32, HWM_LLD_GRAD_CLIP = 1.0 (Adam)
The kernel weights, the covariance / Cholesky and the Student-t are the functions of networks.py itself
(LLD._key_weights, LLD._shared_neighbor_gaussian, MultivariateStudentT), not copies. Encoder: Linear-ReLU-Linear
as networks._attention_encoder (there hidden 15, d = HWM_LLD_ENCODER_DIM 10); width and d are swept here.
Memory: the key bank of HWM_MEMORY_BANK_SIZE = 3000 with densest-key eviction (build_bank, 2026-12-22); training
queries are all rows (HWM_LLD_TRAIN_ON_ALL_ROWS), keys the bank, rebuilt at every evaluation. Differences:
inputs and residual targets are standardized (train mean/std) instead of the gym's fixed scales; training stops
early on the NLL of 20 % held-out queries (the gym trains online without a stop).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
from TrainingLite.hwm.models import networks as N  # noqa: E402

from models import Norm, _t, DEV  # noqa: E402

T, MIN_DOF, MARGIN, LR, BATCH, CLIP = float(os.environ.get("CAD_T", 0.1)), 5.0, 25, 3e-4, 32, 1.0   # CAD_T: ablation
# ablation switches (2026-12-22, default = the Settings config): CAD_DENS=old -> density = kernel sum over all keys
# incl. the key itself, with gradient, at least 1 (the earlier models.CAD); CAD_BANK=0 -> no bank (all transitions)
DENS_OLD = os.environ.get("CAD_DENS") == "old"
# CAD_RULE=old: one-step training as the earlier models.CAD: every fit row is a query in every step (full batch),
# keys exclude only the rows within 2 of the query (leave-one-out), instead of batches of 32 and the future margin
RULE_OLD = os.environ.get("CAD_RULE") == "old"


BANK = int(os.environ.get("CAD_BANK", 3000))      # HWM_MEMORY_BANK_SIZE; 0: no bank
# HWM_LLD_TRAIN_ON_ALL_ROWS: True (default): training queries are all fit rows; False (CAD_TRAIN_ROWS=bank): only the
# rows in the key bank
TRAIN_ON_ALL_ROWS = os.environ.get("CAD_TRAIN_ROWS", "all") != "bank"


@torch.no_grad()
def build_bank(K, t, size=BANK, S=3, temp=T):
    """memory_manager._bank_offer: the keys (embeddings K, rows t) are offered in time order; while the bank is not
    full every key enters, afterwards a key enters only if its n_in = 1 + kernel sum to the bank (keys sharing a row,
    |dt| <= S, not counted) is below the largest bank density, and replaces that densest key. Returns the indices of
    the kept keys. (The gym re-embeds the kept keys after encoder updates; here the bank is built with the given
    embedding in one pass.) The offer loop runs in numpy float32 on the CPU (a GPU loop is sync-bound)."""
    N = len(K)
    if size <= 0 or N <= size:
        return torch.arange(N, device=K.device)
    order = torch.argsort(t)
    Kc = K[order].float().cpu().numpy()
    tc = t[order].cpu().numpy().astype(np.int64)
    rows = np.arange(size)
    kb = Kc[:size].copy()
    tb = tc[:size].copy()
    d = np.sqrt(((kb[:, None, :] - kb[None, :, :]) ** 2).sum(-1, dtype=np.float32))
    kk = np.exp(-d / np.float32(temp)).astype(np.float32)
    kk[np.abs(tb[:, None] - tb[None, :]) <= S] = 0.0
    dens = (1.0 + kk.sum(1, dtype=np.float32)).astype(np.float32)
    it = np.float32(1.0 / temp)
    for i in range(size, N):
        kern = np.exp(-np.sqrt(((kb - Kc[i]) ** 2).sum(1, dtype=np.float32)) * it).astype(np.float32)
        kern[np.abs(tb - tc[i]) <= S] = 0.0
        slot = int(np.argmax(dens))
        n_in = 1.0 + float(kern.sum(dtype=np.float32))
        if not n_in < float(dens[slot]):
            continue
        gone = np.exp(-np.sqrt(((kb - kb[slot]) ** 2).sum(1, dtype=np.float32)) * it).astype(np.float32)
        gone[np.abs(tb - tb[slot]) <= S] = 0.0
        gone[slot] = 0.0
        dens -= gone
        kern[slot] = 0.0
        dens += kern
        dens[slot] = 1.0 + float(kern.sum(dtype=np.float32))
        rows[slot], kb[slot], tb[slot] = i, Kc[i], tc[i]
    return order[torch.as_tensor(rows, device=K.device)]


class _Ops(torch.nn.Module):
    """networks.LLD's own methods, bound to an object that only carries what they read."""

    def __init__(self, p):
        super().__init__()
        self.prediction_dim = p
        self.attention_temperature = T

    key_weights = staticmethod(N.LLD._key_weights)
    gauss = N.LLD._shared_neighbor_gaussian
    _scaled_cholesky = N.LLD._scaled_cholesky
    logits = N.LLD._memory_logits


class LLDCAD:
    def __init__(self, dim=10, hidden=15, S=3, seed=0, steps=200000, eval_every=250, patience=40, student_t=True):
        self.d, self.h, self.S, self.seed = dim, hidden, S, seed
        self.student_t = student_t        # False: networks.LLD's Gaussian branch (HWM_LLD_STUDENT_T False)
        self.steps, self.eval_every, self.patience = steps, eval_every, patience
        self.lr = LR
        self.record, self.hist = False, []

    def _valid(self, tq, tk):
        """(B, N) networks retrieval rule for training queries at rows tq against keys at rows tk."""
        if RULE_OLD:
            return (tq[:, None] - tk[None, :]).abs() > 2
        S = self.S
        older = tk[None, :] + 1 < (tq[:, None] - (S - 1))
        later = (tk[None, :] - (S - 1)) >= (tq[:, None] + 2 + MARGIN)
        return older | later

    def _density(self, K, tk):
        """memory_manager._bank_recompute_density with HWM_MEMORY_BANK_EXCLUDE_OVERLAP (stored, no gradient)."""
        if DENS_OLD:
            return torch.exp(-torch.cdist(K, K) / T).sum(1).clamp_min(1.0)
        with torch.no_grad():
            kern = torch.exp(-torch.cdist(K, K) / T)
            kern = kern.masked_fill((tk[:, None] - tk[None, :]).abs() <= self.S, 0.0)
            return 1.0 + kern.sum(1)

    def _dist(self, q, K, V, dens, valid):
        w, n_soft, _ = self.ops.key_weights(self.ops.logits(q, K, valid), dens)
        if not self.student_t:                    # networks.LLD: covariance x (1 + 1/n), MultivariateNormal
            mu, factor = self.ops.gauss(V, w, torch.sqrt(1.0 + 1.0 / n_soft.clamp_min(1.0)))
            return torch.distributions.MultivariateNormal(loc=mu, scale_tril=factor), n_soft
        mu, factor = self.ops.gauss(V, w, n_soft.new_ones(len(q)))
        df = torch.clamp(n_soft.detach() - float(self.p), min=MIN_DOF)
        return N.MultivariateStudentT(loc=mu, scale_tril=factor, df=df), n_soft

    def fit(self, X, Y, t_index):
        torch.manual_seed(self.seed)
        self.n = Norm(X, Y)
        Xa, Va, ta = _t(self.n.x(X)), _t(self.n.y(Y)), torch.as_tensor(np.asarray(t_index), device=DEV)
        self.p = Y.shape[1]
        self.ops = _Ops(self.p).to(DEV)
        mid = [m for _ in range(int(os.environ.get("CAD_LAYERS", 1)) - 1) for m in (torch.nn.Linear(self.h, self.h), torch.nn.ReLU())]
        self.enc = torch.nn.Sequential(torch.nn.Linear(X.shape[1], self.h), torch.nn.ReLU(), *mid,
                                       torch.nn.Linear(self.h, self.d)).to(DEV)
        g = torch.Generator().manual_seed(self.seed)
        perm = torch.randperm(len(Xa), generator=g).to(DEV)
        nv = max(int(0.2 * len(Xa)), 4)
        va, fi = perm[:nv], perm[nv:]
        Xm, Vm, tm = Xa[fi], Va[fi], ta[fi]
        opt = torch.optim.Adam(self.enc.parameters(), lr=LR)
        gen = torch.Generator(device=DEV).manual_seed(self.seed)
        best, best_sd, bad = float("inf"), None, 0
        it = 0
        for it in range(self.steps + 1):
            if it % self.eval_every == 0:
                with torch.no_grad():
                    # HWM_LLD_TRAIN_ON_ALL_ROWS: queries are all fit rows, keys only the bank (rebuilt here)
                    bk = build_bank(self.enc(Xm), tm, S=self.S)
                    Xk, Vk, tk = Xm[bk], Vm[bk], tm[bk]
                    vvalid = self._valid(ta[va], tk)
                    K = self.enc(Xk)
                    dist, _ = self._dist(self.enc(Xa[va]), K, Vk, self._density(K, tk), vvalid)
                    v = float(-dist.log_prob(Va[va]).mean())
                    if self.record:                       # training NLL on the bank transitions (curves only)
                        dt, _ = self._dist(K, K, Vk, self._density(K, tk), self._valid(tk, tk))
                        self.hist.append((it, float(-dt.log_prob(Vk).mean()), v))
                if v < best - 1e-4:
                    best, best_sd, bad = v, {k: x.clone() for k, x in self.enc.state_dict().items()}, 0
                    self.best_it, self.best_val = it, v
                else:
                    bad += 1
                    if bad > self.patience:
                        break
            if it == self.steps:
                break
            if RULE_OLD:
                b = torch.arange(len(Xm), device=DEV) if TRAIN_ON_ALL_ROWS else bk
            elif TRAIN_ON_ALL_ROWS:
                b = torch.randint(len(Xm), (BATCH,), generator=gen, device=DEV)
            else:                                         # only the bank's rows
                b = bk[torch.randint(len(bk), (BATCH,), generator=gen, device=DEV)]
            K = self.enc(Xk)                              # bank keys re-encoded with gradient, as in LLD.forward
            dist, _ = self._dist(self.enc(Xm[b]), K, Vk, self._density(K, tk), self._valid(tm[b], tk))
            loss = -dist.log_prob(Vm[b]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.enc.parameters(), CLIP)
            opt.step()
        self.enc.load_state_dict(best_sd)
        self.stopped_at = it
        with torch.no_grad():                              # memory = the bank of all transitions (HWM_MEMORY_BANK_SIZE)
            bk = build_bank(self.enc(Xa), ta, S=self.S)
            self.bank = bk
            self.V, self.tk = Va[bk], ta[bk]
            self.K = self.enc(Xa[bk])
            self.dens = self._density(self.K, self.tk)
        return self

    @torch.no_grad()
    def _pred(self, X):
        q = self.enc(_t(self.n.x(X)))
        valid = torch.ones(len(q), len(self.K), dtype=torch.bool, device=DEV)
        return self._dist(q, self.K, self.V, self.dens, valid)

    def predict(self, X, return_n=False):
        """Mean (= loc) and the diagonal of the covariance df / (df - 2) * L L^T, in target units."""
        dist, ns = self._pred(X)
        L = dist.scale_tril
        cov = (L @ L.transpose(-1, -2)).diagonal(dim1=-2, dim2=-1)
        if self.student_t:
            cov = cov * (dist.df / (dist.df - 2))[:, None]
        out = (self.n.y_inv(dist.loc.cpu().numpy()), cov.cpu().numpy() * self.n.ys ** 2)
        return (*out, ns.cpu().numpy()) if return_n else out

    def sample(self, X, gen):
        """One Student-t draw per row (MultivariateStudentT.rsample: loc + L z / sqrt(chi2(df) / df))."""
        dist, _ = self._pred(X)
        torch.manual_seed(int(gen.integers(2 ** 31)))
        return self.n.y_inv(dist.sample().cpu().numpy())
