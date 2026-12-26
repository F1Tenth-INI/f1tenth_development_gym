"""Shared core of the CAD chapter's experiments, exactly the code behind the thesis results (kept as it was, including the switches of variants
that are not in the thesis; those are off unless their environment variable is set). The other scripts execute this file in their own
namespace (`exec(open("core.py").read())`), because the saved models refer to its classes as `__main__.TLLDms` / `__main__.TMLP`.

Contents: training transitions and rollout windows of the recording, the model wrappers (TLLDms = CAD, TMLP = MLP, TGP = GP), the
differentiable rollout of Pacejka + residual, the offset network (add_start / start_corr) and the rollout loss (final_loss).
The settings of the thesis are the environment variables in run.sh. A readable version of the same method for the car:
Control_Toolkit_ASF/Controllers/MPPICAD/residual_model.py.
"""
import json
import os
import sys

os.environ["STATE"] = "noslip"
OUTP = sys.argv[1]
SESSION = os.environ.get("DATA_SESSION", "IPZ53")

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import data as D  # noqa: E402
import lldcad as LC  # noqa: E402
import models as Mo  # noqa: E402
from torch_ground import DEV, Ground  # noqa: E402

rec, DT, PRE = D.rec, 0.04, D.PRE
# VX_SHIFT = L (2026-12-23): the logged v_x is the mean speed over the previous 4 steps, i.e. ~2 steps old. L > 0: the speed at
# row i is taken from row i + L (same file). Training may do that; predictions start from causal_windows (measurements <= i only).
VX_SHIFT = int(os.environ.get("VX_SHIFT", 0))
if VX_SHIFT:
    _v, _j = rec["vx"].copy(), np.arange(len(rec["vx"])) + VX_SHIFT
    for _f in np.unique(rec["file"]):
        _r = np.flatnonzero(rec["file"] == _f)
        rec["vx"][_r] = _v[np.minimum(_j[_r], _r[-1])]
# CAD kernel as networks.LLD (2026-12-22): temperature HWM_LLD_ATTENTION_TEMPERATURE = 0.1, key density = 1 + kernel
# sum over keys more than S = 3 rows away, no gradient (HWM_MEMORY_BANK_EXCLUDE_OVERLAP). CAD_DENSITY=old: T 1, the
# earlier density (all keys / leave-one-out keys, with gradient)
CADKW = dict(temp=1.0) if os.environ.get("CAD_DENSITY") == "old" else dict(temp=0.1, overlap_density=3)
HE, HM, K, LAG = 50, int(os.environ.get("MS_H", 25)), 8, 3     # MS_H: multi-step training horizon [steps]
VCH = int(os.environ.get("MS_CHUNK", max(50, 2 * HM)))           # validation chunk length [rows]: 2 s, or 2 x horizon
MASK = 50          # no retrieval within 2 s of a training rollout (the test loop is excluded with 2 s margins)
TOLD = int(round(0.08 / DT))
STEER_T = np.r_[np.full(TOLD, rec["steer"][0]), rec["steer"][:-TOLD]]
ACC_T = np.r_[np.full(TOLD, rec["acc"][0]), rec["acc"][:-TOLD]]
SI = [0, 1, 2, 9]
GP_MAX = int(os.environ.get("GP_MAX", 3000))
NS = 64
SEED = int(os.environ.get("SEED", 0))
MS_LR = float(os.environ.get("MS_LR", 3e-4))
MS_WD = float(os.environ.get("MS_WD", 0))
MLP_H, MLP_L = int(os.environ.get("MLP_H", 128)), int(os.environ.get("MLP_L", 2))
VAL_ALL = os.environ.get("MS_VALALL") == "1"     # validate (full horizon) also during the horizon curriculum
DENS_EVERY = int(os.environ.get("CAD_DENS_EVERY", 1))
SHRINK = os.environ.get("CAD_SHRINK")            # start value of n0: correction * n / (n + n0), n0 learned
CAD_LAG = int(os.environ.get("CAD_LAG", 3))
CAD_D, CAD_HID = int(os.environ.get("CAD_D", 20)), int(os.environ.get("CAD_HID", 32))
HEADS = os.environ.get("CAD_HEADS") == "1"        # one kernel per output (as the GP), multi-step part only; needs CAD_BANK=0
torch.manual_seed(SEED)
G = Ground(D.EP)
f32 = lambda a: torch.tensor(np.asarray(a), device=DEV, dtype=torch.float32)   # noqa: E731

# ---------------------------------------------------------------------------------------------- transitions
F = D.F
valid = set(np.round(F.windows(rec, stride=1)["t"] / DT).astype(int).tolist())
idx_all = np.array(sorted(i for i in valid if all(i - k in valid for k in range(1, 5)) and i >= PRE + 10 and i + 1 < D.n))
L0, L1 = int(round(D.LOOP[0] / DT)), int(round(D.LOOP[1] / DT))
STARTS = np.array([L0 + k * HE for k in range(4)])
# extra test segments for the figure: 4 x 2 s branches each, start times [s] of the recording
EXTRA = [np.array([int(round(float(v) / DT)) + k * HE for k in range(4)]) for v in os.environ.get("EXTRA_LOOPS", "").split(",") if v]


def feat(car, k):
    return np.concatenate([car[..., SI], np.stack([STEER_T[k], ACC_T[k]], -1)], -1).astype(np.float32)


# VYSTATE=1 (simulated drives only, rec["vy"]): v_y is observed like the other states: start value and inputs from the recording, its
# residual is a 6th target / output / loss term (scale 0.2 m/s)
VYSTATE = os.environ.get("VYSTATE") == "1"
P_OUT = 6 if VYSTATE else 5
VYREC = np.asarray(rec["vy"], np.float32) if VYSTATE else None


def build(ix):
    W = [D.window(int(i), 1) for i in ix]
    C, B, U, Mm = [jnp.asarray(np.stack([w[k] for w in W])) for k in range(4)]
    s, cars = D.preroll_v(C, B, U, Mm)
    s1 = D.ctrl_step_v(s, U[:, PRE])
    car_i, cars, car_n = np.asarray(s["car"]), np.asarray(cars), np.asarray(s1["car"])
    Yv = np.stack([D.residual_target(car_n[b], i) for b, i in enumerate(ix)])
    H0 = [cars[:, -3], cars[:, -2], car_i]
    if VYSTATE:                                            # observed v_y at rows i-2, i-1, i; one step of the ground model from it
        H0 = [np.array(h) for h in H0]
        for j_, h in enumerate(H0):
            h[:, 2] = VYREC[ix - 2 + j_]
        s1 = D.ctrl_step_v(dict(s, car=jnp.asarray(H0[-1])), U[:, PRE]); car_n = np.asarray(s1["car"])
        Yv = np.stack([D.residual_target(car_n[b], i) for b, i in enumerate(ix)])
        Yv = np.concatenate([Yv, (VYREC[ix + 1] - car_n[:, 2])[:, None]], 1)
    Xv = {n: np.concatenate([feat(H0[-n + j], ix - (n - 1) + j) for j in range(n)], -1) for n in (2, 3)}
    return Xv, Yv


if SESSION == "IPZ53":
    pool = idx_all[(idx_all < L0 - 50) | (idx_all > L1 + 50)]
    chunk_id = pool // 50
    chunks = np.unique(chunk_id)
    perm = np.random.default_rng(0).permutation(chunks)
    COLS = [(f"{int(f * 100)} % of the data", set(perm[:int(round(f * len(chunks)))].tolist())) for f in (0.25, 0.5, 1.0)]
    col_sel = [np.isin(chunk_id, list(cs)) for _, cs in COLS]
    test_lo, test_hi = L0 - 50, L1 + 50
else:
    tm = rec["t_min"][idx_all]
    pool = idx_all[tm < 10.0]
    chunk_id = pool // 50
    MINUTES = [float(v) for v in os.environ.get("DATA_MINUTES", "1,3,10").split(",")]
    COLS = [(f"first {m:g} min", m) for m in MINUTES]
    col_sel = [rec["t_min"][pool] < m for _, m in COLS]
    test_lo, test_hi = int(np.argmax(rec["t_min"] >= 10.0)), D.n - HE - 2
    # DEV_EVAL=a,b (2026-12-22): model selection on minutes a-b of the training period instead of the test stretch
    if os.environ.get("DEV_EVAL"):
        _a, _b = (float(v) for v in os.environ["DEV_EVAL"].split(","))
        assert _b <= 10.0 and max(MINUTES) <= _a, "development minutes must lie after the training data and before the test"
        test_lo, test_hi = int(np.argmax(rec["t_min"] >= _a)) + LAG, int(np.argmax(rec["t_min"] >= _b)) - HE - 2
Xp, Yp = build(pool)
# CTX=L (2026-12-23): extra inputs = mean one-step residual of Pacejka over the last L steps before the (rollout) start, constant during
# the rollout: how the car has deviated from the model just now (grip, battery). Only measurements up to the start.
CTXL, CTX = int(os.environ.get("CTX", 0)), None
if CTXL:
    _Ya = build(idx_all)[1]; _S = np.zeros((D.n + 1, 5)); _c = np.zeros(D.n + 1)
    _S[idx_all + 1], _c[idx_all + 1] = _Ya, 1; _S, _c = np.cumsum(_S, 0), np.cumsum(_c)          # _S[k] = sum of rows < k
    _hi = np.maximum(np.arange(D.n) - VX_SHIFT, 0); _lo = np.maximum(np.arange(D.n) - CTXL - VX_SHIFT, 0)
    CTX = (_S[_hi] - _S[_lo]) / np.maximum(_c[_hi] - _c[_lo], 1)[:, None]
    Xp = {k: np.concatenate([v, CTX[pool]], 1).astype(np.float32) for k, v in Xp.items()}
    CTX = f32(CTX)
# SYM: left/right mirrored data. aug: random mirroring of the training windows; hard: prediction = mean of the model and its mirror image
SYM = os.environ.get("SYM", "")
MX = torch.tensor([-1., 1., -1., -1., -1., 1.], device=DEV)           # r, v_x, v_y, steering angle, steering command, acceleration
MY = torch.tensor([-1., 1., -1., 1., -1.], device=DEV)                # yaw rate, v_x, heading, dx, dy
print(f"{SESSION}: {len(pool)} training transitions; columns " + ", ".join(f"{c[0]}: {int(s.sum())}" for c, s in zip(COLS, col_sel)), flush=True)

# evaluation starts in the test stretch: all 2 s windows of usable transitions
EVS = np.array([i for i in range(test_lo, test_hi, 4) if all(i + k in valid for k in range(0, HE + 1, 5)) and (i - LAG) in valid])
REC = f32(np.stack([rec["r"], rec["vx"], rec["th"], rec["x"], rec["y"]], 1))
CMD = f32(np.stack([STEER_T, ACC_T], 1))
SIt = torch.tensor(SI, device=DEV)
VYT = f32(VYREC) if VYSTATE else None


def windows(starts, h):
    W = [D.window(int(i), h) for i in starts]
    C, B, U, Mm = [jnp.asarray(np.stack([w[k] for w in W])) for k in range(4)]
    s, cars = D.preroll_v(C, B, U, Mm)
    if VYSTATE:
        i_ = np.asarray(starts, int)
        s, cars = dict(s, car=s["car"].at[:, 2].set(VYREC[i_])), cars.at[:, -2, 2].set(VYREC[i_ - 1]).at[:, -3, 2].set(VYREC[i_ - 2])
    return dict(starts=torch.tensor(np.asarray(starts), device=DEV), car=f32(s["car"]), buf=f32(s["buf"]),
                a_act=f32(s["a_act"]), prev2=f32(cars[:, -3]), prev1=f32(cars[:, -2]), U=f32(np.asarray(U)[:, PRE:]))


# v_y: MS_VYOUT=1: the MLP also corrects v_y during the rollout (6th output, trained only through the other states).
# MS_VY0=1: training starts from the current observation only (v_y is not observed: 0) + penalized residual, not from the Pacejka
# pre-roll. With MS_START the residual comes from the start network, also at test time; with MS_OFF it is free per training window
# and validation / evaluation start from the pre-roll v_y (stands for the filter on the car). MS_VYL: v_y level [m/s] of the penalty
VYOUT, VY0 = os.environ.get("MS_VYOUT") == "1", os.environ.get("MS_VY0") == "1"
VYL, VYS, INNER = float(os.environ.get("MS_VYL", 0.25 if VY0 else 0.1)), 0.05, int(os.environ.get("MS_INNER", 0))
# MS_POSE, MLP: joint = yaw rate, v_x (, v_y) and heading, dx, dy from one network (as always) | none = no correction of
# heading, dx, dy (the pose follows from the corrected velocities only)
POSE = os.environ.get("MS_POSE", "joint")
NOINIT = os.environ.get("MS_NOINIT") == "1"           # no one-step fit before the multi-step training (its data use the pre-roll v_y)


def vy_zero(W):
    W = dict(W)
    for k in ("car", "prev1", "prev2"):
        W[k] = W[k].clone(); W[k][:, 2] = 0.0
    return W


def tfeats(car, step):
    return torch.cat([car[:, SIt], CMD[step]], 1)


def apply_after(car_next, car_k, corr):
    th0 = car_k[:, 3]
    th = car_next[:, 3] + corr[:, 2]
    x = car_next[:, 6] + torch.cos(th0) * corr[:, 3] - torch.sin(th0) * corr[:, 4]
    y = car_next[:, 7] + torch.sin(th0) * corr[:, 3] + torch.cos(th0) * corr[:, 4]
    vy = car_next[:, 2:3] + corr[:, 5:6] if corr.shape[1] == 6 else car_next[:, 2:3]
    return torch.cat([(car_next[:, 0] + corr[:, 0])[:, None], (car_next[:, 1] + corr[:, 1])[:, None], vy,
                      th[:, None], torch.cos(th)[:, None], torch.sin(th)[:, None], x[:, None], y[:, None],
                      car_next[:, 8:]], 1)


# ---------------------------------------------------------------------------------------------- model wrappers
def mx(lag):
    return torch.cat([MX.repeat(lag), MY]) if CTXL else MX.repeat(lag)


class Wrap(torch.nn.Module):
    """forward(hist, step, eps) -> (residual in physical units, epistemic value per row)."""
    lag, kind = 3, ""

    def setup(self, n, Xmem):
        self.xm, self.xs, self.ym, self.ys = f32(n.xm), f32(n.xs), f32(n.ym), f32(n.ys)
        self.Xmem = (f32(Xmem) - self.xm) / self.xs if Xmem is not None else None
        self.mask = None

    def xn(self, hist, step):
        f = [tfeats(hist[-self.lag + j], step - (self.lag - 1) + j) for j in range(self.lag)]
        if CTXL:
            f.append(self.ctx)
        x = torch.cat(f, 1)
        if getattr(self, "flip", None) is not None:
            x = torch.where(self.flip[:, None], x * mx(self.lag), x)
        return (x - self.xm) / self.xs


class TCAD(Wrap):
    kind = "cad"

    def __init__(self, cad, dist, Xmem, Ymem, tmem):
        super().__init__()
        self.enc, self.T, self.dist, self.ov = cad.enc, cad.T, dist, getattr(cad, "ov", None)
        self.setup(cad.n, Xmem)
        self.V, self.t_mem = f32(cad.n.y(Ymem)), torch.tensor(tmem, device=DEV)

    def prep(self):
        """Memory keys and density depend only on the weights: computed once per rollout (same values as per step)."""
        Km = self.enc(self.Xmem)
        if self.ov is not None:                            # as networks.LLD: 1 + kernel sum over keys > S rows away
            with torch.no_grad():
                kk = torch.exp(-torch.cdist(Km, Km) / self.T)
                kk = kk * ((self.t_mem[:, None] - self.t_mem[None, :]).abs() > self.ov).float()
                if getattr(self, "memsel", None) is not None:
                    kk = kk * self.memsel[None, :].float()
                dens = 1.0 + kk.sum(-1)
            self._cache = (Km, dens)
            return
        kk = torch.exp(-torch.cdist(Km, Km) / self.T)
        if getattr(self, "memsel", None) is not None:      # only the selected memory (multi-step training)
            kk = kk * self.memsel[None, :].float()
        dens = kk.sum(-1).clamp_min(1.0)                   # with gradient, as models.CAD.fit
        self._cache = (Km, dens)

    def forward(self, hist, step, eps):
        q = self.enc(self.xn(hist, step))
        if getattr(self, "_cache", None) is not None:
            Km, dens = self._cache
        else:
            Km = self.enc(self.Xmem)
            with torch.no_grad():
                dens = torch.exp(-torch.cdist(Km, Km) / self.T).sum(-1).clamp_min(1.0)
        kern = torch.exp(-torch.cdist(q, Km) / self.T)
        if self.mask is not None:
            tm = self.t_mem[None, :]
            kern = kern * ((tm < self.mask[:, :1]) | (tm > self.mask[:, 1:])).float()
        if getattr(self, "memsel", None) is not None:
            kern = kern * self.memsel[None, :].float()
        if getattr(self, "debug", False):
            self._last_kern = kern.detach()
        n_soft = kern.sum(-1)
        w = kern / dens[None, :]
        w = w / w.sum(-1, keepdim=True).clamp_min(1e-12)
        mu = w @ self.V
        v = (w @ (self.V ** 2) - mu ** 2).clamp_min(0)
        if eps is None:
            yn = mu
        elif self.dist == "gauss":
            yn = mu + torch.sqrt(v * (1.0 + 1.0 / n_soft.clamp_min(1.0))[:, None] + 1e-4) * eps
        else:
            nu = (n_soft.detach() - 5.0).clamp_min(5.0)
            u = torch.distributions.Gamma(nu / 2, nu / 2).rsample()
            yn = mu + torch.sqrt(v + 1e-4) * eps / torch.sqrt(u)[:, None]
        return yn * self.ys + self.ym, 1.0 / n_soft.clamp_min(1e-12)


class TLLD(Wrap):
    """lldcad.LLDCAD (networks.LLD, Student-t, full covariance), evaluation only."""
    kind = "cad"

    def __init__(self, m):
        super().__init__()
        self.m = m
        self.setup(m.n, None)

    def forward(self, hist, step, eps):
        m = self.m
        with torch.no_grad():
            q = m.enc(self.xn(hist, step))
            valid = torch.ones(len(q), len(m.K), dtype=torch.bool, device=DEV)
            dist, n_soft = m._dist(q, m.K, m.V, m.dens, valid)
            if eps is None:
                yn = dist.loc
            else:
                if not m.student_t:                            # Gaussian LLD
                    yn = dist.loc + (dist.scale_tril @ eps[..., None])[..., 0]
                    return yn * self.ys + self.ym, 1.0 / n_soft.clamp_min(1e-12)
                u = torch.distributions.Gamma(dist.df / 2, dist.df / 2).sample()
                yn = dist.loc + (dist.scale_tril @ eps[..., None])[..., 0] / torch.sqrt(u)[:, None]
        return yn * self.ys + self.ym, 1.0 / n_soft.clamp_min(1e-12)


class TLLDms(Wrap):
    """lldcad.LLDCAD (networks.LLD functions: T 0.1, 1 + kernel sum over keys > S rows away as density, key weights,
    weighted covariance, Gaussian x (1 + 1/n) or Student-t) with gradients, for multi-step training and evaluation.
    Memory = all given transitions; during multi-step training masked by self.mask (+-2 s) and self.memsel."""
    kind = "cad"

    def __init__(self, lld, Xmem, Ymem, tmem):
        super().__init__()
        self.lld, self.enc = lld, lld.enc
        self.dist = "t" if lld.student_t else "gauss"
        self.setup(lld.n, Xmem)
        self.Xall, self.Vall, self.tall = self.Xmem, f32(lld.n.y(Ymem)), torch.tensor(tmem, device=DEV)
        self.lag = CAD_LAG
        if HEADS:                                          # start: the shared embedding copied for each output
            assert LC.BANK == 0, "CAD_HEADS needs CAD_BANK=0"
            last = self.enc[-1]
            new = torch.nn.Linear(last.in_features, P_OUT * last.out_features).to(DEV)
            with torch.no_grad():
                new.weight.copy_(last.weight.repeat(P_OUT, 1)), new.bias.copy_(last.bias.repeat(P_OUT))
            self.enc = torch.nn.Sequential(*list(self.enc)[:-1], new)
        if SHRINK:
            self.log_n0 = torch.nn.Parameter(torch.log(torch.tensor(float(SHRINK), device=DEV)))
        self.rebuild(None)

    @torch.no_grad()
    def rebuild(self, allowed):
        """memory = the key bank (HWM_MEMORY_BANK_SIZE, densest-key eviction, lldcad.build_bank) of the allowed
        transitions (bool over all; None: all), with the current encoder"""
        idx = torch.arange(len(self.Xall), device=DEV) if allowed is None else torch.nonzero(allowed)[:, 0]
        bk = idx[LC.build_bank(self.enc(self.Xall[idx]), self.tall[idx], S=self.lld.S)]
        self.Xmem, self.V, self.t_mem = self.Xall[bk], self.Vall[bk], self.tall[bk]
        self._dens = None

    def emb(self, x):                                      # (5, N, d), heads only
        return self.enc(x).view(len(x), P_OUT, -1).transpose(0, 1)

    def prep_heads(self):
        Km = self.emb(self.Xmem)
        train = torch.is_grad_enabled()                    # training: density (no gradient) only every DENS_EVERY-th step
        self._dn = getattr(self, "_dn", -1) + 1 if train else getattr(self, "_dn", -1)
        old = getattr(self, "_dens", None)
        if train and old is not None and old.shape[1] == Km.shape[1] and self._dn % DENS_EVERY:
            self._cache = (Km, old)
            return
        with torch.no_grad():
            far = ((self.t_mem[:, None] - self.t_mem[None, :]).abs() > self.lld.S).float()
            if self.memsel is not None:
                far = far * self.memsel[None, :].float()
            dens = torch.stack([1.0 + (torch.exp(-torch.cdist(k, k) / LC.T) * far).sum(1) for k in Km])
        self._dens = dens if train else old
        self._cache = (Km, dens)

    def forward_heads(self, hist, step, eps):
        if getattr(self, "_cache", None) is None:
            self.prep_heads()
        Km, dens = self._cache
        kern = torch.exp(-torch.cdist(self.emb(self.xn(hist, step)), Km) / LC.T)                     # (5, B, M)
        if self.mask is not None:
            tm = self.t_mem[None, :]
            kern = kern * ((tm < self.mask[:, :1]) | (tm > self.mask[:, 1:])).float()
        if self.memsel is not None:
            kern = kern * self.memsel.float()
        n = kern.sum(-1).T                                                                          # (B, 5)
        w = kern / dens[:, None]
        w = w / w.sum(-1, keepdim=True).clamp_min(1e-12)
        yn = mu = torch.einsum("obm,mo->bo", w, self.V)
        if eps is not None:                                # C_oo' = sum_j sqrt(w^o_j w^o'_j) e_jo e_jo' : positive semidefinite
            r = torch.sqrt(w).permute(1, 2, 0) * (self.V[None] - mu[:, None])
            L = torch.linalg.cholesky(r.transpose(1, 2) @ r + 1e-4 * torch.eye(P_OUT, device=DEV))
            nu = (n.min(1).values.detach() - 5.0).clamp_min(5.0)
            u = torch.distributions.Gamma(nu / 2, nu / 2).rsample() if self.dist == "t" else torch.ones(len(mu), device=DEV)
            yn = mu + (L @ eps[..., None])[..., 0] / torch.sqrt(u)[:, None]
        if SHRINK:
            yn = yn - (1.0 - n / (n + torch.exp(self.log_n0))) * (mu + self.ym / self.ys)
        return yn * self.ys + self.ym, 1.0 / n.mean(1).clamp_min(1e-12)

    memsel = None

    def prep(self):
        if HEADS:
            return self.prep_heads()
        Km = self.enc(self.Xmem)
        if LC.DENS_OLD:                                    # ablation: the earlier density (all keys, with gradient)
            self._cache = (Km, torch.exp(-torch.cdist(Km, Km) / LC.T).sum(-1).clamp_min(1.0))
            return
        with torch.no_grad():
            kk = torch.exp(-torch.cdist(Km, Km) / LC.T)
            kk = kk * ((self.t_mem[:, None] - self.t_mem[None, :]).abs() > self.lld.S).float()
            if getattr(self, "memsel", None) is not None:
                kk = kk * self.memsel[None, :].float()
            dens = 1.0 + kk.sum(-1)
        self._cache = (Km, dens)

    def forward(self, hist, step, eps):
        if HEADS:
            return self.forward_heads(hist, step, eps)
        q = self.enc(self.xn(hist, step))
        if getattr(self, "_cache", None) is None:
            self.prep()
        Km, dens = self._cache
        valid = torch.ones(len(q), len(Km), dtype=torch.bool, device=DEV)
        if self.mask is not None:
            tm = self.t_mem[None, :]
            valid = valid & ((tm < self.mask[:, :1]) | (tm > self.mask[:, 1:]))
        if getattr(self, "memsel", None) is not None:
            valid = valid & self.memsel[None, :]
        if eps is None:                                    # mean only: networks' key weights and mean, no covariance
            w, n_soft, _ = self.lld.ops.key_weights(self.lld.ops.logits(q, Km, valid), dens)
            c = self.V.mean(0)
            yn = loc = w @ (self.V - c) + c
        else:
            dist, n_soft = self.lld._dist(q, Km, self.V, dens, valid)
            loc = dist.loc
            yn = dist.loc + (dist.scale_tril @ eps[..., None])[..., 0] if self.dist == "gauss" else dist.rsample()
        if SHRINK:                                         # mean towards the zero correction (= Pacejka) without data
            a = (n_soft / (n_soft + torch.exp(self.log_n0)))[:, None]
            yn = yn - (1.0 - a) * (loc + self.ym / self.ys)
        return yn * self.ys + self.ym, 1.0 / n_soft.clamp_min(1e-12)


class TMLP(Wrap):
    kind = "mlp"

    def __init__(self, mlp):
        super().__init__()
        self.net = mlp.net
        self.setup(mlp.n, None)
        cols = [2 + 6 * j for j in range(self.lag)]
        with torch.no_grad():
            if VY0:                                        # v_y inputs: fixed scale, no influence at the start of the training
                self.xm[cols], self.xs[cols] = 0.0, VYL
                self.net[0].weight[:, cols] = 0.0
            if NOINIT:
                torch.manual_seed(SEED)
                for l in self.net:
                    if isinstance(l, torch.nn.Linear):
                        l.reset_parameters()
                self.net[-1].weight.zero_()
                self.net[-1].bias.copy_(-self.ym / self.ys)      # zero correction = Pacejka
            if VYOUT:
                old = self.net[-1]; new = torch.nn.Linear(old.in_features, 6).to(DEV)
                new.weight.zero_(), new.bias.zero_(); new.weight[:5], new.bias[:5] = old.weight, old.bias
                self.net[-1] = new
                self.ys, self.ym = torch.cat([self.ys, f32([VYS])]), torch.cat([self.ym, f32([0.0])])
            self.ispose = torch.tensor([False, False, True, True, True, False][:len(self.ys)], device=DEV)

    def forward(self, hist, step, eps):
        x = self.xn(hist, step)
        yn = self.net(x)
        y = yn * self.ys + self.ym
        if POSE == "none":
            y = torch.where(self.ispose, torch.zeros_like(y), y)
        return y, torch.zeros(len(yn), device=DEV)


class TStack(TLLDms):
    """CAD on top of a trained MLP: correction of Pacejka = MLP + CAD. The memory values are the one-step residuals that
    the MLP leaves; without similar transitions the learned shrinkage gives back the MLP alone. v_y is corrected by the MLP only."""

    def __init__(self, mlp, lld, Xmem, Yleft, tmem):
        super().__init__(lld, Xmem, Yleft, tmem)
        self.mlp = mlp

    def forward(self, hist, step, eps):
        a, _ = self.mlp(hist, step, None)
        b, e = super().forward(hist, step, eps)
        return a + torch.nn.functional.pad(b, (0, a.shape[1] - b.shape[1])), e


@torch.no_grad()
def mlp_onestep(mlp, X):
    """the MLP's correction (5 outputs) at the transitions X (physical units, last 3 states)"""
    yn = mlp.net((f32(X) - mlp.xm) / mlp.xs)
    return (yn * mlp.ys + mlp.ym)[:, :5].cpu().numpy()


class TGP(Wrap):
    kind = "gp"
    lag = 2

    def __init__(self, gp):
        super().__init__()
        self.gp = gp
        self.setup(gp.n, None)

    def forward(self, hist, step, eps):
        f = torch.cat([tfeats(hist[-2], step - 1), tfeats(hist[-1], step)], 1).cpu().numpy()
        mu, var = self.gp.predict(f)
        g = self.gp
        Q = Mo._t(g.n.x(f), torch.float64)
        ep = []
        with torch.no_grad():
            for (ls, sf2, sn2), L in zip(g.params, g.L):
                Ks = g._k(Q, g.X, ls, sf2)
                v = torch.cholesky_solve(Ks.T, L)
                ep.append(((sf2 - (Ks * v.T).sum(-1)).clamp_min(0) / sf2).sqrt())
        e = torch.stack(ep, -1).mean(-1).float().to(DEV)
        mu, var = f32(mu), f32(var)
        out = mu if eps is None else mu + torch.sqrt(var.clamp_min(0)) * eps
        return out, e


# ---------------------------------------------------------------------------------------------- rollouts, training
def _phys(car_k, buf, a_act, u, corr):
    car, buf, a_act = G.step(car_k, buf, a_act, u)
    return apply_after(car, car_k, corr), buf, a_act


# fused (torch.compile) ground step + correction: same arithmetic, ~100k small kernel launches per training step fused
torch._dynamo.config.recompile_limit = 64
import torch._inductor.config  # noqa: E402
torch._inductor.config.compile_threads = 1      # no pool of 32 compile workers per run (0.4 GB each at the start)
PHYS = torch.compile(_phys, dynamic=False) if os.environ.get("COMPILE", "1") == "1" else _phys


START = float(os.environ.get("MS_START", 0))      # lambda > 0: learned start correction, a small network of the last states and commands
#   (the model's inputs) predicts an offset of the start state in noise levels, used in training AND evaluation; penalty lambda |offset|^2


START_LR = float(os.environ.get("MS_START_LR", 0))


def add_start(model, nin):
    if START:
        torch.manual_seed(SEED + 1000)
        model.start = torch.nn.Sequential(torch.nn.Linear(nin, 32), torch.nn.ReLU(), torch.nn.Linear(32, 6)).to(DEV)
        torch.nn.init.zeros_(model.start[2].weight), torch.nn.init.zeros_(model.start[2].bias)
    return model


def start_corr(model, hist, st):
    """the last 3 states moved by the predicted offset (r, v_x, v_y, heading, and x, y in the car frame)"""
    m = getattr(model, "mlp", model)                      # CAD on top of an MLP: the start network belongs to the MLP
    o = 4 * torch.tanh(m.start(m.xn(hist, st)) / 4)
    model.pen, model.last_off = (o ** 2).sum(-1), o.detach()
    d = o * SIG6
    c, s_ = torch.cos(hist[-1][:, 3]), torch.sin(hist[-1][:, 3])
    d = torch.cat([d[:, :4], (c * d[:, 4] - s_ * d[:, 5])[:, None], (s_ * d[:, 4] + c * d[:, 5])[:, None]], 1)
    return [put(h, d) for h in hist]


def predict(model, hist, step, eps, fl=None):
    """model(hist, step, eps), or its mirror image for the windows fl (SYM=aug), or the mean of both (SYM=hard)"""
    if SYM == "hard" and model.kind == "mlp":
        model.flip = None
        a, e = model(hist, step, eps)
        model.flip = torch.ones(len(step), dtype=torch.bool, device=DEV)
        b, _ = model(hist, step, eps)
        model.flip = None
        return 0.5 * (a + b * MY), e
    if fl is None:
        return model(hist, step, eps)
    model.flip = fl
    a, e = model(hist, step, eps)
    model.flip = None
    return torch.where(fl[:, None], a * MY, a), e


def rollout(model, W, H, Ks, sample=True, mask=False):
    rep = lambda a: a.repeat_interleave(Ks, 0)             # noqa: E731
    car, buf, a_act = rep(W["car"]), rep(W["buf"]), rep(W["a_act"])
    hist = [rep(W["prev2"]), rep(W["prev1"]), car]
    st = rep(W["starts"])
    model.mask = torch.stack([st - MASK, st + H + MASK], 1) if mask else None   # as at test: nothing within 2 s
    if hasattr(model, "prep"):
        model.prep()
    if CTXL:
        model.ctx = CTX[st]
    fl = getattr(model, "winflip", None)
    if getattr(getattr(model, "mlp", model), "start", None) is not None:
        hist = start_corr(model, hist, st)
        car = hist[-1]
    out, epi = [car], []
    for k in range(H):
        eps = torch.randn(len(st), P_OUT, device=DEV) if sample else None
        corr, e = predict(model, hist, st + k, eps, fl)
        car, buf, a_act = PHYS(hist[-1], buf, a_act, rep(W["U"][:, k]), corr)
        hist = hist[1:] + [car]
        out.append(car)
        epi.append(e)
    model.mask = None
    model._cache = None
    return torch.stack(out, 1), torch.stack(epi, 1)


VCAP = float(os.environ.get("MS_VCAP", 50.0))   # validation loss of a diverged window (CRPS windows: 1-5); squared error at long horizons needs a larger cap


def causal_windows(model, starts, h):
    """windows(starts, h) without measurements after the start: with VX_SHIFT = L the speed is known up to row i - L; the model
    carries it (and v_y) to i over the L known commands, yaw rate / heading / position are reset to their measurements."""
    W = windows(starts, h)
    if VY0 and START:
        W = vy_zero(W)
    if SOLVE and model.kind != "none":
        return past_start(model, W)
    if not VX_SHIFT:
        return W
    P = windows(np.asarray(starts) - VX_SHIFT, VX_SHIFT); st = P["starts"]
    model.mask = None
    model._cache = None
    hist, buf, a_act = [P["prev2"], P["prev1"], P["car"]], P["buf"], P["a_act"]
    with torch.no_grad():
        for k in range(VX_SHIFT):
            if CTXL:
                model.ctx = CTX[st]
            corr, _ = predict(model, hist, st + k, None)
            car, buf, a_act = PHYS(hist[-1], buf, a_act, P["U"][:, k], corr)
            car = car.clone(); z = REC[st + k + 1]
            car[:, 0], car[:, 3], car[:, 6], car[:, 7] = z[:, 0], z[:, 2], z[:, 3], z[:, 4]
            car[:, 4], car[:, 5] = torch.cos(z[:, 2]), torch.sin(z[:, 2])
            hist = hist[1:] + [car]
    model._cache = None
    return dict(W, car=hist[-1], prev1=hist[-2], prev2=hist[-3], buf=buf, a_act=a_act)


# MS_SOLVE = lambda > 0: no start network. Training: at every training step the start offset of each window (noise
# levels, 6 values) is solved anew, argmin of  rollout loss + lambda |offset|^2  for the current model (Gauss-Newton from 0, finite
# differences in one batch, then fixed; at the minimum the gradient for the model needs no derivative of the offset). Validation and
# test: the same over the past only: the start state PAST steps ago is solved from the measurements since (errors in noise levels x
# PASTW^0.5, penalty |offset|^2) and rolled forward to now. PASTM: full = the rolled state | vy = its v_y, the rest as measured now.
SOLVE, SOLVE_IT = float(os.environ.get("MS_SOLVE", 0)), int(os.environ.get("MS_SOLVE_IT", 2))
PAST, PASTW, PASTM = int(os.environ.get("MS_PAST", 10)), float(os.environ.get("MS_PASTW", 0.1)), os.environ.get("MS_PASTM", "vy")


def state_err(t, y):
    """(B, 10) predicted car states - (B, 5) measurements: yaw rate, v_x, heading, x, y"""
    dth = t[:, 3] - y[:, 2]
    return torch.stack([t[:, 0] - y[:, 0], t[:, 1] - y[:, 1], torch.atan2(torch.sin(dth), torch.cos(dth)), t[:, 6] - y[:, 3], t[:, 7] - y[:, 4]], 1)


@torch.no_grad()
def solve_offsets(model, W, H, ks, sc, lam, iters, mask):
    """argmin_o sum_k |state error at step k / sc|^2 + lam |o|^2 per window; Gauss-Newton with step halving. Returns (o, objective at 0, at o)"""
    n, hd = len(W["starts"]), 0.3
    E = torch.cat([torch.zeros(1, 6, device=DEV), hd * torch.eye(6, device=DEV)])                       # base point and 6 shifted ones
    W7 = {k: v.repeat_interleave(7, 0) for k, v in W.items()}

    def res(o):                                            # (n, 7, 5 len(ks)) errors at o and at o + hd e_j
        d = (o[:, None] + E[None]).reshape(-1, 6) * SIG6
        V = dict(W7)
        for k in ("car", "prev1", "prev2"):
            V[k] = put(W7[k], d)
        tr = rollout(model, V, H, 1, sample=False, mask=mask)[0]
        return torch.cat([state_err(tr[:, k], REC[V["starts"] + k]) / sc for k in ks], 1).reshape(n, 7, -1).double()

    o = torch.zeros(n, 6, device=DEV)
    best, fbest, f0, eye, rb, Jb = o.clone(), None, None, torch.eye(6, device=DEV, dtype=torch.float64), None, None
    step = torch.zeros(n, 6, device=DEV)
    for it in range(iters + 1):
        R7 = res(o)
        r, J = R7[:, 0], ((R7[:, 1:] - R7[:, :1]) / hd).transpose(1, 2)                                  # (n, m), (n, m, 6)
        f = torch.nan_to_num((r ** 2).sum(1) + lam * (o.double() ** 2).sum(1), nan=1e12, posinf=1e12)
        if it == 0:
            f0, fbest, rb, Jb, acc = f, f.clone(), r.clone(), J.clone(), torch.ones(n, dtype=torch.bool, device=DEV)
        else:
            acc = f < fbest
            fbest = torch.where(acc, f, fbest); best = torch.where(acc[:, None], o, best)
            rb = torch.where(acc[:, None], r, rb); Jb = torch.where(acc[:, None, None], J, Jb)
        if it == iters:
            break
        ok = torch.isfinite(Jb).all(2).all(1) & torch.isfinite(rb).all(1)
        Jn, rn = torch.where(ok[:, None, None], Jb, 0.0), torch.where(ok[:, None], rb, 0.0)
        gn = -torch.linalg.solve(Jn.transpose(1, 2) @ Jn + lam * eye, ((Jn.transpose(1, 2) @ rn[..., None])[..., 0] + lam * best.double())[..., None])[..., 0]
        step = torch.where(acc[:, None], gn.float(), 0.3 * step)                                        # rejected: a shorter step
        o = (best + step).clamp(-6, 6)
    return best, f0, fbest


def past_start(model, W, P=None):
    """start states of W from the measurements up to the start only (see MS_SOLVE); P: cached windows(starts - PAST, PAST)"""
    st = W["starts"]
    if P is None:
        P = past_windows(st)
    n = len(st)
    good = P["good"]; P = {k: v for k, v in P.items() if k != "good"}
    model._cache = None
    lam = 1.0 / PASTW
    out = []
    for i in range(0, n, 256):
        w = {k: v[i:i + 256] for k, v in P.items()}
        o, f0, f1 = solve_offsets(model, w, PAST, range(1, PAST + 1), SIG6[[0, 1, 3, 4, 5]], lam, 4, False)
        for k in ("car", "prev1", "prev2"):
            w[k] = put(w[k], o * SIG6)
        out.append(rollout(model, w, PAST, 1, sample=False)[0][:, -3:])
        model.past_o = o
    T = torch.cat(out)
    W2 = dict(W)
    for j, k in enumerate(("prev2", "prev1", "car")):
        a = T[:, j]
        if PASTM == "vy":                                  # everything measured as measured (also the 2 states before), v_y from the fit
            a = W[k].clone(); a[:, 2] = T[:, j, 2]
        W2[k] = torch.where((good & torch.isfinite(T).all(2).all(1))[:, None], a, W[k])
    model._cache = None
    return W2


def past_windows(st):
    s = st.cpu().numpy()
    P = vy_zero(windows(np.maximum(s - PAST, PRE + 3), PAST))
    P["good"] = torch.tensor([i - PAST > PRE + 3 and all(int(i) - k in valid for k in range(1, PAST + 4)) for i in s], device=DEV)
    return P


def crps(Xs, y, wrap=False):
    d1 = Xs - y[:, None]
    d2 = Xs[:, :, None] - Xs[:, None]
    if wrap:
        d1, d2 = torch.atan2(torch.sin(d1), torch.cos(d1)), torch.atan2(torch.sin(d2), torch.cos(d2))
    return d1.abs().mean(1) - 0.5 * d2.abs().mean((1, 2))


MS_LOSS = os.environ.get("MS_LOSS", "all")   # all: CRPS at every rollout step | final: at the last step only


# --- variants of the multi-step squared error, each independent; defaults = as before
PTS = [float(v) for v in os.environ.get("MS_PTS", "1").split(",")]      # rollout points in the loss, as fractions of the horizon
MS_SCALE = os.environ.get("MS_SCALE", "fixed")                          # fixed | noise: errors in units of the sensor noise (rescaled so
#                                    that the position keeps 0.1 m) | local: fixed, times the noise of the surrounding +-0.4 s / its median
OFF = float(os.environ.get("MS_OFF", 0))                                # lambda > 0: every training window has its own start offset, with the
#                                    penalty lambda sum (offset / noise level)^2; validation and evaluation start from the measurement


def _noise():
    """white-noise level of r, v_x, heading, x, y from second differences (robust), on the training rows; local ratio per row"""
    Z = np.stack([rec["r"], rec["vx"], rec["th"], rec["x"], rec["y"]], 1)
    d = np.zeros_like(Z); d[1:-1] = Z[2:] - 2 * Z[1:-1] + Z[:-2]; d[:, 2] = np.angle(np.exp(1j * d[:, 2]))
    ok = pool[np.any(col_sel, 0)]; ok = ok[np.isin(ok - 1, ok) & np.isin(ok + 1, ok)]
    sg = 1.4826 * np.median(np.abs(d[ok]), 0) / np.sqrt(6)
    k = np.ones(21) / 21; loc = np.stack([np.sqrt(np.convolve(np.minimum(np.abs(d[:, j]), 20 * sg[j]) ** 2, k, "same") / 6) for j in range(5)], 1)
    return sg, np.clip(loc / np.median(loc[ok], 0), 0.5, 4.0)


_sg, _ratio = _noise()
SIG6 = torch.tensor(np.r_[_sg[:2], VYL, _sg[2:]], device=DEV, dtype=torch.float32)       # r, v_x, v_y (not measured: 0.1), heading, x, y
RATIO = torch.tensor(_ratio, device=DEV, dtype=torch.float32)
IX6 = torch.tensor([0, 1, 1, 2, 3, 4], device=DEV)


def put(car, off):
    """car state (B, 10) moved by off (B, 6): yaw rate, v_x, v_y, heading, x, y"""
    th = car[:, 3] + off[:, 3]
    return torch.cat([car[:, :3] + off[:, :3], th[:, None], torch.cos(th)[:, None], torch.sin(th)[:, None], car[:, 6:8] + off[:, 4:], car[:, 8:]], 1)


SCALE = torch.tensor([0.3, 0.2, 0.05, 0.1, 0.1], device=DEV)    # yaw rate, v_x, heading, x, y (as in the CRPS loss)
VXW = torch.tensor([1.0, float(os.environ.get("MS_VXW", 1)), 1.0, 1.0, 1.0], device=DEV)   # MS_VXW=0: no loss on the (lagging) v_x
NU = 5.0                                                          # Student-t NLL: degrees of freedom (the CAD-t floor)
K_NLL = 32          # samples for the final-state NLL (full 5 x 5 covariance)


def final_loss(model, W, H, per_window):
    """MS_LOSS final_mse: squared error of the expected-value rollout's last state. final_nll: NLL of the last
    state under a 5-d Gaussian (model.dist gauss) or Student-t (t, nu = NU) with the mean and full covariance of the
    errors of K_NLL sampled rollouts (yaw rate, v_x, heading (wrapped), x, y, each divided by SCALE)."""
    nll = MS_LOSS == "final_nll" and model.kind != "mlp"      # the MLP is deterministic: squared error
    if not nll:
        tr = rollout(model, W, H, 1, sample=False, mask=True)[0]
        L = 0.0
        for q in PTS:
            k = max(1, int(round(q * H))); t, y = tr[:, k], REC[W["starts"] + k]
            d = torch.stack([t[:, 0] - y[:, 0], t[:, 1] - y[:, 1], torch.atan2(torch.sin(t[:, 3] - y[:, 2]), torch.cos(t[:, 3] - y[:, 2])),
                             t[:, 6] - y[:, 3], t[:, 7] - y[:, 4]], 1)
            sc = SCALE if MS_SCALE != "noise" else SIG6[[0, 1, 3, 4, 5]] * 0.1 / SIG6[4:].mean()
            if MS_SCALE == "local":
                sc = sc * RATIO[W["starts"] + k]
            L = L + ((d / sc) ** 2 * VXW).sum(-1) / len(PTS)
            if VYSTATE:
                L = L + ((t[:, 2] - VYT[W["starts"] + k]) / 0.2) ** 2 / len(PTS)
        return L if per_window else L.mean()
    Ks = K_NLL if nll else 1
    tr = rollout(model, W, H, Ks, sample=nll, mask=True)[0][:, -1].reshape(len(W["starts"]), Ks, 10)
    y = REC[W["starts"] + H]
    p = torch.stack([tr[..., 0], tr[..., 1], tr[..., 3], tr[..., 6], tr[..., 7]], -1)        # (N, Ks, 5)
    d = p - y[:, None]
    dth = torch.atan2(torch.sin(d[..., 2]), torch.cos(d[..., 2]))       # wrapped heading error (no in-place op)
    d = torch.cat([d[..., :2], dth[..., None], d[..., 3:]], -1) / SCALE
    if not nll:
        L = (d[:, 0] ** 2).sum(-1)
    else:
        # full covariance: 5-d Gaussian / Student-t (nu = NU) with the samples' mean and
        # covariance of the error; NLL of the recorded state (error 0)
        mu = d.mean(1)
        c = d - mu[:, None]
        cov = c.transpose(1, 2) @ c / (d.shape[1] - 1) + 1e-4 * torch.eye(5, device=DEV)
        if model.dist == "gauss":
            L = -torch.distributions.MultivariateNormal(mu, covariance_matrix=cov).log_prob(torch.zeros_like(mu))
        else:
            scale = cov * (NU - 2.0) / NU              # scale matrix so that the Student-t has the samples' covariance
            tril = torch.linalg.cholesky(scale)
            L = -LC.N.MultivariateStudentT(loc=mu, scale_tril=tril, df=torch.full((len(mu),), NU, device=DEV)).log_prob(torch.zeros_like(mu))
    return L if per_window else L.mean()


def loss_fn(model, W, H, Ks, per_window=False):
    if MS_LOSS in ("final_mse", "final_nll"):
        return final_loss(model, W, H, per_window)
    tr = rollout(model, W, H, Ks, sample=Ks > 1, mask=True)[0][:, 1:].reshape(len(W["starts"]), Ks, H, 10)
    m = torch.stack([REC[W["starts"] + k + 1] for k in range(H)], 1)
    if MS_LOSS == "final":                  # loss on the last state only: one noisy observation per
        tr, m = tr[:, :, -1:], m[:, -1:]    # window instead of H, so the model fits the dynamics, not the noise
    L = (crps(tr[..., 0], m[..., 0]) / 0.3 + crps(tr[..., 1], m[..., 1]) / 0.2 + crps(tr[..., 3], m[..., 2], True) / 0.05
         + crps(tr[..., 6], m[..., 3]) / 0.1 + crps(tr[..., 7], m[..., 4]) / 0.1)      # (windows, steps)
    return L.mean(-1) if per_window else L.mean()


MS_STRIDE = int(os.environ.get("MS_STRIDE", 1))   # training window starts: every state (1) / every 2nd (2, before 2026-12-21)


def val_chunks(idx_sel, seed=0):
    """the 20 % held-out chunks of multi-step training (chunk = row // VCH), among the chunks with window starts"""
    trs = set(idx_sel.tolist())
    st = np.array([int(i) for i in idx_sel if all(int(i) + k in trs for k in range(-LAG, HM + 1))])
    ch = np.unique(st // VCH)
    vch = set(np.random.default_rng(seed).permutation(ch)[:max(1, len(ch) // 5)].tolist())
    return st, vch


def ms_train(model, params, idx_sel, Ks, steps=int(os.environ.get("MS_STEPS", 1500)), lr=3e-4, bs=48, seed=0, groups=None):
    """Multi-step training; windows inside the selected transitions, validation on 20 % of the chunks. The
    validation chunks are not in the memory during training and validation (no window retrieves their residuals);
    the training windows start at every MS_STRIDE-th state."""
    st, vch = val_chunks(idx_sel, seed)
    is_v = np.isin(st // VCH, list(vch))
    # training windows must not reach into validation chunks
    vrows = set(i for i in idx_sel.tolist() if i // VCH in vch)
    ok_t = np.array([not any(int(i) + k in vrows for k in range(-LAG, HM + 1)) for i in st])
    Wt, Wv = windows(st[~is_v & ok_t][::MS_STRIDE], HM), windows(st[is_v][::2], HM)
    if VY0:
        Wt = vy_zero(Wt)
        Wv = vy_zero(Wv) if START else Wv
    allowed = None
    if hasattr(model, "rebuild"):                         # key bank of the non-validation transitions
        allowed = ~torch.isin(model.tall // VCH, torch.tensor(sorted(vch), device=DEV))
        model.rebuild(allowed)
    elif hasattr(model, "t_mem"):
        model.memsel = ~torch.isin(model.t_mem // VCH, torch.tensor(sorted(vch), device=DEV))
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=MS_WD) if MS_WD else torch.optim.Adam(params, lr=lr)
    if groups:
        opt = torch.optim.Adam(groups)
    elif START and START_LR:                                 # the start network with its own learning rate
        ids = {id(q) for q in model.start.parameters()}
        opt = torch.optim.Adam([dict(params=[q for q in params if id(q) not in ids], lr=lr), dict(params=list(model.start.parameters()), lr=START_LR)])
    N = len(Wt["starts"])
    sub = lambda W, ix: {k: v[ix] for k, v in W.items()}   # noqa: E731
    offs, off_lr = torch.zeros(N, 6, device=DEV), 0.5 / (OFF + 6.0)     # start offsets of the training windows, in noise levels

    def batch_loss(b, H, so=None):
        W = sub(Wt, b)
        if START:
            L = loss_fn(model, W, H, Ks, per_window=True)
            return L + START * model.pen, None
        if SOLVE:                                          # offsets solved for this batch and the current model
            W = dict(W)
            for k in ("car", "prev1", "prev2"):
                W[k] = put(W[k], so * SIG6)
            return loss_fn(model, W, H, Ks, per_window=True) + SOLVE * (so ** 2).sum(-1), None
        if not OFF:
            return loss_fn(model, W, H, Ks, per_window=True), None
        p = offs[b].requires_grad_()
        sg = SIG6 * (RATIO[W["starts"]][:, IX6] if MS_SCALE == "local" else 1.0)
        for k in ("car", "prev1", "prev2"):
            W[k] = put(W[k], p * sg)
        return loss_fn(model, W, H, Ks, per_window=True) + OFF * (p ** 2).sum(-1), p

    Pv = past_windows(Wv["starts"]) if SOLVE else None
    stat = []

    def val():
        torch.manual_seed(123)
        with torch.no_grad():
            Lw = loss_fn(model, past_start(model, Wv, Pv) if SOLVE else Wv, HM, Ks, per_window=True)   # a diverged window counts as loss VCAP
            return torch.nan_to_num(Lw, nan=VCAP, posinf=VCAP).clamp(max=VCAP).mean().item()
    best, best_sd, best_it, bad = val(), {k: t.clone() for k, t in model.state_dict().items()}, 0, 0
    v0 = best
    for it in range(1, steps + 1):
        if allowed is not None and it % 50 == 0:          # bank with the current encoder (gym: refresh_embeddings)
            model.rebuild(allowed)
        H = min(HM, 12 + it * (HM - 12) // 750)                # curriculum: full horizon after 750 steps
        if allowed is not None and not LC.TRAIN_ON_ALL_ROWS:   # only windows starting at a bank row
            if it == 1 or it % 50 == 0:
                inb = torch.nonzero(torch.isin(Wt["starts"], model.t_mem))[:, 0]
            b = inb[torch.randint(len(inb), (bs,), generator=g).to(DEV)]
        else:
            b = torch.randint(N, (bs,), generator=g).to(DEV)
        if SYM == "aug":
            model.winflip = torch.rand(len(b), device=DEV) < 0.5
        for _ in range(INNER if OFF else 0):               # offsets first: a few steps on them alone
            Lw, p = batch_loss(b, H)
            g_ = torch.autograd.grad(torch.nan_to_num(Lw, nan=0.0, posinf=0.0).sum(), p)[0]
            offs[b] = (offs[b] - off_lr * torch.nan_to_num(g_).clamp(-10, 10)).clamp(-4, 4)
        so = None
        if SOLVE:
            ks = [max(1, int(round(q * H))) for q in PTS]
            so, f0, f1 = solve_offsets(model, sub(Wt, b), H, ks, SCALE * len(PTS) ** 0.5, SOLVE, SOLVE_IT, True)
            if it % 50 == 0:
                stat.append(torch.cat([so.pow(2).mean(0), f0.median()[None].float(), f1.median()[None].float()]))
        Lw, p = batch_loss(b, H, so)
        ok = torch.isfinite(Lw)
        if not ok.all():                                       # diverged windows: redo the batch without them
            if ok.sum() < 2:
                model.winflip = None
                continue
            b = b[ok]
            if SYM == "aug":
                model.winflip = model.winflip[ok]
            Lw, p = batch_loss(b, H, so[ok] if SOLVE else None)
            if not torch.isfinite(Lw).all():
                model.winflip = None
                continue
        loss = Lw.mean()
        model.winflip = None
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if p is not None:                                 # gradient step on the offsets of the windows in this batch
            offs[b] = (offs[b] - off_lr * (p.grad * len(b)).clamp(-10, 10)).clamp(-4, 4)
        if it % 50 == 0 and (H == HM or VAL_ALL):
            v = val()
            if v < best - 1e-4:
                best, best_sd, best_it, bad = v, {k: t.clone() for k, t in model.state_dict().items()}, it, 0
            elif H == HM:
                bad += 1
                if bad >= 8:
                    break
    model.load_state_dict(best_sd)
    model.memsel = None                                   # evaluation: the whole memory
    if allowed is not None:
        model.rebuild(None)
    if SOLVE and stat:
        q_ = torch.stack(stat)[-20:].mean(0).tolist()
        print("    solved start offsets, rms in noise levels (r, v_x, v_y, heading, x, y): " + " ".join(f"{v ** 0.5:.2f}" for v in q_[:6])
              + f"; median loss without / with offset {q_[6]:.3f} / {q_[7]:.3f}", flush=True)
    if OFF:
        print("    start offsets, rms in noise levels (r, v_x, v_y, heading, x, y): " + " ".join(f"{v:.2f}" for v in offs.pow(2).mean(0).sqrt().tolist()), flush=True)
    print(f"    multi-step: {N} train / {len(Wv['starts'])} validation windows, val CRPS {v0:.3f} -> {best:.3f} at it {best_it} (stopped {it})", flush=True)
    return dict(val_start=v0, val_best=best, best_it=best_it, stopped=it)


_last_model = [None]


def evaluate(model, tag):
    _last_model[0] = model
    out = {}
    with torch.no_grad():
        We = causal_windows(model, EVS, HE)
        tr, _ = rollout(model, We, HE, 1, sample=False)
        if getattr(getattr(model, "mlp", model), "start", None) is not None:     # does the correction find the lag? offset against v(i+2) - v(i)
            o = (model.last_off * SIG6).cpu().numpy(); s0 = We["starts"].cpu().numpy(); dv = rec["vx"][s0 + 2] - rec["vx"][s0]
            print("    start correction, rms in noise levels: " + " ".join(f"{v:.2f}" for v in np.sqrt((model.last_off ** 2).mean(0).cpu().numpy()))
                  + f"; v_x offset rms {np.sqrt((o[:, 1] ** 2).mean()):.3f} m/s, against v(i+2)-v(i): correlation {np.corrcoef(o[:, 1], dv)[0, 1]:.2f}, slope {np.polyfit(dv, o[:, 1], 1)[0]:.2f}", flush=True)
            if VY0:
                k_ = np.arange(-5, 6); P_ = np.linalg.pinv(np.stack([np.ones(11), k_ * DT, (k_ * DT) ** 2], 1))[1]; h_ = rec["th"][s0]
                vp = -np.sin(h_) * (rec["x"][s0[:, None] + k_] * P_).sum(1) + np.cos(h_) * (rec["y"][s0[:, None] + k_] * P_).sum(1)
                pre = windows(s0, 1)["car"][:, 2].cpu().numpy()
                print(f"    start v_y: predicted rms {o[:, 2].std():.3f} m/s (positions {vp.std():.3f}, Pacejka pre-roll {pre.std():.3f}); correlation with positions "
                      f"{np.corrcoef(o[:, 2], vp)[0, 1]:.2f}, with pre-roll {np.corrcoef(o[:, 2], pre)[0, 1]:.2f} (pre-roll with positions {np.corrcoef(pre, vp)[0, 1]:.2f})", flush=True)
        ex = torch.stack([REC[We["starts"] + k, 3] for k in range(HE + 1)], 1)
        ey = torch.stack([REC[We["starts"] + k, 4] for k in range(HE + 1)], 1)
        e = torch.hypot(tr[..., 6] - ex, tr[..., 7] - ey).cpu().numpy()
        e = np.where(np.isfinite(e), e, np.inf)                 # diverged rollouts (NaN) count as infinite error
        out["test_median_err"] = [float(np.median(e[:, int(round(t / DT))])) for t in (0.5, 1.0, 2.0)]
        out["diverged"] = float(np.mean(~np.isfinite(e[:, -1])))
        out["test_mean_err_2s"] = float(np.mean(np.minimum(e[:, -1], MEAN_CLIP)))   # diverged / far off: MEAN_CLIP
        Wl = causal_windows(model, STARTS, HE)
        mt, me = rollout(model, Wl, HE, 1, sample=False)
        out["mean"], out["mean_e"] = mt.cpu().numpy(), me.cpu().numpy()
        if model.kind != "mlp":
            torch.manual_seed(7)
            stt, se = rollout(model, Wl, HE, NS)
            out["samp"], out["samp_e"] = stt.cpu().numpy(), se.cpu().numpy()
        endp = out["mean"][:, -1, 6:8]
        tgt = np.stack([rec["x"][STARTS + HE], rec["y"][STARTS + HE]], 1)
        out["branch_err"] = float(np.hypot(*(endp - tgt).T).mean())
        for j, SJ in enumerate(EXTRA):                    # the same for the extra test segments
            Wj = causal_windows(model, SJ, HE)
            mt, me = rollout(model, Wj, HE, 1, sample=False)
            out[f"L{j}_mean"], out[f"L{j}_mean_e"] = mt.cpu().numpy(), me.cpu().numpy()
            if model.kind != "mlp":
                torch.manual_seed(7)
                stt, se = rollout(model, Wj, HE, NS)
                out[f"L{j}_samp"], out[f"L{j}_samp_e"] = stt.cpu().numpy(), se.cpu().numpy()
            endp = out[f"L{j}_mean"][:, -1, 6:8]
            out[f"L{j}_branch"] = float(np.hypot(*(endp - np.stack([rec["x"][SJ + HE], rec["y"][SJ + HE]], 1)).T).mean())
    print(f"  {tag:28s} diverged {out['diverged']:.1%} | loop {out['branch_err']:.2f} m | test median error 0.5/1/2 s: " + " / ".join(f"{v:.3f}" for v in out["test_median_err"]), flush=True)
    return out


