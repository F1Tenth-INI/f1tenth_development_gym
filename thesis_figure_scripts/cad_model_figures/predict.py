"""Data of the CAD chapter's figures: predictions of the fully trained residual models from EVERY control step of the test
stretch (stride 1), and one-step uncertainty parts on the same starts.   python predict.py NAME(gp|pac|cad_off_s0|mlp_off_s0: live-trained models after 10 min) OUT.npz
pos: predicted x, y at steps 0..50; e1: one-step error per output in units of the training residuals; n, al, ep: CAD's support and variances,
GP: posterior variance without noise and noise variance (all in units of the training residuals)."""
import os, sys, time
NAME, OUT = sys.argv[1], sys.argv[2]; sys.argv = ["x", "/tmp/chap"]; T0 = time.time()
exec(compile(open("core.py").read(), "core.py", "exec"), globals())
assert VYSTATE and START
ST = np.array([i for i in range(test_lo, test_hi) if all(i + k in valid for k in range(HE + 1)) and (i - LAG) in valid])
kf = lambda A, B, ls, sf2: sf2 * torch.exp(-0.5 * ((A / ls).pow(2).sum(1)[:, None] + (B / ls).pow(2).sum(1)[None] - 2 * (A / ls) @ (B / ls).T).clamp_min(0))
class GPMean(TGP):
    def q(self, hist, step): return Mo._t(self.gp.n.x(torch.cat([tfeats(hist[-2], step - 1), tfeats(hist[-1], step)], 1).cpu().numpy()), torch.float64)
    def forward(self, hist, step, eps):
        g = self.gp; Q = self.q(hist, step)
        return f32(g.n.y_inv(torch.stack([kf(Q, g.X, ls, sf2) @ a for (ls, sf2, _), a in zip(g.params, g.alpha)], -1).cpu().numpy())), torch.zeros(len(Q), device=DEV)
if NAME == "pac": m = type("P", (Wrap,), {"kind": "none", "forward": lambda self, h, s, e: (torch.zeros(len(h[-1]), 6, device=DEV), torch.zeros(len(h[-1]), device=DEV))})()
elif NAME == "gp":
    d = torch.load("trained_models/gp_s0_10min.pt", map_location=DEV, weights_only=False); g = Mo.GP.__new__(Mo.GP); g.X, g.params, g.alpha, g.L = d["X"], d["params"], d["alpha"], []
    g.n = Mo.Norm.__new__(Mo.Norm); vars(g.n).update(d["scales"]); m = GPMean(g); ys = np.asarray(g.n.ys)
else: m = torch.load("trained_models/cad_set_s0_600s.pt" if NAME == "cad_set" else f"trained_models/{NAME}_10min.pt", map_location=DEV, weights_only=False); m.memsel = None; ys = m.ys.cpu().numpy() if hasattr(m, "ys") else None
P, res = [], {}
with torch.no_grad():
    for i in range(0, len(ST), 250):
        m._cache = None; W = windows(ST[i:i + 250], HE); t = rollout(m, W, HE, 1, sample=False)[0]; P.append(t[..., [6, 7, 3, 0, 1, 2]].cpu().numpy())
P = np.concatenate(P); K_ = ST[:, None] + np.arange(HE + 1); R_ = REC.cpu().numpy(); e = np.hypot(P[..., 0] - R_[K_, 3], P[..., 1] - R_[K_, 4])
if NAME[:2] in ("gp", "ca"):                                                    # one-step error per output: yaw rate, v_x, heading, dx, dy (car frame), v_y
    j, th = ST + 1, R_[ST, 2]; dx, dy = P[:, 1, 0] - R_[j, 3], P[:, 1, 1] - R_[j, 4]; c, s = np.cos(th), np.sin(th)
    res["e1"] = np.stack([P[:, 1, 3] - R_[j, 0], P[:, 1, 4] - R_[j, 1], (P[:, 1, 2] - R_[j, 2] + np.pi) % (2 * np.pi) - np.pi, c * dx + s * dy, -s * dx + c * dy, P[:, 1, 5] - VYREC[j]], 1) / ys
    H1 = lambda i: (lambda W: (W, [W["prev2"], W["prev1"], W["car"]]))(windows(ST[i:i + 200], 1))
    with torch.no_grad():
        if NAME == "gp":
            Qs = torch.cat([m.q(h, W["starts"]) for W, h in map(H1, range(0, len(ST), 200))]); ep = []
            for ls, sf2, sn2 in g.params:
                KK = kf(g.X, g.X, ls, sf2); KK.diagonal().add_(sn2); L = torch.linalg.cholesky(KK); del KK
                ep.append(torch.cat([(sf2 - torch.linalg.solve_triangular(L, kf(g.X, q, ls, sf2), upper=False).pow(2).sum(0)).clamp_min(0) for q in Qs.split(1000)]).cpu().numpy()); del L
            res["ep"] = np.stack(ep, 1); res["al"] = np.broadcast_to(np.array([float(p[2]) for p in g.params]), res["ep"].shape)
        else:
            m._cache = None; m.mask = None; m.prep(); Km, dens = m._cache; N_, V_ = [], []                   # one embedding (Settings), key bank
            for i in range(0, len(ST), 200):
                W, h = H1(i); h = start_corr(m, h, W["starts"]); k = torch.exp(-torch.cdist(m.enc(m.xn(h, W["starts"])), Km) / LC.T); w = k / dens; w = w / w.sum(-1, keepdim=True).clamp_min(1e-12)
                mu = w @ m.V; N_.append(k.sum(-1, keepdim=True).expand(-1, P_OUT).cpu().numpy()); V_.append((w @ m.V ** 2 - mu ** 2).clamp_min(0).cpu().numpy() + 1e-4)
            res["n"], res["al"] = np.concatenate(N_), np.concatenate(V_); res["ep"] = res["al"] / res["n"]
np.savez(OUT, starts=ST, pos=P[..., :2].astype(np.float32), true=R_[K_][..., 3:5], e=e, t=rec["t_min"][ST] * 60, **res)
f = np.isin(ST, EVS); print(f"RES {NAME} {len(ST)} starts ({f.sum()} of {len(EVS)} EVS) mean error 0.5, 1, 2 s", e[:, [12, 25, 50]].mean(0).round(3), "EVS 2 s", e[f, 50].mean().round(3), f"{time.time() - T0:.0f} s", flush=True)
