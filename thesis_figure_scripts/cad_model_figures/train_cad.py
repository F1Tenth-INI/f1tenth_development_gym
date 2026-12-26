"""CAD as in the gym Settings: one embedding, T = 0.1, 3000-key bank, no shrinkage; snapshot every 30 s. Otherwise train_mlp_gp.py:"""
"""Learning like on the live car with the recorded v_y: ONE model per run keeps learning while the recording plays (0-10 min)
and is scored every 30 s on the same held-out test stretch (after minute 10); t = 0 is Pacejka alone. Every second of driving the new
transitions are added and RATE gradient steps are made on random 1 s windows of everything seen so far (no validation set, no early
stopping, no restart). v_y: observed like the other states (VYSTATE=1: input, start value, 6th output, loss term). CAD: the memory grows by
every new transition. Models are saved at 1, 3, 5, 10 min. GP: exact, all transitions so far, at 1, 3, 5, 10 min; hyperparameters on at
most 3000 random points (300 Adam steps at each time, from scratch); saved without the Cholesky factors.
Fixed scales: inputs from the older IPZ53 recording (scales53_vy.npz), residuals from the first 10 s of driving (training starts then).
    python train_mlp_gp.py cad|mlp|gp OUT.npz          MS_START=0: no offset network"""
import os, sys, time
KIND, OUT = sys.argv[1], sys.argv[2]; sys.argv = ["x", "/tmp/live"]
exec(compile(open("core.py").read(), "core.py", "exec"), globals())
assert VYSTATE and not VY0 and not VYOUT and P_OUT == 6
RATE, SAVE = int(os.environ.get("ON_RATE", 5)), [60, 180, 300, 600]
Z = np.load("scales53_vy.npz"); torch.manual_seed(SEED); np.random.seed(SEED); T0 = time.time(); res = []
def norm(l):
    n = Mo.Norm.__new__(Mo.Norm); n.xm, n.xs, n.ym, n.ys = Z[f"xm{l}"], Z[f"xs{l}"], np.zeros(P_OUT), Yp[rec["t_min"][pool] * 60 < 10].std(0); return n
def score(m):
    e = []
    with torch.no_grad():
        m._cache = None
        for i in range(0, len(EVS), 250):
            W = windows(EVS[i:i + 250], HE); t = rollout(m, W, HE, 1, sample=False)[0]; s = W["starts"][:, None] + torch.arange(HE + 1, device=DEV)
            e.append(torch.hypot(t[..., 6] - REC[s, 3], t[..., 7] - REC[s, 4]).cpu().numpy())
        m._cache = None
    e = np.concatenate(e); return np.where(np.isfinite(e), e, np.inf)
def report(sec, n, e):
    f = e[:, -1]; r = (sec / 60, n, float(np.minimum(f, 5).mean()), float(np.median(f)), float(np.mean(~np.isfinite(f)))); res.append(r)
    print(f"RES {KIND} s{SEED} {r[0]:5.2f} min {n:6d} transitions  mean {r[2]:.3f} median {r[3]:.3f} max {f.max():.2f} diverged {r[4]:.4f}  ({time.time() - T0:.0f} s)", flush=True)
    np.savez(OUT, res=np.array(res), starts=EVS, **{k: v for k, v in ERR.items()})
ERR = {}; trow = rec["t_min"] * 60.0; X3, X2 = Xp[3], Xp[2]
print("RES", len(EVS), "test windows, first at minute", round(float(rec["t_min"][EVS[0]]), 3), "sum", int(EVS.sum()), flush=True)
if KIND == "gp":
    gen, n = np.random.default_rng(SEED), norm(2)
    kf = lambda A, B, ls, sf2: sf2 * torch.exp(-0.5 * ((A / ls).pow(2).sum(1)[:, None] + (B / ls).pow(2).sum(1)[None] - 2 * (A / ls) @ (B / ls).T).clamp_min(0))
    class GPMean(TGP):
        def forward(self, hist, step, eps):
            g = self.gp; Q = Mo._t(g.n.x(torch.cat([tfeats(hist[-2], step - 1), tfeats(hist[-1], step)], 1).cpu().numpy()), torch.float64)
            return f32(g.n.y_inv(torch.stack([kf(Q, g.X, ls, sf2) @ a for (ls, sf2, _), a in zip(g.params, g.alpha)], -1).cpu().numpy())), torch.zeros(len(Q), device=DEV)
    for sec in SAVE:
        k = np.flatnonzero(trow[pool] + 0.04 < sec); X, Y = Mo._t(n.x(X2[k]), torch.float64), Mo._t(n.y(Yp[k]), torch.float64); sub = torch.tensor(gen.permutation(len(k))[:3000], device=DEV)
        gp = Mo.GP.__new__(Mo.GP); gp.n, gp.X, gp.params, gp.L, gp.alpha = n, X, [], [], []; I = torch.eye(len(sub), dtype=torch.float64, device=DEV)
        import gpfit; HYP = gpfit.fit(X[sub], Y[sub], prev=globals().get('HYP'), seed=SEED)
        for p in range(P_OUT):
            with torch.no_grad():
                ls, sf2, sn2 = HYP[p]; KK = kf(X, X, ls, sf2); KK.diagonal().add_(sn2); L = torch.linalg.cholesky(KK); del KK
                gp.params.append((ls, sf2, sn2)); gp.alpha.append(torch.cholesky_solve(Y[:, p:p + 1], L)[:, 0]); del L
        torch.save(dict(X=gp.X, params=gp.params, alpha=gp.alpha, scales=vars(n), rows=pool[k]), OUT.replace(".npz", f"_{sec // 60}min.pt"))
        ERR[f"e_{sec}"] = score(GPMean(gp)); report(sec, len(k), ERR[f"e_{sec}"])
    sys.exit()
net = lambda i, h, o: [torch.nn.Linear(i, h), torch.nn.ReLU(), torch.nn.Linear(h, o)]                                  # noqa: E731
if KIND == "mlp":
    b = Mo.MLP(128, seed=SEED); b.n = norm(3); b.net = torch.nn.Sequential(torch.nn.Linear(X3.shape[1], 128), torch.nn.ReLU(), *net(128, 128, P_OUT)).to(DEV); m = TMLP(b)
else:
    b = LC.LLDCAD(CAD_D, CAD_HID, S=3, seed=SEED); b.n, b.p, b.ops = norm(3), P_OUT, LC._Ops(P_OUT).to(DEV); b.enc = torch.nn.Sequential(*net(X3.shape[1], CAD_HID, CAD_D)).to(DEV)
    m = TLLDms(b, X3, Yp, pool); XA, VA, tA = m.Xall, m.Vall, m.tall; bank = []   # rows in the key bank
add_start(m, X3.shape[1]); m.memsel = None; params = list(m.parameters()); ids = {id(q) for q in m.start.parameters()} if START else set()
opt = torch.optim.Adam([dict(params=[q for q in params if id(q) not in ids], lr=MS_LR)] + ([dict(params=list(m.start.parameters()), lr=START_LR)] if START else []))
S_ = set(pool.tolist()); st = np.array([i for i in pool.tolist() if all(i + k in S_ for k in range(-LAG, HM + 1))])
Wt = windows(st, HM); tend = trow[st] + (HM + 1) * 0.04; g = torch.Generator().manual_seed(SEED); it = skipped = 0
_pac = type("P", (Wrap,), {"kind": "none", "forward": lambda self, h, s, e: (torch.zeros(len(h[-1]), 6, device=DEV), torch.zeros(len(h[-1]), device=DEV))})()
def offer(new):
    """memory_manager._bank_offer: keys re-embedded with the current encoder; a new key enters while the bank is not full, afterwards only if its
    density is below that of the densest stored key, which it replaces (keys within S rows not counted)"""
    global bank
    if len(bank) + len(new) <= LC.BANK: bank += list(new); return
    with torch.no_grad():
        r = bank + list(new); Kc = m.enc(XA[r]); tt = tA[r]; kk = torch.exp(-torch.cdist(Kc, Kc) / LC.T); kk[(tt[:, None] - tt[None]).abs() <= 3] = 0.0; kk = kk.double().cpu().numpy()
    act = np.arange(len(bank)); d = None
    for c in range(len(bank), len(r)):
        if len(act) < LC.BANK: act = np.append(act, c); d = None; continue
        d = 1.0 + kk[np.ix_(act, act)].sum(1) if d is None else d; j = int(np.argmax(d)); n_in = 1.0 + kk[c, act].sum() - kk[c, act[j]]
        if 1.0 + kk[c, act].sum() < d[j]: d = d - kk[act, act[j]] + kk[act, c]; act[j] = c; d[j] = n_in
    bank = [r[a] for a in act]
ERR["e_0"] = score(_pac); report(0, 0, ERR["e_0"])
seen = 0
for sec in range(1, 601):
    nw, nm = int(np.searchsorted(tend, sec)), int(np.searchsorted(trow[pool] + 0.04, sec))
    if KIND == "cad" and nm > seen: offer(range(seen, nm)); seen = nm; bk = sorted(bank); m.Xmem, m.V, m.t_mem = XA[bk], VA[bk], tA[bk]; m._cache = None
    if nw >= 48 and sec >= 10:
        for _ in range(RATE):
            it += 1; H = min(HM, 12 + it * (HM - 12) // 750); ix_ = torch.randint(nw, (48,), generator=g).to(DEV)
            for _try in range(2):                                    # diverged windows: redo the batch without them
                L = loss_fn(m, {k: v[ix_] for k, v in Wt.items()}, H, 1, per_window=True); L = L + START * m.pen if START else L; ok = torch.isfinite(L)
                if ok.all() or ok.sum() < 2: break
                ix_ = ix_[ok]
            if not ok.all(): skipped += 1; continue
            opt.zero_grad(); L.mean().backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
    if sec % 30 == 0:
        full = (m.Xall, m.Vall, m.tall); m.Xall, m.Vall, m.tall = m.Xmem, m.V, m.t_mem; m._cache = None; torch.save(m, OUT.replace(".npz", f"_{sec}s.pt")); m.Xall, m.Vall, m.tall = full
        ERR[f"e_{sec}"] = score(m); report(sec, nm, ERR[f"e_{sec}"])
print("gradient steps", it, "skipped", skipped, "bank", len(bank), flush=True)
