"""Figure for the thesis: one closed lap of the test stretch; at every control step the positions that CAD, MLP and GP (trained on
the first 10 min) predict for 0.5, 1 and 2 s later, three panels side by side; the same lap (predicted positions) in all panels.   python lap_selection.py CAD_NAME MLP_NAME OUT.pdf
Lap: closed (heading +-2 pi, gap <= 0.08 m), no excluded rows; the one whose mean 2 s errors of the four models are closest to their test means (sum of absolute differences)."""
import os, sys, numpy as np
CADN, MLPN, OUTF = sys.argv[1:4]
os.environ.setdefault("DATA_LOOP_T0", "610.44"); exec(open("map_drawing.py").read())
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": 9})
D_ = {"CAD": np.load(f"predictions/{CADN}.npz"), "MLP": np.load(f"predictions/{MLPN}.npz"), "GP": np.load("predictions/gp.npz")}; PAC = np.load("predictions/pac.npz")
COL = {"CAD": "#0057ff", "MLP": "#ff7a00", "GP": "#00c2a0", "Pacejka": "#e6006f"}; DR = {**D_, "Pacejka": PAC}; ST = PAC["starts"]; pos = {int(s): i for i, s in enumerate(ST)}; th = np.unwrap(rec20["th"]); X, Y = rec["x"], rec["y"]
def at(d, T):                                                                    # predicted and recorded position T seconds after each start (linear between control steps)
    k = T / 0.04; a = int(k); f = k - a; b = min(a + 1, 50); return (1 - f) * d["pos"][:, a] + f * d["pos"][:, b], (1 - f) * d["true"][:, a] + f * d["true"][:, b]
E = {n: {T: np.hypot(*(lambda p, t: (p - t).T)(*at(d, T))) for T in (0.5, 1.0, 2.0)} for n, d in {**D_, "Pacejka": PAC}.items()}
m3 = np.mean([E[n][2.0] for n in D_], 0); laps = []
for i in ST:                                                                     # i .. j: the driven lap (+12 rows = 0.5 s), predictions for it start up to 50 rows earlier
    js = [j for j in range(i + 150, i + 230) if abs(abs(th[j + 12] - th[i + 12]) - 2 * np.pi) < 0.35 and np.hypot(X[j + 12] - X[i + 12], Y[j + 12] - Y[i + 12]) < 0.08] if i + 243 < len(X) else []
    if js:
        j = min(js, key=lambda j: np.hypot(X[j + 12] - X[i + 12], Y[j + 12] - Y[i + 12]))
        if all(k in pos for k in range(i - 38, j + 1)):
            m = {n: E[n][2.0][pos[i - 38]:pos[i - 38] + j - i + 1].mean() for n in E}; laps.append((i, j, np.mean([m[n] for n in D_]), sum(abs(m[n] - E[n][2.0].mean()) for n in E)))
L = np.array(laps); b = int(np.argmin(L[:, 3])); i, j = int(L[b, 0]), int(L[b, 1]); q = np.arange(pos[i], pos[i] + j - i)
print(f"{len(L)} closed laps, mean 2 s error {L[:, 2].min():.3f}-{L[:, 2].max():.3f}, test mean {m3.mean():.3f}; chosen row {i} t {i * .04:.1f} s, {(j - i) * .04:.2f} s, {j - i} steps, {L[b, 2]:.3f}, gap {np.hypot(X[j + 12] - X[i + 12], Y[j + 12] - Y[i + 12]):.2f}", 'sum of differences', L[b, 3].round(3), 'previous lap', L[L[:, 0] == 19611, 3].round(3))
for n in E: print(f"{n:8s} lap", " ".join(f"{E[n][T][q].mean():.3f}" for T in E[n]), "| all", " ".join(f"{E[n][T].mean():.3f}/{np.median(E[n][T]):.3f}" for T in E[n]))
yl = (yl[0], yl[1] + 0.25); W, H = xl[1] - xl[0], yl[1] - yl[0]; fw = 6.9; pw = fw / 3; fig, axs = plt.subplots(1, 3, figsize=(fw, pw * H / W + 0.62)); fig.subplots_adjust(0.003, 0.012, 0.997, 1 - 0.55 / (pw * H / W + 0.62), wspace=0.02)
rng = np.random.default_rng(0)
for ax, T in zip(axs, (0.5, 1.0, 2.0)):
    ax.contourf(gx, gy, wall_s, levels=[0.3, 2], colors=["#2b3440"], zorder=0.5); ax.contourf(gx, gy, track_s, levels=[0.5, 2], colors=["#eef2f7"], zorder=0.2)
    qT = np.array([pos[k] for k in range(i + 12 - int(T / 0.04), j + 13 - int(T / 0.04))])      # started T earlier: predictions for the same positions in every panel
    out_ = np.concatenate([at(DR[n], T)[0][qT] for n in DR]); print('outside view', int(((out_[:, 0] < xl[0]) | (out_[:, 0] > xl[1]) | (out_[:, 1] < yl[0]) | (out_[:, 1] > yl[1])).sum())); print(T, "s: mean error in the panel", {n: round(float(E[n][T][qT].mean()), 3) for n in E})
    pts = np.concatenate([at(DR[n], T)[0][qT] for n in DR]); c = np.concatenate([[COL[n]] * len(qT) for n in DR]); o = rng.permutation(len(pts))   # random drawing order: no model on top
    w = slice(i + 12, j + 13); ax.plot(X[w], Y[w], color="#111111", lw=1.3, zorder=3)
    ax.scatter(pts[o, 0], pts[o, 1], s=6.5, c=c[o], lw=0, zorder=4)
    ax.set_xlim(xl); ax.set_ylim(yl); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
    ax.set_title(f"{T:g} s ahead", fontsize=10.5, pad=3, fontweight="bold")
axs[0].plot([xl[0] + 0.35, xl[0] + 1.35], [yl[0] + 0.3] * 2, color="#333333", lw=1.4); axs[0].text(xl[0] + 0.85, yl[0] + 0.42, "1 m", ha="center", va="bottom", fontsize=8)
h = [Line2D([], [], color="#111111", lw=1.1, label="recorded path")] + [Line2D([], [], ls="", marker="o", ms=5.5, mec="none", color=COL[n], label={"CAD": "CAD", "MLP": "MLP residual", "GP": "GP residual", "Pacejka": "Pacejka alone"}[n]) for n in DR]
fig.legend(handles=h, loc="upper center", ncol=5, frameon=False, fontsize=9, handletextpad=0.5, handlelength=1.3, columnspacing=1.8, bbox_to_anchor=(0.5, 1.005)); fig.savefig(OUTF)
