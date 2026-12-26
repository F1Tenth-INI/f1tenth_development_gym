"""the correlation on the test part of the recording of the physical car: models after ten minutes (predictions/gp.npz, predictions/cad_set.npz), one line
through all points: least squares of log CAD (values above 1000 set to 1000) against log GP.   python plot_epistemic_correlation.py OUT"""
import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import spearmanr, theilslopes
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7})
g, c = np.load("predictions/gp.npz"), np.load("predictions/cad_set.npz"); assert (g["starts"] == c["starts"]).all(); x, y, t = (g["ep"] / g["al"]).mean(1), 1 / c["n"][:, 0], g["t"]
YM = 1e3; rho = spearmanr(x, y)[0]; b = (t // 10).astype(int); u = np.unique(b); ix = [np.flatnonzero(b == k) for k in u]; rng = np.random.default_rng(0)
B = [spearmanr(x[i], y[i])[0] for i in (np.concatenate([ix[j] for j in rng.integers(len(u), size=len(u))]) for _ in range(1000))]
s = rng.permutation(len(x))[:3000]; k, m = theilslopes(np.log10(y[s]), np.log10(x[s]))[:2]; ls = np.polyfit(np.log10(x), np.log10(np.minimum(y, YM)), 1)
top = [np.argsort(-v)[:len(v) // 10] for v in (x, y)]
print(len(x), "Spearman %.3f, 95%% %.2f-%.2f (blocks of 10 s: %d)" % (rho, *np.percentile(B, [2.5, 97.5]), len(u)), "above", int((y > YM).sum()), "share 1/n>1", (y > 1).mean(), "top-10% overlap", len(set(top[0]) & set(top[1])) / len(top[0]), "Theil-Sen", k, m, "least squares", ls, "y", np.percentile(y, [0, 5, 50, 95, 99]))
fig, a = plt.subplots(figsize=(4.3, 3.2), constrained_layout=True); a.scatter(x, np.minimum(y, YM), s=4, c="#257de0", alpha=0.25, lw=0, zorder=2, rasterized=True)
xl = np.array([x.min(), x.max()]); yl = 10 ** np.polyval(ls, np.log10(xl)); a.plot(xl, yl, color="#111111", lw=1.6, zorder=5)
a.set_xscale("log"); a.set_yscale("log"); a.set_ylim(0.8, 1.3 * YM); a.grid(color="#e8e8e8", lw=0.6); a.set_axisbelow(True); a.set_xlabel("GP: epistemic / aleatoric variance"); a.set_ylabel("CAD: epistemic / aleatoric variance (1/$n$)")
a.text(0.98, 0.04, f"rank correlation {rho:.2f}", transform=a.transAxes, ha="right", fontsize=9); fig.savefig(sys.argv[1], dpi=400)
