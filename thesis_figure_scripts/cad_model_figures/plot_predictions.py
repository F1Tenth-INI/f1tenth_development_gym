"""Figure for the thesis: 2 x 2 grid, one panel per model, all 2 s ahead on the lap of lap_selection.py. Every STEP-th control step an arrow at the
predicted position in the predicted heading, length and colour = predicted speed; thin line = to the recorded position at that time. Black: recorded path; blue: the
recorded positions + the model's own offset network (CAD, MLP), with a zoom.   python plot_predictions.py OUT [STEP] [LINES 0|1] [OFFSET 0|1]"""
import sys
LIM = float(__import__('os').environ.get('LIM', 2))
OUTF, STEP, LINES = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3, (sys.argv[3] if len(sys.argv) > 3 else "1") == "1"; OFFSET = len(sys.argv) > 4 and sys.argv[4] == "1"
s = open("lap_selection.py").read(); sys.argv = ["x", "cad_set", "mlp_off_s0", OUTF]
exec(compile(s[:s.index("yl = (yl[0], yl[1] + 0.25)")], "lap", "exec"), globals())
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
CM = LinearSegmentedColormap.from_list("gr", ["#00c853", "#b2d600", "#ffc400", "#ff6d00", "#e6001f"])
Q = {n: np.load(f"predictions/state_{f}.npz") for n, f in (("Pacejka model", "pac"), ("GP residual", "gp"), ("MLP trained on single steps", "onestep_mlp"), ("CAD trained on single steps", "onestep_cad"), ("MLP trained on rollouts", "mlp_off_s0"), ("CAD trained on rollouts", "cad_set"))}
w = np.arange(i + 12, j + 13); q50 = np.array([pos[k - 50] for k in w]); q0 = np.array([pos[k] for k in w])
sp = {n: np.hypot(d["s50"][q50][:, 4], d["s50"][q50][:, 5]) for n, d in Q.items()}; norm = Normalize(2, 5)       # as the thesis figure
for n, d in Q.items(): e_ = d['e']; f_ = np.isfinite(e_[:, 50]); print('TEST', n, 'mean 0.5/1/2 s (capped at 5 m)', np.minimum(np.nan_to_num(e_[:, [12, 25, 50]], nan=5, posinf=5), 5).mean(0).round(3), 'median', np.median(np.where(f_, e_[:, 50], np.inf)).round(3), 'over 5 m or diverged', np.mean(~(e_[:, 50] <= 5)).round(4), '| lap', np.median(np.where(f_, e_[:, 50], np.inf)[q50]).round(3), 'mean capped', np.minimum(np.nan_to_num(e_[q50, 50], nan=5, posinf=5), 5).mean().round(3), 'over 5 m', int((~(e_[q50, 50] <= 5)).sum()), 'of', len(q50), '| speed range lap', np.nanmin(sp[n]).round(1), np.nanmax(sp[n]).round(1))
rs = np.hypot(rec20["vx"][w], rec20["vy"][w]); print("speeds", {n: (v.min().round(2), v.max().round(2)) for n, v in sp.items()}, "recorded", rs.min().round(2), rs.max().round(2), "norm", norm.vmin, norm.vmax)
from matplotlib.collections import LineCollection
vv = np.hypot(rec20['vx'], rec20['vy']); rsm = np.array([vv[k - 2:k + 3].mean() for k in w]); print('smoothed recorded speed', rsm.min().round(2), rsm.max().round(2))
rough = lambda p: 1000 * np.sqrt((np.diff(p, 3, axis=0) ** 2).sum(1).mean() / 20)          # white-noise level [mm] from third differences
DIV = "#8d84a8"; yl = (yl[0], yl[1] + 0.1); xl = (xl[0], xl[1] + 0.9); W, H = xl[1] - xl[0], yl[1] - yl[0]; fw = 4.9; pw = fw / 2; ph = pw * H / W; top, sub, bot = 0.19, 0.2, 0.6; fh = 3 * (ph + top + sub) + bot; fig = plt.figure(figsize=(fw, fh))
for k, (n, d) in enumerate(Q.items()):
    r, c = divmod(k, 2); ax = fig.add_axes([c / 2 + 0.003, (bot + sub + (2 - r) * (ph + top + sub)) / fh, 0.494, ph / fh])
    ax.contourf(gx, gy, wall_s, levels=[0.3, 2], colors=["#2b3440"], zorder=0.5); ax.contourf(gx, gy, track_s, levels=[0.5, 2], colors=["#eef2f7"], zorder=0.2)
    pth = np.c_[X[w], Y[w]]; ax.plot(*pth.T, color="#111111", lw=2.3, zorder=3, solid_capstyle="round")
    lc = LineCollection(np.stack([pth[:-1], pth[1:]], 1), cmap=CM, norm=norm, linewidths=1.5, zorder=3.1, capstyle="round"); lc.set_array(0.5 * (rsm[1:] + rsm[:-1])); ax.add_collection(lc)
    z, v, e2 = d["s50"][q50], sp[n], d["e"][q50, 50]; bad = ~(e2 <= LIM); sel = np.arange(len(z)) % STEP == 0; g_ = sel & ~bad
    ax.add_collection(LineCollection(np.stack([z[g_][:, :2], pth[g_]], 1), colors="#7b8794", linewidths=0.4, zorder=3.5))
    L_ = 0.14 * v[g_]; ax.quiver(z[g_, 0], z[g_, 1], L_ * np.cos(z[g_, 2]), L_ * np.sin(z[g_, 2]), v[g_], cmap=CM, norm=norm, angles="xy", scale_units="xy", scale=1, width=0.0068, headwidth=3.6, headlength=4.2, headaxislength=3.8, zorder=4, edgecolor="#1b2128", linewidth=0.3)
    for p in d["pos"][q50[bad]]:                                      # every prediction of the lap that is more than LIM off: its whole predicted path, cross where it leaves the view or ends
        ok = np.isfinite(p).all(1) & (p[:, 0] > xl[0]) & (p[:, 0] < xl[1]) & (p[:, 1] > yl[0]) & (p[:, 1] < yl[1]); m_ = len(p) if ok.all() else int(np.argmin(ok)); pp = p[:min(m_ + 1, len(p))]; pp = pp[np.isfinite(pp).all(1)]
        ax.plot(*np.clip(pp, -50, 50).T, color=DIV, lw=0.55, alpha=0.6, zorder=3.3); end = p[m_ - 1]; ax.plot(*end, marker="x", ms=2.8, mew=0.7, color="#6d6390", zorder=3.6)
    ax.set_xlim(xl); ax.set_ylim(yl); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); [t.set_visible(False) for t in ax.spines.values()]; ax.set_title(n, fontsize=10, pad=3, fontweight="bold")
    e = d["e"][:, 50]; f = 100 * np.mean(~(e <= LIM)); f5 = 100 * np.mean(~(e <= 5)); print("DIV", n, "lap", int(bad.sum()), "of", len(bad), "test", round(f, 2))
    yt = (bot + (2 - r) * (ph + top + sub) + 0.05) / fh
    fig.text((c + 0.47) / 2, yt, f"> {LIM:g} m off: {f:.1f} %", ha="right", va="bottom", fontsize=8.5, color="#4a545e")
    fig.text((c + 0.53) / 2, yt, f"> 5 m off: {f5:.1f} %", ha="left", va="bottom", fontsize=8.5, color="#c4001a" if f5 > 1 else "#4a545e", fontweight="bold" if f5 > 1 else "normal")
    if k == 0: ax.plot([xl[0] + 0.35, xl[0] + 1.35], [yl[0] + 0.3] * 2, color="#333333", lw=1.4); ax.text(xl[0] + 0.85, yl[0] + 0.42, "1 m", ha="center", va="bottom", fontsize=7.5)
cax = fig.add_axes([0.63, 0.36 / fh, 0.32, 0.08 / fh]); cb = fig.colorbar(ScalarMappable(norm, CM), cax=cax, orientation="horizontal"); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=8, length=2, pad=1.5); cb.set_label("speed [m/s]", fontsize=8.5, labelpad=1)
from matplotlib.legend_handler import HandlerTuple
class HT(HandlerTuple):
    def create_artists(self, lg, oh, xd, yd, wd, hh, fs, tr): return [a for o in oh for a in lg.get_legend_handler(lg.get_legend_handler_map(), o).create_artists(lg, o, xd, yd, wd, hh, fs, tr)]
h = [(Line2D([], [], color="#111111", lw=2.6), Line2D([], [], color="#ffc400", lw=1.7)), Line2D([], [], color="#7b8794", lw=0.7), Line2D([], [], color=DIV, lw=0.7, marker="x", ms=3.2, mew=0.8, mec="#6d6390")]
fig.legend(h, ["recorded path", "error of the prediction", f"predicted path if > {LIM:g} m off"], loc="lower left", ncol=1, labelspacing=0.25, borderpad=0, frameon=False, handler_map={tuple: HT()}, fontsize=8.5, handlelength=1.6, columnspacing=1.4, bbox_to_anchor=(0.01, 0.04 / fh)); fig.savefig(OUTF, dpi=220)

print("SIZE", fw, fh)
