"""Thesis figure: the x-y branch plot of rollouts_vs_recording.py redrawn on the track. Reads fan.npz written by
    rollouts_vs_recording.py OUT consec xy N   (FAN_LOOP=1 FAN_PH=50)
and draws it over the occupancy map built from the same recording (data/IPZ53_map.npz, same frame as the poses),
with the planner's raceline.
    cd <gym> && PYTHONNOUSERSITE=1 JAX_PLATFORMS=cpu ~/miniconda3/envs/de/bin/python \
        thesis_figure_scripts/noise_model_figures/draw_on_track.py FAN_DIR OUT_PREFIX
"""
import os
import sys

import numpy as np
import pandas as pd
import yaml
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "RandomizedSimulator", "identification"))
import fit_real3 as F3  # noqa: E402
import recordings as RC  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

FAN, OUT = sys.argv[1], sys.argv[2]
MAP = os.path.join(HERE, "data")
PRE = 10

d = np.load(os.path.join(FAN, "fan.npz"))
tn, tp, starts, i0 = d["tn"], d["tp"], d["starts"], int(d["i0"])
PH = tn.shape[2] - PRE
rec, _, _ = F3.prepare(RC.read([f for f, s in RC.files().items() if s == "2026_11_16_IPZ53"][0]))

# raw Cartographer grid of the same bag (percent occupied, -1 unknown): walls, floor and unexplored space apart
bag = np.load(os.path.join(HERE, "data", "IPZ53_map.npz"))
grid, res, (ox, oy) = bag["map_data"], float(bag["map_res"]), bag["map_origin"][:2]
from scipy import ndimage  # noqa: E402
# smooth vector walls instead of map pixels: wall cells -> close small gaps, drop speckles (< 12 cells), blur,
# upsample x4, then contour; the floor the car can reach = free cells connected to the driven path, same treatment
wall = grid >= 65
wall = ndimage.binary_closing(wall, structure=np.ones((3, 3)), iterations=1)
lab, nl = ndimage.label(wall, structure=np.ones((3, 3)))
size = ndimage.sum(wall, lab, range(1, nl + 1))
wall = np.isin(lab, 1 + np.flatnonzero(size >= 12))
UP = 4
wall_s = ndimage.zoom(ndimage.gaussian_filter(wall.astype(float), 1.0), UP, order=1)
free = (grid >= 0) & (grid <= 25) & ~wall
lab_f, _ = ndimage.label(free)
ci = np.clip(((rec["y"][i0] - oy) / res).astype(int), 0, grid.shape[0] - 1)
cj = np.clip(((rec["x"][i0] - ox) / res).astype(int), 0, grid.shape[1] - 1)
track = lab_f == lab_f[ci, cj] if lab_f[ci, cj] > 0 else free
track = ndimage.binary_closing(track, iterations=2)
track_s = ndimage.zoom(ndimage.gaussian_filter(track.astype(float), 1.2), UP, order=1)
gx = ox + (np.arange(wall_s.shape[1]) + 0.5) * res / UP
gy = oy + (np.arange(wall_s.shape[0]) + 0.5) * res / UP
race = pd.read_csv(os.path.join(MAP, "IPZ53_wp.csv"))

# recorded path: the lap plus the extension that closes it (as in rollouts_vs_recording.py)
e0 = int(starts[-1]) + PH
ext = np.arange(e0, min(e0 + 50, len(rec["x"]) - 1))
e1 = int(ext[np.argmin(np.hypot(rec["x"][ext] - rec["x"][i0], rec["y"][ext] - rec["y"][i0]))])
tt = np.arange(i0, e1 + 1)

WALL, FLOOR, UNKNOWN = "#3d4750", "#ffffff", "#e4e7ea"
REC, PAC, NOISE, RACE = "#111111", "#d1495b", "#2a78b5", "#9aa5ad"
plt.rcParams.update({"font.size": 9, "font.family": "sans-serif"})
fig, ax = plt.subplots(figsize=(6.2, 6.2), constrained_layout=True)
ax.set_facecolor(UNKNOWN)
ax.contourf(gx, gy, track_s, levels=[0.5, 2], colors=[FLOOR], zorder=0)
ax.contourf(gx, gy, wall_s, levels=[0.3, 2], colors=[WALL], zorder=0.5)
ax.plot(np.r_[race.x_m, race.x_m[:1]], np.r_[race.y_m, race.y_m[:1]], color=RACE, lw=0.9, ls=(0, (4, 3)), zorder=1)
seg = slice(PRE - 1, PRE + PH)
for b in range(len(starts)):
    for k in range(tn.shape[1]):
        ax.plot(tn[b, k, seg, 6], tn[b, k, seg, 7], color=NOISE, lw=0.6, alpha=0.35, zorder=2, solid_capstyle="round")
for b in range(len(starts)):
    ax.plot(tp[b, seg, 6], tp[b, seg, 7], color=PAC, lw=1.7, zorder=4, solid_capstyle="round")
ax.plot(rec["x"][tt], rec["y"][tt], color=REC, lw=1.4, zorder=3)
for b, i in enumerate(starts):
    ax.plot(rec["x"][i], rec["y"][i], "o", ms=5.5, mfc="white", mec=REC, mew=1.3, zorder=5)
    ax.annotate(f"{(i - i0) * 0.04:.0f} s", (rec["x"][i], rec["y"][i]), textcoords="offset points", xytext=(6, 5),
                fontsize=8, zorder=6, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
# whole map: the track area and the walls bordering it (within 0.4 m), plus the recorded path
near = ndimage.binary_dilation(track, iterations=8)
keep = track | (wall & near)
rr, cc = np.nonzero(keep)
xs = np.r_[ox + cc * res, rec["x"][tt]]
ys = np.r_[oy + rr * res, rec["y"][tt]]
m = 0.3
ax.set_xlim(xs.min() - m, xs.max() + res + m)
ax.set_ylim(ys.min() - m, ys.max() + res + m)
ax.set_aspect("equal")
ax.set(xlabel=r"$x$ (m)", ylabel=r"$y$ (m)")
for sp in ax.spines.values():
    sp.set_color("#888888")
ax.tick_params(colors="#555555")
ax.legend([Line2D([], [], color=REC, lw=1.4), Line2D([], [], color=PAC, lw=1.7),
           Line2D([], [], color=NOISE, lw=1.0, alpha=0.7), Line2D([], [], color=RACE, lw=0.9, ls=(0, (4, 3))),
           Line2D([], [], marker="o", ls="", mfc="white", mec=REC, mew=1.3, ms=5.5)],
          ["recorded path", "Pacejka, fitted", "noise model, fitted (16 samples)", "raceline", "branch point"],
          fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)
for ext_ in ("pdf", "png"):
    fig.savefig(f"{OUT}.{ext_}", dpi=220)
print("saved", OUT)
