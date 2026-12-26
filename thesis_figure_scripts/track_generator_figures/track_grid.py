"""Thesis figure: track generator grid in the style of track_grid_isolated (one base map per row,
only the column's modification switched on), restricted to 8 base-map classes and 5 modifications, drawn as VECTOR
graphics: the walls are the contour of the occupancy grid itself (no smoothing), so the figure shows the track at the
resolution the simulated car drives on. Obstacles in the wall color. Real track = RCA1.

    python thesis_figure_scripts/track_generator_figures/track_grid.py OUT_DIR same|samples   (options: README.md)
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # gym root
from RandomizedSimulator.track_generator.base import BASE_DIR  # noqa: E402
from RandomizedSimulator.track_generator import sampler as SA  # noqa: E402
from RandomizedSimulator.track_generator.base import load  # noqa: E402
from RandomizedSimulator.track_generator.sampler import draw_target, make_instance  # noqa: E402
from spec import SPEC, spec_with  # noqa: E402

# stretch WITHOUT rotation (rotation does not change the car's state space): the affine map becomes
# R(-phi) diag(.) R(phi), a pure stretch along a random axis, no mirror; clearly visible stretch, bottlenecks and
# obstacles for the figure
_affine = SA.M.affine
SA.M.affine = lambda tm, s, a, theta, phi, refl: _affine(tm, s, a, -phi, phi, False)


def spec_for(mod):
    sp = spec_with([] if mod is None else [mod])
    if mod == "affine":
        sp["affine"].update(anisotropy=[2.5, 3.0], rotate=False, reflect_p=0.0)
    if mod == "bottleneck":
        sp["widths"]["bottleneck"].update(count=[3, 3], factor=[0.3, 0.35], length=[3.0, 5.0])
    if mod == "obstacles":
        sp["obstacles"].update(count=[8, 12])
    return sp


def build(job):
    r, c, path, mod, seed = job
    base = load(path, BASE_DIR)
    sp = spec_for(mod)
    best = None
    for t in range(300):
        target = draw_target(np.random.default_rng(seed if t < 40 else seed + 7919 * t), SPEC)
        tm, _ = make_instance(base, sp, np.random.default_rng(seed + 1000 * t), target)
        if tm is None:
            continue
        ok, score = visible(tm, mod, base)
        if ok and mod == "obstacles" and CLASSES[r] in COMPACT_OBST:   # obstacles on the road, no big open blob
            area = float(tm.grid.free.sum()) * tm.grid.res ** 2
            d_ = tm.meta.get("descriptors", {})
            ok = area <= 1.3 * d_.get("length", 1e9) * d_.get("width_median", 1e9)
        if ok:
            return r, c, tm, t
        if best is None or score > best[0]:
            best = (score, tm)                              # fallback: the most visible valid instance
    return r, c, (best[1] if best else None), "fallback"


def visible(tm, mod, base):
    """Accept only instances where the column's modification is clearly visible."""
    p, d = tm.meta["params"], tm.meta.get("descriptors", {})
    if mod == "affine":
        return p["affine"]["anisotropy"] >= 2.3, p["affine"]["anisotropy"]
    if mod == "bottleneck":
        d0 = base.meta["descriptors"]                       # narrower than the base map's own narrowest point
        r = d.get("width_min", 1e9) / max(d.get("width_median", 1e-9), 1e-9)
        return r < 0.45 and r < 0.7 * d0["width_min"] / d0["width_median"], -r
    if mod == "obstacles":
        W = d.get("width_median", 1.0)

        def area(q):
            q = np.asarray(q)
            return 0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], 1)) - np.dot(q[:, 1], np.roll(q[:, 0], 1)))
        sizes = [np.sqrt(sum(area(q) for q in ob["polys"])) for ob in tm.obstacles]
        if not sizes:
            return False, -1.0
        return len(sizes) >= 5 and np.median(sizes) >= 0.33 * W, min(len(sizes), 5) + np.median(sizes) / W
    return True, 0.0

CLASSES = ["real", "claude", "circuit", "maze", "oai", "treewrap", "rectilinear"]
COMPACT_OBST = {"rectilinear"}   # the obstacle blob there made no sense
CLASS_NAMES = {"real": "Real track (RCA1)", "claude": "Hand-designed", "circuit": "Race circuit", "maze": "Maze",
               "oai": "Random curve", "treewrap": "Tree wrap", "spiral": "Spiral", "rectilinear": "Rectilinear"}
COLS = [None, "affine", "bottleneck", "twist", "obstacles", "elastic"]
COL_NAMES = {None: "Base map", "affine": "Stretch", "bottleneck": "Bottleneck", "twist": "Twist",
             "obstacles": "Obstacles", "elastic": "Warp"}
import os  # noqa: E402
SCHEMES = {  # (wall / background, road, road edge or None)
    "dark": ("#3d4750", "#ffffff", None),
    "A": ("#e9ecef", "#ffffff", "#2f3a44"),
    "B": ("#ffffff", "#cfe2f3", "#2f3a44"),
    "C": ("#9aa4ad", "#ffffff", None),
    "dark_edge": ("#3d4750", "#ffffff", "#000000"),
    "mid_edge": ("#6b7680", "#ffffff", "#000000"),
    "B_noedge": ("#ffffff", "#cfe2f3", None),
}
SCALE_LABEL = [True]   # label the scale bar in the first panel only
WALL, FLOOR, EDGE = SCHEMES[os.environ.get("TRACK_COLORS", "dark")]
LINE = "#2a78b5"


def draw(ax, tm, aspect=None):
    """Vector drawing: floor = filled contour of the occupancy grid at its own resolution, walls = background.
    aspect (panel height / width, PAGE_FILL): limits fitted to that panel shape, wide maps turned by 90 degrees."""
    g = tm.grid
    h, w = g.free.shape
    ax.set_facecolor(WALL)
    xs = g.origin[0] + (np.arange(w) + 0.5) * g.res
    ys = g.origin[1] + (np.arange(h) + 0.5) * g.res
    free = g.free
    rr_, cc_ = np.nonzero(free)
    turn = aspect is not None and aspect > 1 and (xs[cc_.max()] - xs[cc_.min()]) > (ys[rr_.max()] - ys[rr_.min()])
    rot = (lambda q: np.stack((q[:, 1], -q[:, 0]), 1)) if turn else (lambda q: q)   # (x, y) -> (y, -x): 90 deg clockwise
    if turn:
        xs, ys, free = ys, -xs[::-1], free[:, ::-1].T
    ax.contourf(xs, ys, free.astype(float), levels=[0.5, 1.5], colors=[FLOOR], antialiased=True)
    if EDGE:
        ax.contour(xs, ys, free.astype(float), levels=[0.5], colors=[EDGE], linewidths=float(os.environ.get("EDGE_LW", 0.45)))
    for ob in tm.obstacles:                                 # obstacles in black
        for q in ob["polys"]:
            q = rot(np.asarray(q))
            ax.fill(q[:, 0], q[:, 1], color="black", lw=0)
    if os.environ.get("SHOW_CENTERLINE"):
        ax.plot(*rot(np.vstack((tm.C, tm.C[:1]))).T, color=LINE, lw=0.35)
    rr, cc = np.nonzero(free)                               # frame = the whole floor, not only the centerline
    x0, x1 = xs[cc.min()], xs[cc.max()]
    y0, y1 = ys[rr.min()], ys[rr.max()]
    span = max(x1 - x0, y1 - y0) / 2 + 0.6
    strip = 0.16 * span if os.environ.get("SCALE_BAR") else 0.0   # room for the scale bar below the map
    if aspect is None:
        ax.set_xlim((x0 + x1) / 2 - span - strip / 2, (x0 + x1) / 2 + span + strip / 2)
        ax.set_ylim((y0 + y1) / 2 - span - strip, (y0 + y1) / 2 + span)
    else:                                                   # the map and the strip below it, in a panel of this shape
        ex, ey = (x1 - x0) / 2 + 0.6, (y1 - y0) / 2 + 0.6 + strip / 2
        hw = max(ex, ey / aspect)
        hh = aspect * hw
        cy = (y0 + y1) / 2 - strip / 2
        ax.set_xlim((x0 + x1) / 2 - hw, (x0 + x1) / 2 + hw)
        ax.set_ylim(cy - hh, cy + hh)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(float(os.environ.get("FRAME_LW", 0.3)))
        sp.set_color(os.environ.get("FRAME_COLOR", "#999999"))
    if os.environ.get("SCALE_BAR"):                         # 5 m bar, bottom left (maps are drawn at different scales)
        (xa, xb), (ya, yb) = ax.get_xlim(), ax.get_ylim()
        L = 5.0
        x0, y0 = xa + 0.06 * (xb - xa), ya + 0.055 * (yb - ya)   # inside the reserved strip below the map
        if aspect is not None:
            y0 = ya + 0.055 * (xb - xa)
        ax.plot([x0, x0 + L], [y0, y0], color="#e6e9ec", lw=1.1, solid_capstyle="butt", zorder=5)
        if SCALE_LABEL[0]:
            ax.text(x0 + L + 0.02 * (xb - xa), y0, "5 m", color="#e6e9ec", fontsize=6.5 if aspect is not None else 5.5, ha="left",
                    va="center", zorder=5)
            SCALE_LABEL[0] = False


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    index = json.load(open(Path(__file__).with_name("base_map_index_thesis.json")))   # order of the base maps at the
    # time of the thesis (138 entries): it decides which maps the seeds below pick
    by = {c: [e for e in index if e["source"] == c] for c in CLASSES}
    rng = np.random.default_rng(4)                          # same base maps as track_grid (first of a permutation)
    pick = {c: by[c][rng.permutation(len(by[c]))[0]] for c in ["real", "circuit", "claude", "compact", "oai", "spline",
                                                              "rectilinear", "maze", "treewrap", "spiral", "pieces",
                                                              "blob", "twisted"] if c in by}
    pick["real"] = next(e for e in by["real"] if e["name"] == "real_RCA1")
    mode = sys.argv[2] if len(sys.argv) > 2 else "same"
    varied = mode in ("varied", "samples")                  # another base map of the class in every column
    samples = mode == "samples"                             # no modifications at all: base-map samples only
    order = {cl: [by[cl][k] for k in np.random.default_rng(11).permutation(len(by[cl]))] for cl in CLASSES}
    for cl in CLASSES:                                       # the row's base map first, then the others
        order[cl] = [pick[cl]] + [e for e in order[cl] if e["name"] != pick[cl]["name"]]
    used = {}
    jobs = []
    for r, cl in enumerate(CLASSES):
        for c, mod in enumerate(COLS):
            e = pick[cl] if (not varied or cl == "real") else order[cl][c % len(order[cl])]
            used[(cl, c)] = e["name"]
            jobs.append((r, c, e["path"], None if samples else mod, 100 * r + 7))
    with Pool(8) as pool:
        res = pool.map(build, jobs)
    grid = {(r, c): tm for r, c, tm, _ in res}
    missing = [k for k, tm in grid.items() if tm is None]
    print("fallback cells:", [(r, c) for r, c, tm, t in res if t == "fallback"])
    print(f"{len(grid) - len(missing)} / {len(grid)} valid; missing {missing}; bases "
          f"{ {cl: pick[cl]['name'] for cl in CLASSES} }", flush=True)
    plt.rcParams.update({"font.size": 8, "font.family": "sans-serif"})
    W_IN = 6.0                                             # thesis text width (memoir, A4, 11 pt), full-page figure
    nr, nc = len(CLASSES), len(COLS)
    left, right, top, bottom, gap = 0.32, 0.02, 0.28 if not samples else 0.08, 0.04, 0.06
    panel = (W_IN - left - right - gap * (nc - 1)) / nc
    H_IN = top + bottom + nr * panel + gap * (nr - 1)
    page = bool(os.environ.get("PAGE_FILL"))
    if page:                                                # text block 369 x 596 pt, minus the caption
        W_IN, H_IN = 369.0 / 72, float(os.environ.get("PAGE_H_PT", 548)) / 72
        left, top = 0.36, 0.24 if not samples else 0.1
        panel = (W_IN - left - right - gap * (nc - 1)) / nc
        panel_h = (H_IN - top - bottom - gap * (nr - 1)) / nr
    fig, axes = plt.subplots(nr, nc, figsize=(W_IN, H_IN))
    for (r, c), tm in grid.items():
        ax = axes[r, c]
        if tm is None:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.text(0.5, 0.5, "rejected", ha="center", va="center", fontsize=6, color="#888888", transform=ax.transAxes)
        else:
            draw(ax, tm, panel_h / panel if page else None)
        if c == 0:
            name = CLASS_NAMES[CLASSES[r]].replace("Real track (RCA1)", "Real track\n(RCA1)") if page else CLASS_NAMES[CLASSES[r]]
            ax.set_ylabel(name, fontsize=8 if page else 6.2, fontweight="bold", rotation=90, labelpad=4 if page else 5,
                          linespacing=1.0)
        if r == 0 and not samples:
            ax.set_title(COL_NAMES[COLS[c]], fontsize=8.5 if page else 8, fontweight="bold", pad=4 if page else 5)
    fig.subplots_adjust(left=left / W_IN, right=1 - right / W_IN, top=1 - top / H_IN, bottom=bottom / H_IN,
                        wspace=gap / panel, hspace=gap / (panel_h if page else panel))
    tag = "track_grid_selected" + {"same": "", "varied": "_varied", "samples": "_samples"}[mode] + "_" + os.environ.get("TRACK_COLORS", "dark") + ("_lw" + os.environ["EDGE_LW"] if os.environ.get("EDGE_LW") else "") + ("_frame" + os.environ["FRAME_LW"] if os.environ.get("FRAME_LW") else "") + ("_cl" if os.environ.get("SHOW_CENTERLINE") else "") + ("_nice" if os.environ.get("SCALE_BAR") else "") + ("_page" if page else "")
    fig.savefig(out / f"{tag}.pdf")                           # vector
    fig.savefig(out / f"{tag}.png", dpi=200)                  # preview only
    print("base maps per cell:", {f"{k[0]}/{k[1]}": v for k, v in used.items()}, flush=True)
    json.dump({"bases": {cl: pick[cl]["name"] for cl in CLASSES}, "missing": [list(k) for k in missing]},
              open(out / "track_grid_selected.json", "w"), indent=1)
    print("saved", out / "track_grid_selected.pdf", flush=True)


if __name__ == "__main__":
    main()
