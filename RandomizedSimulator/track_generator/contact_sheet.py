"""Image grid of maps for a visual check: walls dark, floor light, centerline blue, drive line green, start red.

    python -m RandomizedSimulator.track_generator.contact_sheet base [--root DIR] [--source oai] OUT.png
    python -m RandomizedSimulator.track_generator.contact_sheet sample --n 48 [--spec S] OUT.png
"""
from __future__ import annotations

import argparse
import math

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .core import TrackMap  # noqa: E402


def draw(ax, tm: TrackMap, title=""):
    g = tm.grid
    h, w = g.free.shape
    ext = [g.origin[0], g.origin[0] + w * g.res, g.origin[1], g.origin[1] + h * g.res]
    ax.imshow(g.free, origin="lower", extent=ext, cmap="gray", vmin=-0.6, vmax=1.15, interpolation="nearest")
    ax.plot(*np.vstack((tm.C, tm.C[:1])).T, color="#3070ff", lw=0.6)
    if tm.drive is not None and len(tm.drive) != len(tm.C) or (tm.drive is not None and not np.allclose(tm.drive, tm.C)):
        ax.plot(*np.vstack((tm.drive, tm.drive[:1])).T, color="#20c040", lw=0.6)
    for ob in tm.obstacles:  # obstacles in orange so they stand out from the walls
        for q in ob["polys"]:
            q = np.asarray(q)
            ax.fill(q[:, 0], q[:, 1], color="#ff8c1a", lw=0)
    if tm.start is not None:
        x, y, yaw = tm.start
        L = 0.06 * max(np.ptp(tm.C, axis=0))
        ax.annotate("", (x + L * math.cos(yaw), y + L * math.sin(yaw)), (x, y),
                    arrowprops=dict(arrowstyle="->", color="red", lw=1.2))
    pad = 1.0
    ax.set_xlim(tm.C[:, 0].min() - 3 - pad, tm.C[:, 0].max() + 3 + pad)
    ax.set_ylim(tm.C[:, 1].min() - 3 - pad, tm.C[:, 1].max() + 3 + pad)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=6)


def sheet(tms, titles, out, cols=8):
    rows = int(math.ceil(len(tms) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.6))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, tm, t in zip(np.atleast_1d(axes).ravel(), tms, titles):
        ax.axis("on")
        draw(ax, tm, t)
    plt.tight_layout()
    plt.savefig(out, dpi=90)
    plt.close(fig)


def main():
    from .base import BASE_DIR, load
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["base", "sample"])
    ap.add_argument("out")
    ap.add_argument("--root", default=str(BASE_DIR))
    ap.add_argument("--source", default=None)
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--spec", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.what == "base":
        from .sampler import load_index
        idx = [e for e in load_index(a.root) if a.source is None or e["source"] == a.source][: a.n]
        tms = [load(e["path"], a.root) for e in idx]
        for tm in tms:
            tm.start = None
        titles = [f"{e['name']}\nL {e['descriptors']['length']:.0f} m  W {e['descriptors']['width_median']:.2f} m"
                  for e in idx]
    else:
        from .sampler import Sampler
        res = Sampler(a.spec, a.root, a.workers).sample(a.n, a.seed)
        tms = [r for r in res if isinstance(r, TrackMap)]
        titles = []
        for tm in tms:
            p = tm.meta["params"]
            mods = [k for k in p if k not in ("affine", "gap", "reverse")]
            d = tm.meta["descriptors"]
            titles.append(f"{tm.meta['base']} gap {p['gap']:.2f}\nL {d['length']:.0f} W {d['width_median']:.2f} "
                          f"{','.join(m[:6] for m in mods)}")
    sheet(tms, titles, a.out)
    print(f"{len(tms)} maps -> {a.out}")


if __name__ == "__main__":
    main()
