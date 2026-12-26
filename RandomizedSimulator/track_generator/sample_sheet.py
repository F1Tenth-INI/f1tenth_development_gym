"""10 x 10 sheet of maps exactly as the sampler makes them now (base map, modifications, obstacles, checks), for a
one-screen look at what the generator produces. Run it after every change to the generator.

    python -m RandomizedSimulator.track_generator.sample_sheet [--seed 0] [--spec S] [--n 10]

Writes RandomizedSimulator/preview_samples/samples_10x10.png and .pdf. Per map: walls dark, floor light, obstacles orange,
geometric centerline blue, the written route (around obstacles) green, the car to scale in red at the start (plus a
5 m scale bar). The label lists base map, modifications, lap length, minimum passage (gap) the map was checked for
and narrowest road width.
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon as MplPolygon  # noqa: E402

from .core import CAR_LENGTH, CAR_WIDTH, TrackMap, length  # noqa: E402
from .sampler import Sampler  # noqa: E402
from .validate import sample as sample_at  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "preview_samples"
SHORT = {"reverse": "rev", "width_profile": "widthprof", "bottleneck": "bottleneck", "open_area": "openarea",
         "funnel": "funnel", "corner_rounding": "rounding", "elastic": "elastic", "roughness": "rough",
         "wall_wobble": "wobble", "twist": "twist", "thin_walls": "thinwalls", "wall_gaps": "gaps"}


def panel(ax, tm: TrackMap):
    g = tm.grid
    h, w = g.free.shape
    ext = [g.origin[0], g.origin[0] + w * g.res, g.origin[1], g.origin[1] + h * g.res]
    ax.imshow(g.free, origin="lower", extent=ext, cmap="gray", vmin=-0.6, vmax=1.15, interpolation="nearest")
    for ob in tm.obstacles:
        for q in ob["polys"]:
            ax.add_patch(MplPolygon(np.asarray(q), closed=True, color="#ff8c1a", lw=0))
    ax.plot(*np.vstack((tm.C, tm.C[:1])).T, color="#3070ff", lw=0.35)
    if tm.drive is not None:
        ax.plot(*np.vstack((tm.drive, tm.drive[:1])).T, color="#10b040", lw=0.45)
    x, y, yaw = tm.start
    c, s = math.cos(yaw), math.sin(yaw)
    corners = np.array([[CAR_LENGTH / 2, CAR_WIDTH / 2], [CAR_LENGTH / 2, -CAR_WIDTH / 2],
                        [-CAR_LENGTH / 2, -CAR_WIDTH / 2], [-CAR_LENGTH / 2, CAR_WIDTH / 2]])
    car = np.array([[x + a * c - b * s, y + a * s + b * c] for a, b in corners])
    ax.add_patch(MplPolygon(car, closed=True, color="red", lw=0))
    ax.add_patch(plt.Circle((x, y), 0.8, fill=False, color="red", lw=0.5))  # finder ring, 0.8 m radius
    lo, hi = tm.C.min(axis=0) - 2.0, tm.C.max(axis=0) + 2.0
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.plot([lo[0] + 0.5, lo[0] + 5.5], [lo[1] + 0.6] * 2, color="k", lw=1.2)  # 5 m scale bar
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def label(tm: TrackMap, clear):
    p = tm.meta["params"]
    mods = [SHORT.get(k, k) for k in p if k not in ("affine", "gap", "obstacles")]
    a = p["affine"]
    aff = "native size" if a.get("native") else f"x{a['scale']:.2f} str{a['anisotropy']:.1f}" + \
        (" mirr" if a["reflect"] else "")
    obs = {}
    for o in tm.obstacles:
        obs[o["type"]] = obs.get(o["type"], 0) + 1
    narrow = tm.meta.get("narrowest_road", float("nan"))
    lines = [f"{tm.meta['base']}  ({aff})",
             f"L {length(tm.C):.0f} m  min passage {p['gap']:.2f} m  narrowest road {narrow:.2f} m",
             ", ".join(mods) if mods else "no wall changes",
             ("obst: " + ", ".join(f"{k}x{v}" for k, v in obs.items())) if obs else "no obstacles"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--spec", default=None)
    ap.add_argument("--n", type=int, default=10, help="grid side")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(OUT / "samples_10x10"))
    a = ap.parse_args()
    t0 = time.time()
    s = Sampler(a.spec, workers=a.workers)
    res = [r for r in s.sample(a.n * a.n, a.seed) if isinstance(r, TrackMap)]
    s.close()
    k = a.n
    fig, axes = plt.subplots(k, k, figsize=(4.0 * k, 4.4 * k))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, tm in zip(axes.ravel(), res):
        ax.axis("on")
        panel(ax, tm)
        ax.set_title(label(tm, tm.grid.clearance()), fontsize=7.5, loc="left")
    fig.suptitle(f"{len(res)} sampled maps, seed {a.seed}  -  blue centerline, green route, orange obstacles, "
                 f"red car to scale (ring 0.8 m), bar 5 m", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=60)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"{len(res)} maps -> {out.with_suffix('.png')} and .pdf ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
