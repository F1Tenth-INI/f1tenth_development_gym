"""Preview of every modification on its own: for each one, a few base maps are sampled with ONLY that modification
switched on (probability 1, everything else off) and drawn next to the same map without it.

    python -m RandomizedSimulator.track_generator.preview_transforms [--n 12] [--only elastic,box]

Writes RandomizedSimulator/preview_transforms/<modification>/ with
    overview.png              all examples: left the map without, right with the modification
    NN_<base>.png             one example per image, larger
    NN_<base>/                the modified map as a gym map folder (load it in the simulator to drive it)
plus full_random/ (the default spec, everything at its configured probability).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .base import BASE_DIR, load  # noqa: E402
from .contact_sheet import draw  # noqa: E402
from .core import write_gym_map  # noqa: E402
from .sampler import base_weights, draw_target, load_index, load_spec, make_instance  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "preview_transforms"
OBSTACLE_TYPES = ["box", "parked_car", "pillar", "wall_bump", "chicane", "island", "cone_row", "divider", "debris",
                  "l_shape", "cluster"]


def isolated(spec, what):
    """Copy of the spec with only ``what`` on (or nothing at all for what=None)."""
    s = copy.deepcopy(spec)
    s["reverse_p"] = 0.0
    s["affine"].update(p=0.0, rotate=False, reflect_p=0.0)
    for group in ("widths", "raster", "walls"):
        for k in s.get(group, {}):
            s[group][k]["p"] = 0.0
    s["obstacles"]["p"] = 0.0
    if what is None:
        return s
    if what == "affine":
        s["affine"].update(p=1.0, rotate=True, reflect_p=0.5)
    elif what in OBSTACLE_TYPES or what == "obstacles_mixed":
        s["obstacles"]["p"] = 1.0
        if what != "obstacles_mixed":
            for k in s["obstacles"]["types"]:
                s["obstacles"]["types"][k]["weight"] = 1.0 if k == what else 0.0
    else:
        for group in ("widths", "raster", "walls"):
            if what in s.get(group, {}):
                s[group][what]["p"] = 1.0
    return s


def pairs(spec, what, n, seed):
    """n (without, with) pairs from the same base map, size and seed."""
    index = load_index(BASE_DIR)
    w = base_weights(index, spec)
    rng0 = np.random.default_rng(seed)
    out, tries = [], 0
    off, on = isolated(spec, None), isolated(spec, what) if what != "full_random" else spec
    while len(out) < n and tries < 40 * n:
        tries += 1
        e = index[rng0.choice(len(index), p=w)]
        base = load(e["path"], BASE_DIR)
        s = int(rng0.integers(1 << 31))
        target = draw_target(np.random.default_rng(s), spec)
        a, _ = make_instance(base, off, np.random.default_rng(s), target)
        b, why = make_instance(base, on, np.random.default_rng(s), target)
        if a is not None and b is not None:
            out.append((e, a, b))
    return out


def label(tm, what):
    p = tm.meta["params"]
    keys = [k for k in p if k not in ("gap", "affine")] if what == "full_random" else [what]
    txt = []
    for k in keys:
        v = p.get(k) if k in p else (p.get("obstacles") if what in OBSTACLE_TYPES + ["obstacles_mixed"] else None)
        if k == "affine":
            v = {kk: (round(vv, 2) if isinstance(vv, float) else vv) for kk, vv in p["affine"].items()
                 if kk in ("scale", "anisotropy", "theta", "reflect")}
        if isinstance(v, dict):
            v = {kk: (round(vv, 2) if isinstance(vv, float) else vv) for kk, vv in v.items()}
        txt.append(f"{k}: {v}" if v is not None else k)
    if what in OBSTACLE_TYPES + ["obstacles_mixed"]:
        txt = [f"{len(tm.obstacles)} obstacles: " + ", ".join(sorted({o['type'] for o in tm.obstacles}))]
    return "\n".join(t[:90] for t in txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--spec", default=None)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    spec = load_spec(a.spec)
    whats = ["affine", *spec.get("widths", {}), *spec.get("raster", {}), *spec.get("walls", {}),
             *OBSTACLE_TYPES, "obstacles_mixed", "full_random"]
    if a.only:
        whats = [w for w in whats if w in a.only.split(",")]
    for what in whats:
        folder = OUT / what
        folder.mkdir(parents=True, exist_ok=True)
        ps = pairs(spec, what, a.n, a.seed)
        cols = 4
        rows = int(math.ceil(len(ps) / cols))
        fig, axes = plt.subplots(rows, 2 * cols, figsize=(4 * cols * 1.6, 2.9 * rows))
        for ax in np.atleast_1d(axes).ravel():
            ax.axis("off")
        for k, (e, off, on) in enumerate(ps):
            r, c = divmod(k, cols)
            ax0, ax1 = np.atleast_2d(axes)[r, 2 * c], np.atleast_2d(axes)[r, 2 * c + 1]
            ax0.axis("on")
            ax1.axis("on")
            draw(ax0, off, f"{e['name']} (without)")
            draw(ax1, on, label(on, what))
            f2, (b0, b1) = plt.subplots(1, 2, figsize=(14, 6.5))
            draw(b0, off, f"{e['name']}  without")
            draw(b1, on, f"with {what}\n{label(on, what)}")
            for ax in (b0, b1):
                ax.title.set_fontsize(9)
            f2.tight_layout()
            f2.savefig(folder / f"{k:02d}_{e['name']}.png", dpi=90)
            plt.close(f2)
            write_gym_map(on, folder / f"{k:02d}_{e['name']}", f"{k:02d}_{e['name']}")
        fig.suptitle(f"{what}: left without, right with", fontsize=12)
        fig.tight_layout()
        fig.savefig(folder / "overview.png", dpi=75)
        plt.close(fig)
        print(f"{what:16s} {len(ps)} examples -> {folder}", flush=True)


if __name__ == "__main__":
    main()
