"""Base maps: build them from generators, gym map folders, drawn images and centerline files; store and load.

Layout: ``base_maps/<source>/<name>/`` plus ``base_maps/index.json`` (one entry per map, ``path`` =
``<source>/<name>``) and ``base_maps/<source>/overview.png`` (contact sheet of that source).

A base map is a gym map folder (``<name>.png/.yaml``, ``centerline.csv``, ``<name>_wp.csv``) plus
``centerline_geometric.csv`` and ``meta.json`` (source, descriptors, check results). Generated maps are scaled to a
canonical median road width of ``CANON_WIDTH``; real and drawn maps keep their size (``meta["native"] = True``).
The sampler rescales every map anyway.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from . import generators as G
from .core import (RES, Grid, TrackMap, canvas_for, fill_polys, left_normals, length, rasterize_ribbon,
                   read_gym_map, recenter, resample_closed, resample_grid, smooth_closed, widths, write_gym_map)
from .validate import check, descriptors, extract_centerline

CANON_WIDTH = 2.0  # [m] median road width of generated base maps
HERE = Path(__file__).resolve().parent
BASE_DIR = HERE.parent / "base_maps"


def from_ribbon(out, width=CANON_WIDTH, res=RES):
    """Generator output (centerline, widths, islands in any unit) -> TrackMap at median road width ``width``."""
    C, wl, wr = out["C"], out["wl"], out["wr"]
    s = width / float(np.median(wl + wr))
    C, wl, wr = C * s, wl * s, wr * s
    n = left_normals(C)
    pts = np.vstack((C + n * wl[:, None], C - n * wr[:, None]))
    grid = canvas_for(pts, res, margin=1.5)
    rasterize_ribbon(grid, C, wl, wr)
    fill_polys(grid, [np.asarray(p) * s for p in out.get("islands", [])], 0)
    C = resample_closed(C, 0.1)
    C2, _ = extract_centerline(grid, C)  # the true middle of the rasterized road (also repairs offset spikes)
    if C2 is None:
        return None
    C = C2
    return TrackMap(grid, C, {"params": out.get("params", {})})


def _hint_from_folder(folder: Path, name: str):
    for f in [folder / "centerline.csv", folder / f"{name}_centerline.csv", *folder.glob("*_centerline.csv")]:
        if f.is_file():
            try:
                return np.loadtxt(f, delimiter=",", comments="#", usecols=(0, 1))
            except Exception:
                pass
    f = folder / f"{name}_wp.csv"
    if f.is_file():
        try:
            import pandas as pd
            d = pd.read_csv(f, comment="#")
            return d[["x_m", "y_m"]].to_numpy()
        except Exception:
            pass
    f = folder / "global_waypoints.json"
    if f.is_file():
        try:
            d = json.load(open(f))
            w = d["centerline_waypoints"]["wpnts"]
            return np.array([[p["x_m"], p["y_m"]] for p in w])
        except Exception:
            pass
    return None


def seal(grid: Grid, r_m, speck_m2=0.02):
    """Clean a scanned map: wall specks smaller than ``speck_m2`` become floor, and gaps in the walls narrower
    than 2 r_m are closed (morphological closing of the walls)."""
    wall = (grid.free == 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(wall, connectivity=8)
    small = np.where(stats[:, cv2.CC_STAT_AREA] * grid.res ** 2 < speck_m2)[0]
    small = small[small > 0]
    if len(small):
        wall[np.isin(lab, small)] = 0
    r = int(round(r_m / grid.res))
    if r > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        wall = cv2.morphologyEx(wall, cv2.MORPH_CLOSE, k)
    return Grid((1 - wall).astype(np.uint8), grid.origin.copy(), grid.res)


def _ring(grid, hint):
    """Seal the walls as little as possible so the track is a ring without shortcuts. Returns (grid, C, seal_m,
    single_route)."""
    from .validate import topology_ok
    first = None
    for r in (0.0, 0.1, 0.2, 0.3, 0.4):
        g = seal(grid, r)
        C, _ = extract_centerline(g, hint)
        if C is None:
            continue
        if first is None:
            first = (g, C, r)
        ok, _ = topology_ok(g, g.clearance(), C)
        if ok:
            return g, C, r, True
    if first is None:
        return None, None, None, False
    return (*first, False)


def solidify(tm: TrackMap, r=0.13):
    """Scanned maps often have walls that are only the thin outline the lidar saw, with unmapped floor behind
    them (inside the infield, around the track). Modifications then wear those 1-2 px lines through and the track
    becomes a hall. Make every floor pixel the car cannot reach (free space shrunk by r = about half the car width,
    grown back) a wall: the walls become solid, and the surfaces the lidar sees from the track stay where they
    were."""
    g = tm.grid
    clear = cv2.distanceTransform(g.free, cv2.DIST_L2, 3) * g.res
    n, lab = cv2.connectedComponents((clear > r).astype(np.uint8), connectivity=8)
    from .validate import sample
    ids = sample(lab, g, tm.C)
    ids = ids[ids > 0]
    if not len(ids):
        return tm
    reach = (lab == np.bincount(ids).argmax()).astype(np.uint8)
    k = 2 * int(math.ceil(r / g.res)) + 3
    reach = cv2.dilate(reach, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) & g.free
    tm.grid = Grid(reach.astype(np.uint8), g.origin, g.res)
    C2, _ = extract_centerline(tm.grid, tm.C)  # the middle of what is left
    if C2 is not None:
        tm.C = C2
    return tm


def from_gym_folder(folder, name=None, yaml_name=None):
    """A gym/ROS map folder -> TrackMap at its true scale: walls sealed, centerline extracted from the walls.
    Maps where the car could take another route (e.g. buildings with several hallway loops) are kept and marked
    ``single_route = False``; their instances skip the topology check."""
    folder = Path(folder)
    grid, y = read_gym_map(folder, yaml_name)
    name = name or (yaml_name or Path(y["image"]).stem)
    grid = resample_grid(grid, RES)
    hint = _hint_from_folder(folder, yaml_name or name)
    g, C, r, single = _ring(grid, hint)
    if C is None:
        return None
    if hint is not None and len(hint) > 10:  # the extracted line must be the track the map's own line describes
        from scipy.spatial import cKDTree
        d, _ = cKDTree(hint).query(C)
        if np.median(d) > 0.5 or not 0.7 < length(C) / length(resample_closed(hint, 0.1)) < 1.4:
            return None
    return solidify(TrackMap(g, C, {"native": True, "file": str(folder), "seal_m": r, "single_route": single}))


def from_image(path, meters_per_pixel=None, median_width=None):
    """A drawn black/white image (black = wall, white = floor). Scale from ``meters_per_pixel`` or else so the
    median road width is ``median_width`` (default 1.8 m). A sidecar ``<image>.yaml`` may give either key."""
    from PIL import Image
    path = Path(path)
    side = path.with_suffix(".yaml")
    if side.is_file():
        import yaml
        cfg = yaml.safe_load(open(side)) or {}
        meters_per_pixel = cfg.get("meters_per_pixel", meters_per_pixel)
        median_width = cfg.get("median_width", median_width)
    img = np.asarray(Image.open(path).convert("RGB"), dtype=np.int32)
    gray = img.mean(axis=2)
    colored = (img.max(axis=2) - img.min(axis=2)) > 80  # coloured marks count as floor
    free = ((gray > 128) | colored).astype(np.uint8)[::-1].copy()
    free = cv2.morphologyEx(free, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mpp = meters_per_pixel or 0.05
    grid = Grid(free, np.zeros(2), float(mpp))
    C, _ = extract_centerline(grid)
    if C is None:
        return None
    if meters_per_pixel is None:
        wl, wr, _, _ = widths(grid, C)
        mpp *= (median_width or 1.8) / float(np.median(wl + wr))
        grid = Grid(free, np.zeros(2), float(mpp))
    grid = resample_grid(grid, RES)
    g, C, r, single = _ring(grid, None)
    if C is None:
        return None
    return solidify(TrackMap(g, C, {"native": True, "file": str(path), "meters_per_pixel": mpp, "seal_m": r,
                                    "single_route": single}))


def from_centerline_shape(C_raw, w_rel, rng, ratio=None):
    """A circuit centerline (e.g. a real F1 track) as a new ribbon: length / median width = ``ratio`` (sampled in
    [30, 110]), keeping the circuit's relative width changes. Fine wiggles smaller than the new width are smoothed
    away first."""
    ratio = float(ratio or rng.uniform(30, 110))
    C = resample_closed(C_raw, length(C_raw) / 4000)
    L = length(C)
    w = L / ratio
    C = resample_closed(smooth_closed(C, 0.3 * w / (L / len(C))), w * 0.05)
    w_rel = np.interp(np.linspace(0, 1, len(C), endpoint=False), np.linspace(0, 1, len(w_rel), endpoint=False), w_rel)
    out = G._finish(C, w, {"ratio": ratio})
    if out is None:
        return None
    k = np.clip(w_rel / np.median(w_rel), 0.6, 1.6)
    k = np.interp(np.linspace(0, 1, len(out["C"]), endpoint=False), np.linspace(0, 1, len(k), endpoint=False), k)
    out["wl"] = out["wl"] * k
    out["wr"] = out["wr"] * k
    return out


def finalize(tm: TrackMap, source, name, gap=None):
    """Validate a base map and fill its meta. Returns the TrackMap or None."""
    clear = tm.grid.clearance()
    from .validate import sample
    if sample(clear, tm.grid, tm.C).min() < 0.15:
        tm.meta.update({"source": source, "name": name, "reject": "centerline runs through a wall or a gap the car "
                                                                  "does not fit through"})
        return None
    wl, wr, _, _ = widths(tm.grid, tm.C)
    d = descriptors(tm.C, wl, wr)
    max_lw = 110 if tm.meta.get("native") else 80  # real tracks: 11-110, most 15-60
    if source == "circuit":   # 2026-11-26: F1 circuits re-ribboned to 2.1 m have L/W 90-180 (14 of 25 were rejected)
        max_lw = 200
    if d["width_median"] > 4.5 or d["L_over_W"] > max_lw or d["L_over_W"] < 5:
        tm.meta.update({"source": source, "name": name,
                        "reject": f"proportions (median width {d['width_median']:.1f} m, L/W {d['L_over_W']:.0f})"})
        return None
    gap = gap if gap is not None else max(0.6, min(0.9 * d["width_min"], 0.8))
    ok, line, info = check(tm.grid, tm.C, gap, clear, need_topology=tm.meta.get("single_route", True))
    if not ok:
        tm.meta.update({"source": source, "name": name, "reject": info.get("reason")})
        return None
    tm.drive = line
    tm.start = (float(tm.C[0, 0]), float(tm.C[0, 1]),
                float(np.arctan2(*(tm.C[1] - tm.C[0])[::-1])))
    tm.meta.update({"source": source, "name": name, "descriptors": d, "check_gap": gap,
                    "check": {k: v for k, v in info.items() if k != "topology"}})
    return tm


def save(tm: TrackMap, name, root=BASE_DIR):
    """Write to <root>/<source>/<name>/ (one subfolder per source)."""
    return write_gym_map(tm, Path(root) / tm.meta["source"] / name, name)


def load(path, root=BASE_DIR):
    """Load a base map by its index path ``<source>/<name>``."""
    folder = Path(root) / path
    name = folder.name
    grid, _ = read_gym_map(folder, name)
    C = np.loadtxt(folder / "centerline_geometric.csv", delimiter=",", comments="#")
    meta = json.load(open(folder / "meta.json"))
    return TrackMap(grid, C, meta)
