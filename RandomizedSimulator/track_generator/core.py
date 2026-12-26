"""Geometry and map I/O shared by the track generators, modifiers, validation and sampler.

Conventions
-----------
* A map is a boolean-like ``uint8`` array ``free`` (1 = drivable floor, 0 = wall or unknown) with
  ``free[row, col]``, row 0 = lowest y. World point (x, y) = origin + (col, row) * res.
  This is the gym's layout after its loader flips the PNG.
* A centerline ``C`` is an (N, 2) closed polyline in meters, last point not repeated, in driving direction.
* Left is the left of the driving direction; ``wl``/``wr`` are distances from C to the wall on that side.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml
from numba import njit
from PIL import Image

RES = 0.05  # [m/px] of every base map and instance

# Car (settings/car_parameters.yml): 0.25 m wide, 0.38 m long, wheelbase lf + lr = 0.25 m, steering +-0.6 rad
CAR_WIDTH = 0.25
CAR_LENGTH = 0.38
WHEELBASE = 0.25
MAX_STEER = 0.6
MIN_TURN_RADIUS = WHEELBASE / math.tan(MAX_STEER)  # 0.366 m


# ---------------------------------------------------------------- polylines
def seg_lengths(C):
    return np.linalg.norm(np.roll(C, -1, axis=0) - C, axis=1)


def arclength(C):
    return np.concatenate(([0.0], np.cumsum(seg_lengths(C))[:-1]))


def length(C):
    return float(seg_lengths(C).sum())


def resample_closed(C, ds=0.1):
    """Evenly spaced points every ~ds meters along the closed polyline."""
    C = np.asarray(C, dtype=np.float64)
    keep = np.r_[True, np.linalg.norm(np.diff(C, axis=0), axis=1) > 1e-9]
    C = C[keep]
    if np.linalg.norm(C[0] - C[-1]) < 1e-9:
        C = C[:-1]
    P = np.vstack((C, C[:1]))
    s = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))))
    n = max(int(round(s[-1] / ds)), 8)
    t = np.linspace(0.0, s[-1], n, endpoint=False)
    return np.column_stack((np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])))


def smooth_closed(C, sigma_pts):
    """Gaussian smoothing along a closed polyline, sigma in points."""
    if sigma_pts <= 0:
        return C.copy()
    r = int(3 * sigma_pts) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_pts) ** 2)
    k /= k.sum()
    n = len(C)
    if n < 2 * r + 1:
        r = (n - 1) // 2
        k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_pts) ** 2)
        k /= k.sum()
    P = np.vstack((C[-r:], C, C[:r]))
    return np.column_stack([np.convolve(P[:, j], k, mode="valid") for j in range(2)])


def tangents(C):
    d = np.roll(C, -1, axis=0) - np.roll(C, 1, axis=0)
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)


def left_normals(C):
    t = tangents(C)
    return np.column_stack((-t[:, 1], t[:, 0]))


def headings(C):
    t = tangents(C)
    return np.arctan2(t[:, 1], t[:, 0])


def curvature(C):
    """Signed curvature (left turn positive) of a closed polyline, per point."""
    a, b, c = np.roll(C, 1, axis=0), C, np.roll(C, -1, axis=0)
    ab, bc, ca = b - a, c - b, a - c
    cross = ab[:, 0] * bc[:, 1] - ab[:, 1] * bc[:, 0]
    den = np.linalg.norm(ab, axis=1) * np.linalg.norm(bc, axis=1) * np.linalg.norm(ca, axis=1)
    return 2.0 * cross / np.maximum(den, 1e-12)


def signed_area(C):
    x, y = C[:, 0], C[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def is_simple(C):
    from shapely.geometry import LinearRing
    try:
        return LinearRing(C).is_simple
    except Exception:
        return False


def ribbon_self_clearance(C, ignore_arc):
    """Smallest distance between two points of C that are more than ``ignore_arc`` apart along C (arc, both ways).
    A ribbon of total width w around C stays a single, non-overlapping corridor with walls of thickness t only if
    this is above w + t."""
    from scipy.spatial import cKDTree
    s = arclength(C)
    L = length(C)
    tree = cKDTree(C)
    best = np.inf
    r = 2.0 * ignore_arc
    pairs = tree.query_pairs(r, output_type="ndarray")
    if len(pairs):
        da = np.abs(s[pairs[:, 0]] - s[pairs[:, 1]])
        da = np.minimum(da, L - da)
        far = pairs[da > ignore_arc]
        if len(far):
            best = float(np.min(np.linalg.norm(C[far[:, 0]] - C[far[:, 1]], axis=1)))
    return best


# ---------------------------------------------------------------- grids
@dataclass
class Grid:
    free: np.ndarray  # uint8 0/1
    origin: np.ndarray  # (2,) world position of pixel (0, 0)
    res: float = RES

    def to_px(self, P):
        return (np.asarray(P) - self.origin) / self.res

    def to_world(self, px):
        return np.asarray(px) * self.res + self.origin

    @property
    def shape(self):
        return self.free.shape

    def clearance(self):
        """Distance [m] from every free pixel to the nearest wall pixel (0 on walls)."""
        return cv2.distanceTransform(self.free, cv2.DIST_L2, 3) * self.res


def canvas_for(points, res=RES, margin=1.5):
    lo = points.min(axis=0) - margin
    hi = points.max(axis=0) + margin
    w = int(math.ceil((hi[0] - lo[0]) / res)) + 1
    h = int(math.ceil((hi[1] - lo[1]) / res)) + 1
    return Grid(np.zeros((h, w), np.uint8), lo.astype(np.float64), res)


_SHIFT = 3  # sub-pixel bits for cv2 polygon drawing


def _poly_px(grid, P):
    return np.round(grid.to_px(P) * (1 << _SHIFT)).astype(np.int32).reshape(-1, 1, 2)


def fill_polys(grid, polys, value):
    """Fill polygons (a list of (k, 2) arrays, or one (M, k, 2) array of equal-sized ones) with ``value``."""
    if polys is None or len(polys) == 0:
        return
    if isinstance(polys, np.ndarray) and polys.ndim == 3:
        arr = np.round(grid.to_px(polys.reshape(-1, 2)) * (1 << _SHIFT)).astype(np.int32).reshape(len(polys), -1, 1, 2)
        pts = list(arr)
    else:
        pts = [_poly_px(grid, np.asarray(p)) for p in polys]
    cv2.fillPoly(grid.free, pts, int(value), lineType=cv2.LINE_8, shift=_SHIFT)


def ribbon_quads(C, A, B):
    """Quads between boundaries A and B (both (N, 2) around closed C): segment i is A_i, A_i+1, B_i+1, B_i."""
    A1, B1 = np.roll(A, -1, axis=0), np.roll(B, -1, axis=0)
    return np.stack((A, A1, B1, B), axis=1)


def rasterize_ribbon(grid, C, wl, wr):
    n = left_normals(C)
    L = C + n * wl[:, None]
    R = C - n * wr[:, None]
    quads = ribbon_quads(C, L, R)
    fill_polys(grid, quads, 1)
    # discs of the smaller half width at every point: close the slivers the quads leave inside sharp corners
    px = np.round(grid.to_px(C) * (1 << _SHIFT)).astype(np.int32)
    rad = np.round(np.minimum(wl, wr) / grid.res * (1 << _SHIFT)).astype(np.int32)
    for (x, y), r in zip(px, rad):
        cv2.circle(grid.free, (int(x), int(y)), int(r), 1, -1, lineType=cv2.LINE_8, shift=_SHIFT)


@njit(cache=True)
def _raycast(free, px, py, dx, dy, step, kmax):
    n = px.shape[0]
    h, w = free.shape
    dist = np.empty(n)
    thick = np.empty(n)
    for i in range(n):
        d0 = -1.0
        t = -1.0
        for k in range(1, kmax + 1):
            x = px[i] + dx[i] * k * step
            y = py[i] + dy[i] * k * step
            xi = int(x + 0.5)
            yi = int(y + 0.5)
            f = 0 <= xi < w and 0 <= yi < h and free[yi, xi] > 0
            if d0 < 0.0:
                if not f:
                    d0 = k * step
            elif f:
                t = k * step - d0
                break
        if d0 < 0.0:
            d0 = kmax * step
        if t < 0.0:
            t = kmax * step
        dist[i] = d0
        thick[i] = t
    return dist, thick


def raycast(grid, P, D, max_m=10.0, step_px=0.7):
    """Along rays from points P (N, 2) in unit directions D: distance [m] to the first wall pixel, and the thickness
    [m] of that wall along the ray (until free again, capped at max_m)."""
    p0 = grid.to_px(P)
    kmax = int(max_m / grid.res / step_px)
    d, t = _raycast(grid.free, np.ascontiguousarray(p0[:, 0]), np.ascontiguousarray(p0[:, 1]),
                    np.ascontiguousarray(D[:, 0], dtype=np.float64), np.ascontiguousarray(D[:, 1], dtype=np.float64),
                    float(step_px), kmax)
    return d * grid.res, t * grid.res


def widths(grid, C, max_m=10.0):
    """(wl, wr, tl, tr): wall distance and wall thickness on the left and right of C, along the normals."""
    n = left_normals(C)
    wl, tl = raycast(grid, C, n, max_m)
    wr, tr = raycast(grid, C, -n, max_m)
    return wl, wr, tl, tr


def recenter(grid, C, iters=2, ds=0.1, smooth_m=0.4):
    """Move C to the midpoint between the walls along its normals, smoothed and resampled."""
    for _ in range(iters):
        wl, wr, _, _ = widths(grid, C)
        C = C + left_normals(C) * ((wl - wr) / 2.0)[:, None]
        C = resample_closed(smooth_closed(resample_closed(C, ds), smooth_m / ds), ds)
    return C


# ---------------------------------------------------------------- map container and gym I/O
@dataclass
class TrackMap:
    grid: Grid
    C: np.ndarray  # centerline, closed, driving direction
    meta: dict = field(default_factory=dict)
    drive: np.ndarray | None = None  # obstacle-aware line the slow-lap check drove; == C without obstacles
    start: tuple | None = None  # (x, y, yaw)
    obstacles: list = field(default_factory=list)  # [{"type": ..., "poly": [[x, y], ...]}]

    def copy(self):
        return TrackMap(Grid(self.grid.free.copy(), self.grid.origin.copy(), self.grid.res), self.C.copy(),
                        json.loads(json.dumps(self.meta)), None if self.drive is None else self.drive.copy(),
                        self.start, list(self.obstacles))


def read_gym_map(folder, name=None):
    """Read ``<folder>/<name>.yaml`` + its image as a Grid (unknown pixels count as wall)."""
    folder = Path(folder)
    if name is None:
        cand = sorted(folder.glob("*.yaml"))
        name = cand[0].stem
    with open(folder / f"{name}.yaml", encoding="utf-8") as f:
        y = yaml.safe_load(f)
    path = folder / Path(y["image"]).name
    if not path.is_file():  # yaml points elsewhere (absolute path of the author, renamed file)
        for ext in (".pgm", ".png", ".jpg"):
            if (folder / f"{name}{ext}").is_file():
                path = folder / f"{name}{ext}"
                break
    img = np.asarray(Image.open(path).convert("L"), dtype=np.float64)
    negate = int(y.get("negate", 0))
    p_occ = img / 255.0 if negate else (255.0 - img) / 255.0
    free = (p_occ < float(y.get("free_thresh", 0.196))).astype(np.uint8)
    free = np.ascontiguousarray(free[::-1])  # row 0 = lowest y
    res = float(y["resolution"])
    origin = np.array(y["origin"][:2], dtype=np.float64)
    return Grid(free, origin, res), y


def resample_grid(grid, res=RES):
    if abs(grid.res - res) < 1e-9:
        return grid
    f = grid.res / res
    h, w = grid.free.shape
    img = cv2.resize(grid.free.astype(np.float32), (max(1, round(w * f)), max(1, round(h * f))),
                     interpolation=cv2.INTER_LINEAR)
    return Grid((img > 0.5).astype(np.uint8), grid.origin.copy(), res)


def write_gym_map(tm: TrackMap, folder, name, speed_mps=None):
    """Write a gym-loadable map folder: <name>.png/.yaml, centerline.csv (the drive line with wall distances),
    <name>_wp.csv (same line in the raceline format, speeds from curvature), meta.json."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    g = tm.grid
    Image.fromarray((g.free * 255).astype(np.uint8)[::-1]).save(folder / f"{name}.png")
    line = tm.drive if tm.drive is not None else tm.C
    sx, sy, syaw = tm.start if tm.start is not None else (*line[0], float(headings(line)[0]))
    with open(folder / f"{name}.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump({"image": f"{name}.png", "resolution": float(g.res),
                        "origin": [float(g.origin[0]), float(g.origin[1]), 0.0], "negate": 0,
                        "occupied_thresh": 0.65, "free_thresh": 0.196,
                        "starting_positions": [[float(sx), float(sy), float(syaw)]]}, f, sort_keys=False)
    wl, wr, _, _ = widths(g, line)
    np.savetxt(folder / "centerline.csv", np.column_stack((line, wr, wl)), delimiter=",", fmt="%.4f",
               header="x_m,y_m,w_tr_right_m,w_tr_left_m")
    k = curvature(line)
    v = np.minimum(np.sqrt(0.5 * 9.81 / np.maximum(np.abs(k), 1e-3)), 6.0) if speed_mps is None \
        else np.full(len(line), speed_mps)
    psi = headings(line) - math.pi / 2  # the loader adds pi/2
    wp = np.column_stack((arclength(line), line, psi, k, v, np.zeros(len(line)), wr, wl))
    np.savetxt(folder / f"{name}_wp.csv", wp, delimiter=",", fmt="%.5f",
               header="s_m,x_m,y_m,psi_rad,kappa_radpm,vx_mps,ax_mps2,d_right_iqp,d_left_iqp", comments="")
    meta = dict(tm.meta)
    meta["obstacles"] = tm.obstacles
    with open(folder / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, default=_json_default)
    np.savetxt(folder / "centerline_geometric.csv", tm.C, delimiter=",", fmt="%.4f", header="x_m,y_m")
    return folder


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))
