"""Obstacles placed on a TrackMap so that a passage of at least ``gap`` stays open.

Types (sizes in meters, before the width scaling):
  box         rectangle, any angle                         size [a, b] ranges
  parked_car  car-sized rectangle aligned with the track   width, length
  pillar      circle or square                             size
  wall_bump   half ellipse attached to a wall              depth, length
  chicane     2-4 blocks alternately on the left and right wall, spacing along the track
  island      large blob in a wide part, two lanes around it
  cone_row    row of small cones from a wall into the track, too dense to drive through
  divider     thin wall 1-5 m long roughly along the track (slightly angled), a lane on BOTH sides
  debris      irregular, partly concave lump
  l_shape     two bars at a right angle
  cluster     2-5 small items close together
Islands and dividers need two lanes: where the road is too narrow, it is widened around them first.

Every obstacle's size is multiplied by (local road width / 2 m) ** gamma, so bigger tracks get bigger obstacles,
and then capped so that ``gap`` stays open next to it. After drawing, a local check verifies that the car (as a
disc of diameter ``gap``) can still get from 2.5 m before to 2.5 m after the obstacle; otherwise the obstacle is
removed and placed again (a few tries).
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .core import CAR_WIDTH, Grid, arclength, fill_polys, left_normals, length, tangents, widths


def _rect(c, t, n, along, lat):
    return np.array([c + t * along / 2 + n * lat / 2, c - t * along / 2 + n * lat / 2,
                     c - t * along / 2 - n * lat / 2, c + t * along / 2 - n * lat / 2])


def _rot(v, a):
    c, s = math.cos(a), math.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def _ellipse(c, t, n, a_along, b_lat, half=False, k=20):
    th = np.linspace(-math.pi / 2, math.pi / 2, k) if half else np.linspace(0, 2 * math.pi, k, endpoint=False)
    return np.array([c + t * a_along * math.sin(x) + n * b_lat * math.cos(x) for x in th])


def _lat_extent(poly, c, n):
    d = (np.asarray(poly) - c) @ n
    return float(d.min()), float(d.max())


def _local_ok(grid: Grid, C, i, gap, around_m=2.5, ds=0.1):
    """Can a disc of diameter ``gap`` get from C[i - k] to C[i + k] in the neighbourhood?"""
    n = len(C)
    k = int(around_m / ds)
    a, b = C[(i - k) % n], C[(i + k) % n]
    pad = 2.0 + gap
    lo = np.floor(grid.to_px(np.minimum(a, b) - around_m - pad)).astype(int)
    hi = np.ceil(grid.to_px(np.maximum(a, b) + around_m + pad)).astype(int)
    h, w = grid.free.shape
    lo, hi = np.maximum(lo, 0), np.minimum(hi, [w - 1, h - 1])
    crop = grid.free[lo[1]:hi[1] + 1, lo[0]:hi[0] + 1]
    er = (cv2.distanceTransform(crop, cv2.DIST_L2, 3) * grid.res >= gap / 2).astype(np.uint8)
    _, lab = cv2.connectedComponents(er, connectivity=8)
    pa = np.rint(grid.to_px(a)).astype(int) - lo
    pb = np.rint(grid.to_px(b)).astype(int) - lo
    for p in (pa, pb):
        if not (0 <= p[0] < er.shape[1] and 0 <= p[1] < er.shape[0]):
            return False
    la, lb = lab[pa[1], pa[0]], lab[pb[1], pb[0]]
    return bool(la > 0 and la == lb)


def _u(rng, r):
    return float(rng.uniform(*r)) if np.ndim(r) else float(r)


def _shape(kind, cfg, rng, t, n, m):
    """Polygons of a free-standing obstacle around the origin (axes t along, n across the track)."""
    if kind == "box":
        a, b = _u(rng, cfg["size"]) * m, _u(rng, cfg["size"]) * m
        ang = rng.uniform(0, math.pi)
        return [_rect(np.zeros(2), _rot(t, ang), _rot(n, ang), a, b)]
    if kind == "parked_car":
        bw, bl = _u(rng, cfg["width"]) * m, _u(rng, cfg["length"]) * m
        ang = rng.normal(0, 0.12)
        return [_rect(np.zeros(2), _rot(t, ang), _rot(n, ang), bl, bw)]
    if kind == "pillar":
        d = _u(rng, cfg["size"]) * m
        if rng.uniform() < 0.5:
            return [_ellipse(np.zeros(2), t, n, d / 2, d / 2)]
        ang = rng.uniform(0, math.pi / 2)
        return [_rect(np.zeros(2), _rot(t, ang), _rot(n, ang), d, d)]
    if kind == "debris":  # irregular, partly concave lump (a bag, a piece of furniture, a heap)
        r = _u(rng, cfg["size"]) * m / 2
        k = int(rng.integers(6, 12))
        ang = np.sort(rng.uniform(0, 2 * math.pi, k))
        rr = r * rng.uniform(0.35, 1.0, k)
        return [np.outer(rr * np.cos(ang), t) + np.outer(rr * np.sin(ang), n)]
    if kind == "l_shape":  # two bars at a right angle (a table edge, two boards)
        a, b = _u(rng, cfg["arm"]) * m, _u(rng, cfg["arm"]) * m
        th = _u(rng, cfg["thickness"])
        ang = rng.uniform(0, 2 * math.pi)
        tt, nn = _rot(t, ang), _rot(n, ang)
        return [_rect(tt * a / 2, tt, nn, a, th), _rect(nn * b / 2, tt, nn, th, b)]
    if kind == "cluster":  # a few small items close together (cones, bottles, small boxes)
        k = int(rng.integers(cfg["n"][0], cfg["n"][1] + 1))
        R = _u(rng, cfg["radius"]) * m
        items = []
        for _ in range(k):
            d = _u(rng, cfg["item"])
            q = rng.uniform(-R, R, 2)
            if rng.uniform() < 0.5:
                items.append(_ellipse(t * q[0] + n * q[1], t, n, d / 2, d / 2, k=10))
            else:
                a2 = rng.uniform(0, math.pi)
                items.append(_rect(t * q[0] + n * q[1], _rot(t, a2), _rot(n, a2), d, d))
        return items
    return None


def make(kind, cfg, rng, c, t, n, wl, wr, gap, m):
    """Polygons (list) of one obstacle of ``kind`` at center-line point c (tangent t, left normal n) where the road
    reaches wl to the left and wr to the right. ``m`` = size multiplier. Free-standing shapes that are wider than
    the room next to the minimum gap are shrunk to fit (down to 40 %). None if it cannot fit."""
    W = wl + wr
    room = W - gap  # lateral space an obstacle may take
    if room < 0.1:
        return None
    shape = _shape(kind, cfg, rng, t, n, m)
    if shape is not None:
        allp = np.vstack(shape)
        ctr = allp.mean(axis=0)
        shape = [q - ctr for q in shape]
        e = float(np.ptp(np.vstack(shape) @ n))
        if e > 0.95 * room:
            f = 0.95 * room / e
            if f < 0.4:
                return None
            shape = [q * f for q in shape]
            e *= f
        lo = float((np.vstack(shape) @ n).min())
        for _ in range(20):  # lateral position: one side keeps the gap
            y = rng.uniform(-wr - lo, wl - (lo + e))
            gl, gr = wl - (y + lo + e), (y + lo) + wr
            if max(gl, gr) >= gap:
                return [q + c + n * y for q in shape]
        return None
    if kind == "wall_bump":
        depth = min(_u(rng, cfg["depth"]) * m, room * 0.95)
        ln = _u(rng, cfg["length"]) * m
        if rng.uniform() < 0.5:
            return [_ellipse(c + n * (wl + 0.05), t, -n, ln / 2, depth + 0.05, half=True)]
        return [_ellipse(c - n * (wr + 0.05), t, n, ln / 2, depth + 0.05, half=True)]
    if kind == "island":
        size = _u(rng, cfg["size"]) * m
        size = min(size, W - 2 * gap - 0.1)
        if size < 0.4:
            return None
        y = rng.uniform(-(W - 2 * gap - size) / 2, (W - 2 * gap - size) / 2) + (wl - wr) / 2
        k = 12
        ang = np.sort(rng.uniform(0, 2 * math.pi, k))
        rr = size / 2 * rng.uniform(0.65, 1.0, k)
        ln = rng.uniform(1.0, 2.5)  # islands are longer than wide
        p = c + n * y
        pts = [p + t * ln * r * math.cos(a) + n * r * math.sin(a) for a, r in zip(ang, rr)]
        e0, e1 = _lat_extent(pts, c, n)
        if wl - e1 < gap or e0 + wr < gap:
            return None
        return [np.array(pts)]
    if kind == "cone_row":
        cone = _u(rng, cfg["cone"])
        extent = min(room * rng.uniform(0.4, 1.0), room)
        k = max(int(extent / (cone + 0.12)), 2)
        slant = rng.uniform(-1.0, 1.0)
        left = rng.uniform() < 0.5
        polys = []
        for j in range(k):
            y = (wl - cone / 2 - j * extent / k) if left else (-wr + cone / 2 + j * extent / k)
            polys.append(_ellipse(c + n * y + t * slant * j * extent / k, t, n, cone / 2, cone / 2, k=10))
        return polys
    raise ValueError(kind)


def _clear_of_walls(free_before, grid, polys, gap):
    """True if the new obstacle keeps ``gap`` to every wall and earlier obstacle (islands, dividers: two lanes)."""
    P = np.vstack(polys)
    lo = np.floor(grid.to_px(P.min(axis=0) - gap - 0.2)).astype(int)
    hi = np.ceil(grid.to_px(P.max(axis=0) + gap + 0.2)).astype(int)
    h, w = free_before.shape
    lo, hi = np.maximum(lo, 0), np.minimum(hi, [w - 1, h - 1])
    crop = free_before[lo[1]:hi[1] + 1, lo[0]:hi[0] + 1]
    if crop.size == 0:
        return False
    d = cv2.distanceTransform(crop, cv2.DIST_L2, 3) * grid.res
    mask = np.zeros_like(crop)
    from .core import _poly_px, Grid as _G
    sub = _G(mask, grid.origin + lo * grid.res, grid.res)
    cv2.fillPoly(mask, [_poly_px(sub, np.asarray(q)) for q in polys], 1, shift=3)
    vals = d[mask > 0]
    return bool(len(vals) and vals.min() >= gap * 0.95)


def place_obstacles(tm, rng, cfg, gap, start_idx=0, start_clear=3.0, ds=0.1):
    """Place obstacles per ``cfg`` (count range, gamma range, min_spacing, types with weights and sizes).
    Islands come first: where the road is too narrow for one, it is widened around the island first (two lanes
    of at least 1.15 gap). Returns the list of placed obstacles (also stored on tm)."""
    count = int(rng.integers(cfg["count"][0], cfg["count"][1] + 1))
    gamma = _u(rng, cfg.get("size_width_exponent", [0.0, 0.0]))
    types = cfg["types"]
    names = [k for k in types if types[k].get("weight", 1) > 0]
    p = np.array([types[k].get("weight", 1.0) for k in names])
    p /= p.sum()
    two_lane = ("island", "divider")  # need a lane on both sides: the road is widened around them first
    kinds = sorted((names[rng.choice(len(names), p=p)] for _ in range(count)), key=lambda k: k not in two_lane)
    forced = {}  # index -> (kind, size or length) the road was widened for
    n_two = sum(k in two_lane for k in kinds)
    if n_two:
        from . import modifiers as M
        C0, s0, L0 = tm.C, arclength(tm.C), length(tm.C)
        ws = M.Widths(tm)
        for kind in kinds[:n_two]:
            for _try in range(10):
                i = int(rng.integers(len(C0)))
                if min(abs(s0[i] - s0[start_idx]), L0 - abs(s0[i] - s0[start_idx])) < start_clear + 4:
                    continue
                if any(min(abs(s0[i] - s0[j]), L0 - abs(s0[i] - s0[j])) < 12 for j in forced):
                    continue
                lane = rng.uniform(gap * 1.15, max(gap * 1.15, 1.6))
                if kind == "island":
                    size = _u(rng, types["island"]["size"])
                    ln = size * rng.uniform(1.0, 2.5)
                    need = size + 2 * lane - (ws.wl2[i] + ws.wr2[i])
                    h = M._taper(s0, s0[i], ln / 2 + 0.5, 2.0, L0)
                else:
                    size = _u(rng, types["divider"]["length"])
                    th = types["divider"]["thickness"][1]
                    h = M._taper(s0, s0[i], size / 2 + 0.6, 1.5, L0)
                    need = th + 2 * lane - (ws.wl2 + ws.wr2)
                    need = float(np.max(np.where(h > 0.99, need, -1e9)))
                if need > 0:
                    ws.wl2 = ws.wl2 + need / 2 * h
                    ws.wr2 = ws.wr2 + need / 2 * h
                forced[i] = (kind, size)
                break
        if forced:
            from .validate import lanes_merged, merge_pairs, topology_ok
            backup = (tm.grid.free.copy(), tm.grid.origin.copy(), tm.C.copy())
            m0 = merge_pairs(tm.grid, tm.C, tm.grid.clearance())
            ws.apply(floor=None)
            cl = tm.grid.clearance()
            if not topology_ok(tm.grid, cl, tm.C)[0] or lanes_merged(tm.grid, tm.C, cl, m0):  # merged two parts
                tm.grid.free, tm.grid.origin, tm.C = backup
                forced = {}
                kinds = [k for k in kinds if k not in two_lane]
        if forced:
            # the centerline moved a little: find each one's new index
            from scipy.spatial import cKDTree
            tree = cKDTree(tm.C)
            forced = {int(tree.query(C0[i])[1]): v for i, v in forced.items()}
    C = tm.C
    g = tm.grid
    s, L = arclength(C), length(C)
    T, N = tangents(C), left_normals(C)
    wl, wr, _, _ = widths(g, C)
    used = []  # arc positions taken
    spacing = cfg.get("min_spacing", 1.5)
    placed = []
    pre = {"island": [], "divider": []}
    for i, (kind, size) in forced.items():
        pre[kind].append((i, size))
    for kind in kinds:
        for _try in range(15):
            length_m = None
            if kind in pre and pre[kind]:
                i, size = pre[kind].pop()
                cfg_k = dict(types[kind], size=[size, size]) if kind == "island" else types[kind]
                length_m = size if kind == "divider" else None
            else:
                i = int(rng.integers(len(C)))
                cfg_k = types[kind]
            si = s[i]
            if min(abs(si - s[start_idx]), L - abs(si - s[start_idx])) < start_clear:
                continue
            if any(min(abs(si - u), L - abs(si - u)) < spacing for u in used):
                continue
            m = (max(wl[i] + wr[i], 0.5) / 2.0) ** gamma
            if kind == "chicane":
                polys, idxs = _chicane(types[kind], rng, C, T, N, wl, wr, i, gap, m, ds)
            elif kind == "divider":
                polys, idxs = _divider(types[kind], rng, C, T, N, wl, wr, i, gap, ds, length_m)
            else:
                polys = make(kind, cfg_k, rng, C[i], T[i], N[i], wl[i], wr[i], gap, 1.0 if kind == "island" else m)
                idxs = [i]
            if not polys:
                continue
            backup = g.free.copy()
            if kind in two_lane and not _clear_of_walls(backup, g, polys, gap):
                continue  # an island or divider must not touch a wall: a lane on both sides
            fill_polys(g, polys, 0)
            if all(_local_ok(g, C, j, gap) for j in idxs):
                used.extend(s[j] for j in idxs)
                placed.append({"type": kind, "polys": [np.asarray(q).round(3).tolist() for q in polys]})
                break
            g.free = backup
    tm.obstacles = placed
    tm.meta["obstacles_requested"] = int(count)
    return placed


def _divider(cfg, rng, C, T, N, wl, wr, i, gap, ds, length_m=None):
    """A thin wall of 1-5 m roughly along the track (slightly angled), with a lane of at least ``gap`` on both
    sides: it follows the centerline's curve, offset sideways by a small drift."""
    from shapely.geometry import LineString
    n = len(C)
    ln = length_m or _u(rng, cfg["length"])
    th = _u(rng, cfg["thickness"])
    a = _u(rng, cfg["angle"])
    k = max(int(ln / 2 / ds), 2)
    idx = np.arange(i - k, i + k + 1) % n
    sl = (np.arange(-k, k + 1) * ds)
    for drift in (a, a / 2, 0.0):
        y = (wl[i] - wr[i]) / 2 + rng.uniform(-0.1, 0.1) + math.tan(drift) * sl
        if np.all(wl[idx] - (y + th / 2) >= gap) and np.all(y - th / 2 + wr[idx] >= gap):
            P = C[idx] + N[idx] * y[:, None]
            poly = LineString(P).buffer(th / 2, cap_style=2, join_style=2)
            return [np.asarray(poly.exterior.coords)[:-1]], [int(idx[0]), i, int(idx[-1])]
    return None, []


def _chicane(cfg, rng, C, T, N, wl, wr, i, gap, m, ds):
    k = int(rng.integers(cfg["n"][0], cfg["n"][1] + 1))
    sp = _u(rng, cfg["spacing"])
    left = rng.uniform() < 0.5
    polys, idxs = [], []
    for j in range(k):
        q = (i + int(round(j * sp / ds))) % len(C)
        W = wl[q] + wr[q]
        room = W - gap
        if room < 0.1:
            return None, []
        e = room * rng.uniform(0.5, 1.0)
        along = _u(rng, cfg["size"]) * m
        y = (wl[q] - e / 2) if left else (-wr[q] + e / 2)
        polys.append(_rect(C[q] + N[q] * (y + (0.05 if left else -0.05)), T[q], N[q], along, e + 0.1))
        idxs.append(q)
        left = not left
    return polys, idxs
