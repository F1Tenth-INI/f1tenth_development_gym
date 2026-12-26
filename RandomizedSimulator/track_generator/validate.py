"""Driveability checks, centerline extraction and descriptors.

A map is driveable for a minimum gap ``gap`` when
  1. the track is a ring without shortcuts: in the free space shrunk by half a car width, cutting the track at two
     gates half a lap apart splits it into two parts (``topology_ok``),
  2. a line exists around the lap that keeps ``gap / 2`` from every wall and obstacle: the centerline where it is
     that clear, detours found by a shortest-path search elsewhere (``drive_line``),
  3. a kinematic car (our car's size, wheelbase and steering limit) completes a lap following that line slowly with
     pure pursuit, without touching anything (``slow_lap``).
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit

from .core import (CAR_LENGTH, CAR_WIDTH, MAX_STEER, WHEELBASE, Grid, arclength, curvature, left_normals, length,
                   resample_closed, signed_area, smooth_closed, widths)


# ---------------------------------------------------------------- centerline of a raster map
def track_component(grid: Grid, hint=None):
    """Mask of the free component that is the track: the one containing most ``hint`` points (an (N, 2) line in
    world coordinates) or else the ring-shaped component with the narrowest road."""
    free = grid.free.copy()
    free[0, :] = free[-1, :] = free[:, 0] = free[:, -1] = 0
    n, lab, stats, _ = cv2.connectedComponentsWithStats(free, connectivity=8)
    if n <= 1:
        return None
    if hint is not None:
        px = np.rint(grid.to_px(hint)).astype(int)
        ok = (px[:, 0] >= 0) & (px[:, 0] < free.shape[1]) & (px[:, 1] >= 0) & (px[:, 1] < free.shape[0])
        ids = lab[px[ok, 1], px[ok, 0]]
        ids = ids[ids > 0]
        if len(ids):
            return lab == np.bincount(ids).argmax()
    clear = cv2.distanceTransform(free, cv2.DIST_L2, 3)
    best, best_score = None, np.inf
    big = stats[1:, cv2.CC_STAT_AREA].max()
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 0.05 * big:
            continue
        m = lab == i
        holes = _holes(m)
        if not holes:
            continue
        score = float(np.median(clear[m]))
        if score < best_score:
            best, best_score = m, score
    return best


def _holes(mask):
    """Connected components of ~mask that do not touch the image border."""
    inv = (~mask).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    border = set(np.unique(np.concatenate((lab[0], lab[-1], lab[:, 0], lab[:, -1]))))
    return [(i, stats[i, cv2.CC_STAT_AREA]) for i in range(1, n) if i not in border]


def extract_centerline(grid: Grid, hint=None, ds=0.1):
    """Centerline of a ring-shaped track: the curve equally far from the infield (largest hole of the track
    component) and from everything else that is not track. Returns (C, track_mask) or (None, None)."""
    from skimage.measure import find_contours
    m = track_component(grid, hint)
    if m is None:
        return None, None
    inv = (~m).astype(np.uint8)
    n, lab = cv2.connectedComponents(inv, connectivity=4)
    holes = _holes(m)
    if not holes:
        return None, None
    infield = max(holes, key=lambda h: h[1])[0]
    is_in = lab == infield
    d_in = cv2.distanceTransform((~is_in).astype(np.uint8), cv2.DIST_L2, 3)
    other = (~m) & (~is_in)
    other[0, :] = other[-1, :] = other[:, 0] = other[:, -1] = True
    d_out = cv2.distanceTransform((~other).astype(np.uint8), cv2.DIST_L2, 3)
    f = (d_out - d_in).astype(np.float64)
    cs = find_contours(f, 0.0)
    best, best_len = None, 0.0
    for c in cs:
        if np.linalg.norm(c[0] - c[-1]) > 1.5:
            continue
        rows, cols = np.rint(c[:, 0]).astype(int), np.rint(c[:, 1]).astype(int)
        inside = m[np.clip(rows, 0, m.shape[0] - 1), np.clip(cols, 0, m.shape[1] - 1)].mean()
        L = np.linalg.norm(np.diff(c, axis=0), axis=1).sum()
        if inside > 0.8 and L > best_len:
            best, best_len = c, L
    if best is None:
        return None, None
    C = grid.to_world(best[:, ::-1])
    C = resample_closed(smooth_closed(resample_closed(C, ds), 2.0), ds)
    if hint is not None and len(hint) > 10:  # same driving direction and start as the hint
        if np.sign(signed_area(C)) != np.sign(signed_area(np.asarray(hint, dtype=float))):
            C = C[::-1].copy()
        C = np.roll(C, -int(np.argmin(np.linalg.norm(C - np.asarray(hint[0]), axis=1))), axis=0)
    elif signed_area(C) < 0:
        C = C[::-1].copy()
    return C, m


# ---------------------------------------------------------------- 1. topology
def topology_ok(grid: Grid, clear, C, r=CAR_WIDTH / 2 + 0.03):
    """No shortcut: with the free space shrunk by r, two gates (narrowest cross sections about half a lap apart)
    split the ring into exactly the two halves of the lap."""
    wl, wr, _, _ = widths(grid, C)
    n = len(C)
    from scipy.ndimage import median_filter
    W = median_filter(wl + wr, size=11, mode="wrap") + 1e-3 * np.abs(curvature(C))  # robust to specks
    i1 = int(np.argmin(np.where((np.arange(n) < n // 2), W, np.inf)))
    lo, hi = i1 + n // 4, i1 + 3 * n // 4
    idx = np.arange(lo, hi) % n
    i2 = int(idx[np.argmin(W[idx])])
    er = (clear > r).astype(np.uint8)
    nrm = left_normals(C)
    cap = 2.5 * float(np.median(W)) / 2  # a gate never spans a hall: if walls are gone it must not seal anything
    for i in (i1, i2):
        a = grid.to_px(C[i] + nrm[i] * (min(wl[i], cap) + 0.15))
        b = grid.to_px(C[i] - nrm[i] * (min(wr[i], cap) + 0.15))
        cv2.line(er, tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int)), 0, thickness=3)
    _, lab = cv2.connectedComponents(er, connectivity=8)
    px = np.rint(grid.to_px(C)).astype(int)
    h, w = er.shape
    px[:, 0] = np.clip(px[:, 0], 0, w - 1)
    px[:, 1] = np.clip(px[:, 1], 0, h - 1)
    labels = lab[px[:, 1], px[:, 0]]

    def side(a, b):
        k = np.arange(a + 3, b - 2) % n if b > a else np.arange(a + 3, b + n - 2) % n
        l = labels[k]
        l = l[l > 0]
        return np.bincount(l).argmax() if len(l) else 0

    A, B = side(i1, i2), side(i2, i1)
    return bool(A > 0 and B > 0 and A != B), {"gates": [i1, i2]}


# ---------------------------------------------------------------- 2. drive line
def _runs(mask):
    """Circular runs of True as (start, end) index pairs, end exclusive, possibly end > len."""
    n = len(mask)
    if mask.all():
        return [(0, n)]
    if not mask.any():
        return []
    shift = int(np.argmin(mask))  # a False position
    m = np.roll(mask, -shift)
    d = np.diff(np.r_[0, m.astype(int), 0])
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    return [(s + shift, e + shift) for s, e in zip(starts, ends)]


def sample(arr, grid, P):
    px = np.rint(grid.to_px(P)).astype(int)
    h, w = arr.shape
    ok = (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
    out = np.zeros(len(P), arr.dtype)
    out[ok] = arr[px[ok, 1], px[ok, 0]]
    return out


def section_labels(grid: Grid, C):
    """Index of the nearest centerline point for every pixel (which stretch of the track a pixel belongs to)."""
    from .modifiers import nearest_index
    return nearest_index(grid, C)[0]


def arc_gap(i, j, n):
    d = np.abs(np.asarray(i) - np.asarray(j))
    return np.minimum(d, n - d)


def merge_pairs(grid: Grid, C, clear, ds=0.1):
    """Number of neighbouring floor pixel pairs (where the car fits) that belong to stretches of the track far
    apart along the lap (more than max(4 m, 4 x the local road width) of arc): places where a wall between two
    lanes is missing."""
    lab = section_labels(grid, C)
    n = len(C)
    W = 2 * sample(clear, grid, C)
    free = clear > CAR_WIDTH / 2 + 0.02  # only connections the car fits through (scans have pinholes)
    total = 0
    for a, b, fa, fb in ((lab[:, :-1], lab[:, 1:], free[:, :-1], free[:, 1:]),
                         (lab[:-1, :], lab[1:, :], free[:-1, :], free[1:, :])):
        both = fa & fb
        d = arc_gap(a[both], b[both], n) * ds
        lim = np.maximum(4.0, 4.0 * np.maximum(W[a[both]], W[b[both]]))
        total += int((d > lim).sum())
    return total


def lanes_merged(grid: Grid, C, clear, ref=0, ds=0.1):
    """True if there are clearly more merge pairs than ``ref`` (the count before a modification)."""
    return merge_pairs(grid, C, clear, ds) > ref * 1.5 + 4


def drive_line(grid: Grid, clear, C, need, ds=0.1, extend_m=1.5, max_extend_m=6.0, centered=True, labels=None):
    """The centerline where it keeps ``need`` from everything, detours around stretches where it does not:
    shortest paths that prefer the middle of the remaining space (``centered``) or plain shortest paths (hugging
    the obstacle at distance ``need``). A detour stays on its own stretch of track (``labels``: nearest centerline
    index per pixel), so it never cuts through to a neighbouring lane. Detours are smoothed afterwards without
    getting closer than ``need``. Returns (line, info) or (None, info)."""
    from skimage.graph import MCP_Geometric
    n = len(C)
    c_at = sample(clear, grid, C)
    blocked = c_at < need
    info = {"detours": 0}
    if not blocked.any():
        return C.copy(), info
    if blocked.all():
        return None, {"reason": "no clear point on the centerline"}
    e0, emax = int(extend_m / ds), int(max_extend_m / ds)
    spans = []
    for s, e in _runs(blocked):
        a, b = s - e0, e + e0
        while c_at[a % n] < need and s - a < emax:
            a -= 1
        while c_at[b % n] < need and b - e < emax:
            b += 1
        if c_at[a % n] < need or c_at[b % n] < need:
            return None, {"reason": "no clear point near a blocked stretch"}
        spans.append([a, b])
    # merge overlapping spans (circular)
    spans.sort()
    merged = [spans[0]]
    for a, b in spans[1:]:
        if a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    if len(merged) > 1 and merged[-1][1] - n >= merged[0][0]:
        merged[0][0] = merged[-1][0] - n
        merged[0][1] = max(merged[0][1], merged[-1][1] - n)
        merged.pop()
    if any(b - a >= n - 2 for a, b in merged):
        return None, {"reason": "blocked almost everywhere"}
    pieces, keep_from = [], None
    order = sorted(merged)
    out = []
    for k, (a, b) in enumerate(order):
        seg = C[np.arange(a, b + 1) % n]
        pad = max(3.0, float(np.max(c_at[np.arange(a, b + 1) % n])) * 2 + 1.0)
        lo = np.floor(grid.to_px(seg.min(axis=0) - pad)).astype(int)
        hi = np.ceil(grid.to_px(seg.max(axis=0) + pad)).astype(int)
        h, w = clear.shape
        lo = np.maximum(lo, 0)
        hi = np.minimum(hi, [w - 1, h - 1])
        crop = clear[lo[1]:hi[1] + 1, lo[0]:hi[0] + 1]
        if labels is None:
            labels = section_labels(grid, C)
        own = labels[lo[1]:hi[1] + 1, lo[0]:hi[0] + 1]
        mid, half = (a + b) / 2.0, (b - a) / 2.0 + int(2.0 / ds)
        on_section = arc_gap(own, int(round(mid)) % n, n) <= half
        ok = (crop >= need) & on_section
        pref = max(float(np.median(c_at[np.arange(a, b + 1) % n])), need * 1.2)
        if centered:
            cost = np.where(ok, 1.0 + 3.0 * np.clip((pref - crop) / pref, 0, 1), 1e6)
        else:
            cost = np.where(ok, 1.0, 1e6)
        p0 = np.rint(grid.to_px(seg[0])).astype(int) - lo
        p1 = np.rint(grid.to_px(seg[-1])).astype(int) - lo
        mcp = MCP_Geometric(cost, fully_connected=True)
        costs, _ = mcp.find_costs([tuple(p0[::-1])], [tuple(p1[::-1])])
        if costs[p1[1], p1[0]] >= 1e5:
            return None, {"reason": "no passage with the minimum gap", "at": seg[len(seg) // 2].tolist()}
        path = np.array(mcp.traceback(tuple(p1[::-1])), dtype=float)[:, ::-1] + lo
        P = grid.to_world(path)
        seg_len = float(np.linalg.norm(np.diff(seg, axis=0), axis=1).sum())
        p_len = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
        if p_len < 0.5 * seg_len:
            return None, {"reason": "detour is a shortcut", "at": seg[len(seg) // 2].tolist()}
        out.append((a, b, P))
    # stitch: centerline outside the spans, detours inside (flag = point belongs to a detour)
    parts, flags = [], []
    for k, (a, b, P) in enumerate(out):
        parts.append(P)
        flags.append(np.ones(len(P), bool))
        a_next = out[(k + 1) % len(out)][0] + (n if k + 1 == len(out) else 0)
        idx = np.arange(b + 1, a_next) % n
        if len(idx):
            parts.append(C[idx])
            flags.append(np.zeros(len(idx), bool))
    raw = np.vstack(parts)
    flag = np.concatenate(flags)
    line = resample_closed(raw, ds)
    from scipy.spatial import cKDTree
    det = flag[cKDTree(raw).query(line)[1]]
    det = np.convolve(np.r_[det[-10:], det, det[:10]].astype(float), np.ones(21), "valid") > 0  # +-1 m around
    # elastic smoothing of the detours: smooth, but every point that would get closer than need stays put
    for _ in range(25):
        sm = smooth_closed(line, 1.5)
        move = det & (sample(clear, grid, sm) >= need)
        line = np.where(move[:, None], sm, line)
    line = resample_closed(line, ds)
    info["detours"] = len(out)
    return line, info


# ---------------------------------------------------------------- 3. slow lap
@njit(cache=True)
def _slow_lap(clear, ox, oy, res, line, v, dt, look, wheelbase, max_steer, half_l, half_w, margin, max_steps):
    n = line.shape[0]
    h, w = clear.shape
    x, y = line[0, 0], line[0, 1]
    yaw = math.atan2(line[1, 1] - line[0, 1], line[1, 0] - line[0, 0])
    idx = 0
    progressed = 0
    min_clear = 1e9
    max_dev = 0.0
    for _step in range(max_steps):
        best, bd = idx, 1e18
        for k in range(idx - 5, idx + 60):
            j = k % n
            d = (line[j, 0] - x) ** 2 + (line[j, 1] - y) ** 2
            if d < bd:
                bd, best = d, k
        if best > idx:
            progressed += best - idx
            idx = best
        dev = math.sqrt(bd)
        if dev > max_dev:
            max_dev = dev
        if progressed >= n:
            return 1, min_clear, max_dev, progressed
        if dev > 2.0:
            return 0, min_clear, max_dev, progressed
        j = idx
        while j < idx + n:
            q = j % n
            if (line[q, 0] - x) ** 2 + (line[q, 1] - y) ** 2 >= look * look:
                break
            j += 1
        tx, ty = line[j % n, 0], line[j % n, 1]
        alpha = math.atan2(ty - y, tx - x) - yaw
        while alpha > math.pi:
            alpha -= 2 * math.pi
        while alpha < -math.pi:
            alpha += 2 * math.pi
        ld = max(math.sqrt((tx - x) ** 2 + (ty - y) ** 2), 1e-3)
        delta = math.atan(2.0 * wheelbase * math.sin(alpha) / ld)
        delta = min(max(delta, -max_steer), max_steer)
        x += v * math.cos(yaw) * dt
        y += v * math.sin(yaw) * dt
        yaw += v / wheelbase * math.tan(delta) * dt
        c, s = math.cos(yaw), math.sin(yaw)
        for a in (-1.0, 0.0, 1.0):
            for b in (-1.0, 0.0, 1.0):
                if a == 0.0 and b == 0.0:
                    continue
                px = x + a * half_l * c - b * half_w * s
                py = y + a * half_l * s + b * half_w * c
                col = int((px - ox) / res + 0.5)
                row = int((py - oy) / res + 0.5)
                if col < 0 or row < 0 or col >= w or row >= h:
                    return 0, 0.0, max_dev, progressed
                cl = clear[row, col]
                if cl < min_clear:
                    min_clear = cl
                if cl < margin:
                    return 0, cl, max_dev, progressed
    return 0, min_clear, max_dev, progressed


def slow_lap(grid: Grid, clear, line, v=1.0, dt=0.05, look=0.6, margin=0.02):
    """Pure pursuit at ``v`` along the closed ``line`` with our car's footprint. Returns (ok, info)."""
    L = length(line)
    steps = int(2.5 * L / (v * dt)) + 200
    ok, mc, dev, prog = _slow_lap(clear.astype(np.float32), float(grid.origin[0]), float(grid.origin[1]),
                                  float(grid.res), np.ascontiguousarray(line, dtype=np.float64), v, dt, look,
                                  WHEELBASE, MAX_STEER, CAR_LENGTH / 2, CAR_WIDTH / 2, margin, steps)
    return bool(ok), {"min_clear": float(mc), "max_dev": float(dev), "progress": float(prog) / len(line)}


# ---------------------------------------------------------------- everything
ROUTE_CLEARANCE = 0.3  # [m] the written line keeps this from walls and obstacles (car half diagonal 0.23 m + margin)


def check(grid: Grid, C, gap, clear=None, need_topology=True, route_clearance=ROUTE_CLEARANCE):
    """Full check for minimum gap ``gap``. Returns (ok, line, info).

    Map driveability: no shortcut, and a way at least ``gap`` wide everywhere (centered detours). The returned
    line is the route the car follows: the centerline, but around every obstacle (anything closer than
    ``route_clearance``) the shortest path that keeps ``route_clearance``. It must pass the slow lap; if it does
    not, the centered detour line is used and must pass instead."""
    if clear is None:
        clear = grid.clearance()
    info = {}
    if need_topology:
        ok, ti = topology_ok(grid, clear, C)
        info["topology"] = ti
        if not ok:
            info["reason"] = "shortcut or broken ring"
            return False, None, info
    labels = section_labels(grid, C)
    line, di = drive_line(grid, clear, C, gap / 2, labels=labels)
    info["drive"] = di
    if line is None:
        info["reason"] = di.get("reason", "drive line")
        return False, None, info
    rc = min(route_clearance, gap / 2)  # where the map only guarantees gap / 2, hug at that
    route, ri = drive_line(grid, clear, C, rc, extend_m=1.0, centered=False, labels=labels)
    if route is not None:
        ok, li = slow_lap(grid, clear, route)
        if ok:
            info["lap"] = li
            info["line"] = "route"
            return True, route, info
    ok, li = slow_lap(grid, clear, line)
    info["lap"] = li
    info["line"] = "centered"
    if not ok:
        info["reason"] = "slow lap failed"
        return False, line, info
    return True, line, info


# ---------------------------------------------------------------- curvature-limited smoothing of the drive line
def chord_curvature(line, half=3):
    """|curvature| from the turn between the chords to the points ``half`` steps back and ahead (robust to
    single-point kinks; 0.3 m at 0.1 m spacing)."""
    a = np.roll(line, half, 0)
    b = np.roll(line, -half, 0)
    h1 = np.arctan2(line[:, 1] - a[:, 1], line[:, 0] - a[:, 0])
    h2 = np.arctan2(b[:, 1] - line[:, 1], b[:, 0] - line[:, 0])
    turn = np.abs(np.arctan2(np.sin(h2 - h1), np.cos(h2 - h1)))
    arc = np.linalg.norm(line - a, axis=1) + np.linalg.norm(b - line, axis=1)
    return 2 * turn / np.maximum(arc, 1e-3)


def smooth_line(grid: Grid, clear, line, need, r_target=0.6, iters=300, sigma_pts=2.0, ds=0.1, spread_pts=12):
    """Elastic, curvature-limited smoothing of a closed drive line.

    Points near places that turn tighter than ``r_target`` [m] move towards a Gaussian-smoothed copy of the line,
    a point only where the smoothed position keeps ``need`` [m] from walls and obstacles (so the line can only
    widen a corner as far as the free space allows). Stops when no point turns tighter than ``r_target`` or nothing
    moves any more. Returns (line resampled to ``ds``, min radius before, min radius after)."""
    line = resample_closed(np.asarray(line, float), ds)
    r0 = 1.0 / max(float(chord_curvature(line).max()), 1e-9)
    if len(line) <= 2 * spread_pts + 1:   # tiny loop (tracks_v2 tight regime, 2026-11-25): nothing to smooth
        return line, r0, r0
    for it in range(iters):
        if len(line) <= 2 * spread_pts + 1:   # shrunk to a tiny loop: stop (the slow lap re-checks the line)
            break
        k = chord_curvature(line)
        tight = k > 1.0 / r_target
        if not tight.any():
            break
        near = np.convolve(np.r_[tight[-spread_pts:], tight, tight[:spread_pts]].astype(float),
                           np.ones(2 * spread_pts + 1), mode="valid") > 0
        sm = smooth_closed(line, sigma_pts)
        move = near & (sample(clear, grid, sm) >= need)
        if not move.any():
            break
        line = np.where(move[:, None], sm, line)
        if it % 10 == 9:
            line = resample_closed(line, ds)
    line = resample_closed(line, ds)
    return line, r0, 1.0 / max(float(chord_curvature(line).max()), 1e-9)


# ---------------------------------------------------------------- descriptors
def descriptors(C, wl, wr):
    """Scale-free shape numbers (for stratified sampling) plus absolute size."""
    from scipy.ndimage import median_filter
    L = length(C)
    W = median_filter(wl + wr, size=7, mode="wrap")  # robust to specks and single odd rays
    Wm = float(np.median(W))
    ds = L / len(C)
    Cs = smooth_closed(C, max(0.25 * Wm / ds, 1.0))
    k = curvature(Cs)
    kw = np.abs(k) * Wm
    straight = kw < 0.05
    longest = 0
    if straight.any() and not straight.all():
        longest = max(e - s for s, e in _runs(straight))
    elif straight.all():
        longest = len(C)
    corner = kw > 0.2
    n_corners = sum(1 for s, e in _runs(corner) if (e - s) * ds > 0.5 * Wm)
    # polar multiplicity: share of directions from the centroid that cross the line more than once
    th = np.arctan2(*(C - C.mean(axis=0))[:, ::-1].T)
    dth = np.diff(np.unwrap(np.r_[th, th[0]]))
    a0 = np.cumsum(np.r_[0.0, dth])[:-1] + th[0]
    bins = 360
    lo = np.floor(np.minimum(a0, a0 + dth) / (2 * math.pi) * bins).astype(int)
    hi = np.floor(np.maximum(a0, a0 + dth) / (2 * math.pi) * bins).astype(int)
    counts = np.zeros(bins)
    one = hi - lo == 1
    np.add.at(counts, hi[one] % bins, 1)
    for l, h in zip(lo[hi - lo > 1], hi[hi - lo > 1]):
        counts[np.arange(l + 1, h + 1) % bins] += 1
    X = C - C.mean(axis=0)
    ev = np.linalg.eigvalsh(X.T @ X)
    return {
        "length": L, "width_median": Wm, "width_min": float(W.min()), "width_p10": float(np.percentile(W, 10)),
        "width_max": float(W.max()), "width_cv": float(W.std() / W.mean()),
        "L_over_W": L / Wm,
        "hairpin_frac": float(np.mean(kw > 1.0)), "corner_frac": float(np.mean(corner)),
        "n_corners": int(n_corners), "longest_straight_frac": float(longest * ds / L),
        "turning": float(np.sum(np.abs(k)) * ds / (2 * math.pi)),
        "polar_multi": float(np.mean(counts > 1)),
        "open_frac": float(np.mean(W > 2 * Wm)), "asym": float(np.mean(np.abs(wl - wr)) / Wm),
        "aspect": float(math.sqrt(ev[1] / max(ev[0], 1e-12))),
        "min_radius_over_W": float(1.0 / max(kw.max(), 1e-9)),
    }


# ---------------------------------------------------------------- cheap raceline-like drive line (2026-11-25)
def offset_line(grid: Grid, clear, line, rng, gain=1.0, sigma_m=1.0, wander=0.5, wander_corr_m=(3.0, 8.0),
                clearance=0.15, ds=0.1):
    """Drive line moved sideways, O(n), no optimisation: towards the inside of curves (offset = gain x smoothed signed
    curvature x the free half-width, Gaussian sigma ``sigma_m`` along the line: approaches and exits included) plus a
    smooth random wander (+-``wander`` x the free half-width, correlation length drawn from ``wander_corr_m``). Each
    point moves at most as far as keeps ``clearance`` [m] from walls (left / right free distance from the clearance
    grid along the normal). Returns the resampled line (IPZ50-like: low line clearance on a wide road)."""
    from .core import curvature

    def smooth1(v, sig):   # circular Gaussian smoothing of a per-point value, sigma in points
        r = min(int(3 * sig) + 1, (len(v) - 1) // 2)
        kk = np.exp(-0.5 * (np.arange(-r, r + 1) / max(sig, 1e-6)) ** 2)
        return np.convolve(np.r_[v[-r:], v, v[:r]], kk / kk.sum(), mode="valid") if r > 0 else v
    line = resample_closed(np.asarray(line, float), ds)
    n = len(line)
    t = np.roll(line, -1, 0) - np.roll(line, 1, 0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    nrm = np.stack([-t[:, 1], t[:, 0]], 1)                                  # left normal
    steps = np.arange(0.0, 3.0, ds / 2)
    def free_side(sign):   # how far the line point can move to that side keeping `clearance`
        ok = np.stack([sample(clear, grid, line + sign * d * nrm) >= clearance for d in steps], 1)
        first_bad = np.where(ok.all(1), len(steps), np.argmin(ok, 1))
        return steps[np.maximum(first_bad - 1, 0)] * (first_bad > 0)
    left, right = free_side(1.0), free_side(-1.0)
    half = 0.5 * (left + right)
    k = smooth1(curvature(line), sigma_m / ds)
    inside = np.clip(gain * k, -1.0, 1.0)                                  # +1 = fully to the left (inside of a left turn)
    corr = float(rng.uniform(*wander_corr_m)) / ds
    wn = smooth1(rng.normal(size=n), corr / 2)
    wn = wn / max(np.abs(wn).max(), 1e-9) * wander
    u = np.clip(inside + wn, -1.0, 1.0)
    off = np.where(u >= 0, u * left, u * right)
    off = smooth1(off, 3.0)
    off = np.clip(off, -right, left)
    return resample_closed(line + off[:, None] * nrm, ds)
