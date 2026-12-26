"""Modifications of a TrackMap. Every function takes the map and its parameters and returns a new map (or None
when the result is unusable); the centerline is moved along. Grouped as

  affine        scale (non-isotropic), rotation, reflection
  widths        width_profile, bottleneck, open_area, funnel    (change the wall distance along the normals)
  raster        corner_rounding, elastic, roughness, twist      (deform the whole map)
  walls         thin_walls, wall_gaps                           (the outside of the track and see-through gaps)
  obstacles     see obstacles.py
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .core import (CAR_WIDTH, Grid, TrackMap, arclength, curvature, fill_polys, left_normals, length,
                   resample_closed, smooth_closed, widths)


FLOOR_FRACTION = 0.75  # resampled pixels count as floor above this floor fraction (walls win ties)


# ---------------------------------------------------------------- helpers
def crop_to_track(tm: TrackMap, margin_m=2.0):
    g = tm.grid
    x, y, w, h = cv2.boundingRect(g.free)
    if w == 0:
        return tm
    m = int(margin_m / g.res)
    x0, y0 = max(x - m, 0), max(y - m, 0)
    x1, y1 = min(x + w + m, g.free.shape[1]), min(y + h + m, g.free.shape[0])
    tm.grid = Grid(np.ascontiguousarray(g.free[y0:y1, x0:x1]), g.origin + np.array([x0, y0]) * g.res, g.res)
    return tm


def pad(tm: TrackMap, margin_m):
    g = tm.grid
    m = int(math.ceil(margin_m / g.res))
    tm.grid = Grid(cv2.copyMakeBorder(g.free, m, m, m, m, cv2.BORDER_CONSTANT, value=0),
                   g.origin - m * g.res, g.res)
    return tm


def reverse(tm: TrackMap):
    tm.C = tm.C[::-1].copy()
    return tm


def _taper(s, center, half, ramp, L):
    """Weight 1 within +-half of center along a closed track of length L, cosine ramps of length ramp outside."""
    d = np.abs((s - center + L / 2) % L - L / 2)
    w = np.clip((half + ramp - d) / max(ramp, 1e-6), 0, 1)
    return 0.5 - 0.5 * np.cos(np.pi * w)


def _smooth_noise(rng, s, L, corr):
    """Zero-mean, unit-std smooth random function of arc length s on a closed track (random Fourier series)."""
    kmax = max(int(L / corr), 1)
    out = np.zeros_like(s)
    for k in range(1, kmax + 1):
        out += rng.normal() * np.sin(2 * np.pi * k * s / L + rng.uniform(0, 2 * np.pi)) / math.sqrt(kmax)
    return out / max(out.std(), 1e-9)


# ---------------------------------------------------------------- affine
def affine(tm: TrackMap, scale, anisotropy=1.0, theta=0.0, phi=0.0, reflect=False):
    """p -> A (p - c) with A = R(theta) diag(scale * sqrt(a), scale / sqrt(a)) R(phi) [mirror], c = map center.
    The singular values of A are scale * sqrt(a) and scale / sqrt(a), so road widths and radii change by between
    those two factors."""
    a = math.sqrt(anisotropy)
    R = lambda t: np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    A = R(theta) @ np.diag([scale * a, scale / a]) @ R(phi)
    if reflect:
        A = A @ np.diag([1.0, -1.0])
    g = tm.grid
    h, w = g.free.shape
    c = g.origin + np.array([w, h]) * g.res / 2
    corners = g.origin + np.array([[0, 0], [w, 0], [0, h], [w, h]]) * g.res
    tc = (corners - c) @ A.T
    lo, hi = tc.min(axis=0), tc.max(axis=0)
    W2, H2 = int(math.ceil((hi[0] - lo[0]) / g.res)) + 1, int(math.ceil((hi[1] - lo[1]) / g.res)) + 1
    if W2 * H2 > 6e7:
        return None
    M = np.hstack((A, ((A @ (g.origin - c) - lo) / g.res)[:, None]))
    img = cv2.warpAffine(g.free.astype(np.float32), M, (W2, H2), flags=cv2.INTER_LINEAR, borderValue=0)
    # a pixel is floor only if it is mostly floor: thin walls survive shrinking
    out = TrackMap(Grid((img > FLOOR_FRACTION).astype(np.uint8), lo.copy(), g.res), (tm.C - c) @ A.T, dict(tm.meta))
    if reflect:  # a mirror flips the driving direction's handedness, not the order: keep the order
        pass
    return crop_to_track(out)


# ---------------------------------------------------------------- widths
def width_state(tm: TrackMap):
    wl, wr, tl, tr = widths(tm.grid, tm.C)
    return wl, wr, tl, tr


def nearest_index(grid: Grid, C):
    """For every pixel: index of the nearest centerline point and the distance [m] to it."""
    h, w = grid.free.shape
    px = np.rint(grid.to_px(C)).astype(int)
    ok = (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
    seeds = np.ones((h, w), np.uint8)
    idx_img = np.zeros((h, w), np.int32)
    seeds[px[ok, 1], px[ok, 0]] = 0
    idx_img[px[ok, 1], px[ok, 0]] = np.arange(len(C))[ok]
    dist, lab = cv2.distanceTransformWithLabels(seeds, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    zr, zc = np.nonzero(seeds == 0)
    lut = np.r_[0, idx_img[zr, zc]]
    return lut[lab], dist * grid.res


def apply_widths(tm: TrackMap, wl, wr, wl2, wr2, tl, tr, keep_wall=0.15, floor=None):
    """Set the road to reach wl2 / wr2 [m from the centerline] on the left / right of every centerline point:
    each pixel belongs to its nearest centerline point and side; where that side narrows, floor farther than the
    target becomes wall; where it widens, wall nearer than the target becomes floor. Distances come from distance
    transforms, so corners stay clean and wrong ray lengths at corners do not matter. A side may take at most half
    of the wall behind it (minus ``keep_wall``), so neighbouring parts of the track never meet."""
    C = tm.C
    floor = CAR_WIDTH if floor is None else floor
    wl2 = np.clip(wl2, floor / 2, wl + np.maximum(tl / 2 - keep_wall, 0))
    wr2 = np.clip(wr2, floor / 2, wr + np.maximum(tr / 2 - keep_wall, 0))
    dl, dr = wl2 - wl, wr2 - wr
    if np.abs(dl).max() < 0.01 and np.abs(dr).max() < 0.01:
        return tm
    pad(tm, max(dl.max(), dr.max(), 0) + 0.2)
    g = tm.grid
    near, dC = nearest_index(g, C)
    d_free = cv2.distanceTransform(1 - g.free, cv2.DIST_L2, 3) * g.res  # wall pixels: distance to the floor
    grow = max(dl.max(), dr.max(), 0.0)
    shrink = max(-min(dl.min(), dr.min()), 0.0)
    d_wall = cv2.distanceTransform(g.free, cv2.DIST_L2, 3) * g.res
    cand = ((g.free > 0) & (d_wall <= shrink + 0.1)) | ((d_free <= grow + 0.05) & (d_free > 0))
    ys, xs = np.nonzero(cand)
    nr = near[ys, xs]
    P = g.to_world(np.column_stack((xs, ys)).astype(np.float64))
    t = np.roll(C, -1, axis=0) - np.roll(C, 1, axis=0)
    rel = P - C[nr]
    left = (t[nr, 0] * rel[:, 1] - t[nr, 1] * rel[:, 0]) > 0
    target = np.where(left, wl2[nr], wr2[nr])
    delta = np.where(left, dl[nr], dr[nr])
    d = dC[ys, xs]
    isfree = g.free[ys, xs] > 0
    on_track = track_mask(tm)[ys, xs]  # never touch floor that is not the track (room around a scanned map)
    to_wall = isfree & on_track & (delta < -0.01) & (d > target)
    to_free = ~isfree & (delta > 0.01) & (d <= target) & (d_free[ys, xs] <= delta + 0.05)
    g.free[ys[to_wall], xs[to_wall]] = 0
    g.free[ys[to_free], xs[to_free]] = 1
    n = left_normals(C)
    tm.C = relax_to_center(g, resample_closed(smooth_closed(C + n * ((dl - dr) / 2)[:, None], 3.0), 0.1))
    return tm


def relax_to_center(grid: Grid, C, clear=None, iters=12, step=0.05):
    """Pull centerline points up the wall-distance field (towards the middle of the road), smoothing in between.
    Cheap repair after modifications that only move the centerline approximately (sharp corners)."""
    if clear is None:
        clear = cv2.distanceTransform(grid.free, cv2.DIST_L2, 3) * grid.res
    h, w = clear.shape
    for _ in range(iters):
        px = np.rint(grid.to_px(C)).astype(int)
        x = np.clip(px[:, 0], 1, w - 2)
        y = np.clip(px[:, 1], 1, h - 2)
        G = np.column_stack((clear[y, x + 1] - clear[y, x - 1], clear[y + 1, x] - clear[y - 1, x]))
        nrm = np.linalg.norm(G, axis=1, keepdims=True)
        C = C + step * np.where(nrm > 0.3 * 2 * grid.res, G / np.maximum(nrm, 1e-9), 0.0)
        C = smooth_closed(C, 1.0)
    return resample_closed(C, 0.1)


class Widths:
    """Wall distances of a map along its centerline, changed by the width modifications below and then applied
    to the map in one pass (``apply``)."""

    def __init__(self, tm: TrackMap):
        self.tm = tm
        self.wl, self.wr, self.tl, self.tr = width_state(tm)
        self.wl2, self.wr2 = self.wl.copy(), self.wr.copy()
        self.s, self.L = arclength(tm.C), length(tm.C)
        self.floor = None  # set by bottleneck: the narrowest allowed road

    def apply(self, floor):
        return apply_widths(self.tm, self.wl, self.wr, self.wl2, self.wr2, self.tl, self.tr, floor=floor)

    def added_area(self):
        """Floor area [m2] the changes are meant to add (widenings minus narrowings), along the centerline."""
        ds = self.L / len(self.s)
        return float(np.sum((self.wl2 + self.wr2) - (self.wl + self.wr)) * ds)


def width_profile(ws: Widths, rng, sigma, corr_len, asymmetric):
    """Road width times exp(sigma * smooth noise), left and right independent if ``asymmetric``."""
    gl = _smooth_noise(rng, ws.s, ws.L, corr_len)
    gr = _smooth_noise(rng, ws.s, ws.L, corr_len) if asymmetric else gl
    ws.wl2 = ws.wl2 * np.exp(sigma * gl)
    ws.wr2 = ws.wr2 * np.exp(sigma * gr)


def bottleneck(ws: Widths, rng, count, factor, min_width, length_m):
    """``count`` narrow passages: the road narrows to ``factor`` (drawn per passage) of its width there, but not
    below ``min_width``, over a length drawn from ``length_m``; both sides move in proportion."""
    for _ in range(count):
        i = int(rng.integers(len(ws.s)))
        W = ws.wl2[i] + ws.wr2[i]
        Wb = max(min_width, rng.uniform(*factor) * W)
        lb = rng.uniform(*length_m)
        h = _taper(ws.s, ws.s[i], lb / 2, 1.0, ws.L)
        f = np.minimum(Wb / np.maximum(ws.wl2 + ws.wr2, 1e-6), 1.0)
        ws.wl2 = ws.wl2 * (1 - h + f * h)
        ws.wr2 = ws.wr2 * (1 - h + f * h)


def open_area(ws: Widths, rng, count, width, length_m):
    """``count`` wide areas (halls) of total width drawn from ``width`` over ``length_m``, on the left, the right
    or both sides."""
    for _ in range(count):
        c = rng.uniform(0, ws.L)
        Wo = rng.uniform(*width)
        lo = rng.uniform(*length_m)
        h = _taper(ws.s, c, lo / 2, min(2.0, lo / 2), ws.L)
        side = rng.choice(["left", "right", "both"])
        extra = np.maximum(Wo - (ws.wl2 + ws.wr2), 0)
        el = extra if side == "left" else (0 if side == "right" else extra / 2)
        er = extra if side == "right" else (0 if side == "left" else extra / 2)
        ws.wl2 = ws.wl2 + el * h
        ws.wr2 = ws.wr2 + er * h


def widen(ws: Widths, rng, factor):
    """the whole road wider by a factor drawn from ``factor`` (both sides; rejected later where
    lanes would merge or walls open)."""
    f = rng.uniform(*factor)
    ws.wl2 = ws.wl2 * f
    ws.wr2 = ws.wr2 * f


def funnel(ws: Widths, rng, count, factor, length_m):
    """Wider corner entries: before ``count`` of the sharpest corners the outer side widens by ``factor`` and
    narrows back to normal at the apex."""
    C = ws.tm.C
    k = curvature(C)
    from scipy.ndimage import maximum_filter1d
    peaks = np.where((np.abs(k) == maximum_filter1d(np.abs(k), 41, mode="wrap")) & (np.abs(k) > 0.2))[0]
    if not len(peaks):
        return
    for i in rng.choice(peaks, size=min(count, len(peaks)), replace=False):
        lf = rng.uniform(*length_m)
        f = rng.uniform(*factor)
        h = _taper(ws.s, (ws.s[i] - lf) % ws.L, lf / 2, lf / 2, ws.L)
        if k[i] > 0:  # left turn: the outside is on the right
            ws.wr2 = ws.wr2 * (1 + (f - 1) * h)
        else:
            ws.wl2 = ws.wl2 * (1 + (f - 1) * h)


# ---------------------------------------------------------------- raster deformations
def structure(grid: Grid, min_floor_m2=1.0, min_wall_m2=0.3):
    """(number of floor regions, number of wall pieces), ignoring small ones (scan noise, pockets). A modification
    that changes either opened or closed walls: e.g. erased a thin inner wall (the infield merges with the track,
    or two parts of the track become one hall)."""
    nf, _, sf, _ = cv2.connectedComponentsWithStats(grid.free, connectivity=8)
    nw, _, sw, _ = cv2.connectedComponentsWithStats((1 - grid.free).astype(np.uint8), connectivity=4)
    px = grid.res ** 2
    return int((sf[1:, cv2.CC_STAT_AREA] * px >= min_floor_m2).sum()), \
        int((sw[1:, cv2.CC_STAT_AREA] * px >= min_wall_m2).sum())


def reach_area(tm: TrackMap, r=0.15):
    """Floor area [m2] the car can reach from the centerline (free space shrunk by r, grown back)."""
    g = tm.grid
    clear = cv2.distanceTransform(g.free, cv2.DIST_L2, 3) * g.res
    n, lab = cv2.connectedComponents((clear > r).astype(np.uint8), connectivity=8)
    from .validate import sample
    ids = sample(lab, g, tm.C)
    ids = ids[ids > 0]
    if not len(ids):
        return 0.0
    reach = (lab == np.bincount(ids).argmax()).astype(np.uint8)
    k = 2 * int(round(r / g.res)) + 1
    reach = cv2.dilate(reach, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) & g.free
    return float(reach.sum()) * g.res ** 2


def corner_rounding(tm, radius):
    """Round wall corners: closing then opening of the floor with a disc of ``radius``. That would also erase
    walls (and close passages) thinner than 2 radius, so the radius is halved until no wall piece and no floor
    region disappears; if even a quarter of it does, nothing is rounded. Sets tm.meta["rounding_radius"]."""
    tm = pad(tm, radius + 0.1)
    ref = structure(tm.grid)
    for rad in (radius, radius / 2, radius / 4):
        r = max(int(round(rad / tm.grid.res)), 1)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        f = cv2.morphologyEx(cv2.morphologyEx(tm.grid.free, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, k)
        if structure(Grid(f, tm.grid.origin, tm.grid.res)) == ref:
            tm.grid.free = f
            tm.meta["rounding_radius"] = float(rad)
            return tm
    tm.meta["rounding_radius"] = 0.0
    return tm


def _noise(rng, shape, res, corr, channels):
    """Smooth zero-mean noise with unit std per channel and correlation length ``corr`` [m] (coarse Gaussian
    noise, linearly interpolated)."""
    h, w = shape
    cell = max(corr / 2 / res, 2.0)
    gh, gw = int(h / cell) + 3, int(w / cell) + 3
    D = rng.normal(size=(gh, gw, channels)).astype(np.float32)
    D = cv2.resize(D, (int((gw - 1) * cell), int((gh - 1) * cell)), interpolation=cv2.INTER_CUBIC)[:h, :w]
    D = D.reshape(h, w, channels)
    return D / max(float(D.std()), 1e-6)


def _field(rng, shape, res, corr, amp):
    """Smooth random 2D displacement field [m] with typical size ``amp``, at most about 2.5 amp."""
    return _noise(rng, shape, res, corr, 2) * (amp / 2.5)


def _sample_field(D, grid, P):
    px = np.clip(np.rint(grid.to_px(P)).astype(int), 0, [D.shape[1] - 1, D.shape[0] - 1])
    return D[px[:, 1], px[:, 0]]


def elastic(tm, rng, amplitude, corr_len):
    """Smooth random warp, x -> x + D(x). Kept bijective by limiting the amplitude to a quarter of the
    correlation length."""
    amplitude = min(amplitude, 0.25 * corr_len)
    tm = pad(tm, amplitude + 0.2)
    g = tm.grid
    D = _field(rng, g.free.shape, g.res, corr_len, amplitude)
    h, w = g.free.shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    img = cv2.remap(g.free.astype(np.float32), gx - D[..., 0] / g.res, gy - D[..., 1] / g.res, cv2.INTER_LINEAR,
                    borderValue=0)
    C2 = tm.C + _sample_field(D, g, tm.C)
    for _ in range(4):  # the image moved by x -> x + D(x) with D read at the target: solve x' = C + D(x')
        C2 = tm.C + _sample_field(D, g, C2)
    tm.grid = Grid((img > FLOOR_FRACTION).astype(np.uint8), g.origin, g.res)
    tm.C = resample_closed(C2, 0.1)
    return tm


def roughness(tm, rng, amplitude, corr_len):
    """Small-scale wall wobble (e.g. duct tubes that are never straight): the walls move in and out by up to
    ``amplitude`` with correlation length ``corr_len`` (noise added to the signed wall distance)."""
    tm = pad(tm, amplitude + 0.1)
    g = tm.grid
    sdf = (cv2.distanceTransform(g.free, cv2.DIST_L2, 3) - cv2.distanceTransform(1 - g.free, cv2.DIST_L2, 3)) * g.res
    nz = _noise(rng, g.free.shape, g.res, corr_len, 1)[..., 0] * (amplitude / 2.5)
    tm.grid = Grid((sdf + nz > 0).astype(np.uint8), g.origin, g.res)
    return tm


def twist(tm, rng, strength, r0_frac=None, center_frac=None):
    """Bijective twist about a random center: rotation by strength * log(1 + r / r0). Turns loops into hooks and
    spirals; circles around the center map to themselves, so nothing crosses."""
    from .generators import twist_points
    g = tm.grid
    span = float(np.ptp(tm.C, axis=0).max())
    c = tm.C.mean(axis=0) + (rng.uniform(-0.25, 0.25, 2) if center_frac is None else np.asarray(center_frac)) * span
    r0 = span * (rng.uniform(0.1, 0.4) if r0_frac is None else r0_frac)
    sign = rng.choice([-1.0, 1.0])
    h0, w0 = g.free.shape
    corners = g.origin + np.array([[0, 0], [w0, 0], [0, h0], [w0, h0]]) * g.res
    rmax = float(np.linalg.norm(corners - c, axis=1).max())
    lo = c - rmax
    n = int(2 * rmax / g.res) + 1
    if n * n > 6e7:
        return None
    f = 4  # the inverse map is smooth: compute it on a 4x coarser grid and interpolate
    nc = n // f + 2
    gx, gy = np.meshgrid(np.arange(nc, dtype=np.float64) * f, np.arange(nc, dtype=np.float64) * f)
    W = np.stack((gx, gy), axis=-1) * g.res + lo
    src = twist_points(W.reshape(-1, 2), c, strength, r0, -sign).reshape(nc, nc, 2)
    sp = ((src - g.origin) / g.res).astype(np.float32)
    sp = cv2.resize(sp, ((nc - 1) * f + 1, (nc - 1) * f + 1), interpolation=cv2.INTER_LINEAR)[:n, :n]
    img = cv2.remap(g.free.astype(np.float32), np.ascontiguousarray(sp[..., 0]), np.ascontiguousarray(sp[..., 1]),
                    cv2.INTER_LINEAR, borderValue=0)
    out = TrackMap(Grid((img > FLOOR_FRACTION).astype(np.uint8), lo, g.res),
                   resample_closed(twist_points(tm.C, c, strength, r0, sign), 0.1), dict(tm.meta))
    return crop_to_track(out)


# ---------------------------------------------------------------- walls
def track_mask(tm: TrackMap):
    """The free component the centerline runs in."""
    n, lab = cv2.connectedComponents(tm.grid.free, connectivity=8)
    from .validate import sample
    ids = sample(lab, tm.grid, tm.C)
    ids = ids[ids > 0]
    if not len(ids):
        return tm.grid.free > 0
    return lab == np.bincount(ids).argmax()


def thin_walls(tm, thickness):
    """Walls become ``thickness`` thick; everything farther from the track is open floor (the room around a duct
    tube track, the infield). Unreachable for the car, visible to the lidar."""
    tm = pad(tm, 1.0)
    m = track_mask(tm)
    d = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 3) * tm.grid.res
    free = (m | (d > thickness)).astype(np.uint8)
    free[0, :] = free[-1, :] = free[:, 0] = free[:, -1] = 0  # the room has walls too
    tm.grid.free = free
    tm.meta["thin_walls"] = float(thickness)
    return tm


def wall_gaps(tm, rng, count, width, depth, keep_wall=0.15):
    """``count`` openings in the walls: slots of ``width`` cut ``depth`` deep into the wall, never closer than
    ``keep_wall`` to the floor behind the wall (no new connections). Doorways and niches; the lidar looks into
    them. Wider than the car is allowed: it is a dead end."""
    g = tm.grid
    C = tm.C
    n = left_normals(C)
    t = tangents_of(C)
    wl, wr, tl, tr = widths(g, C)
    polys = []
    for _ in range(count):
        for _try in range(20):
            i = int(rng.integers(len(C)))
            side = rng.choice([1.0, -1.0])
            w0, th = (wl[i], tl[i]) if side > 0 else (wr[i], tr[i])
            dp = min(rng.uniform(*depth), th - keep_wall)
            if dp < 0.1:
                continue
            gw = rng.uniform(*width)
            a = C[i] + side * n[i] * (w0 - 0.05)
            b = C[i] + side * n[i] * (w0 + dp)
            tt = t[i] * gw / 2
            polys.append(np.array([a - tt, b - tt, b + tt, a + tt]))
            break
    fill_polys(g, polys, 1)
    tm.meta["wall_gaps"] = len(polys)
    return tm


def tangents_of(C):
    d = np.roll(C, -1, axis=0) - np.roll(C, 1, axis=0)
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
