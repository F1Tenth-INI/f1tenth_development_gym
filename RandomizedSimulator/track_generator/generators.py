"""Base-track generators. Each returns a dict

    {"C": (N, 2) centerline, "wl": (N,), "wr": (N,), "islands": [polygon, ...], "params": {...}}

in arbitrary units, or None when the attempt failed. ``build_base`` scales it to the canonical median width,
rasterizes it and validates it. ``rng`` is a numpy Generator.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import splev, splprep
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from .core import (curvature, is_simple, length, resample_closed, ribbon_self_clearance, signed_area,
                   smooth_closed)


def _const(C, w):
    return {"C": C, "wl": np.full(len(C), w / 2), "wr": np.full(len(C), w / 2), "islands": []}


def _finish(C, w, params, ds_frac=0.05, wall=0.25):
    """Common tail: resample, make counter-clockwise, reject crossings, shrink the width until neighbouring
    parts of the ribbon keep a wall of ``wall`` widths between them."""
    if C is None or len(C) < 8:
        return None
    C = resample_closed(C, w * ds_frac)
    if signed_area(C) < 0:
        C = C[::-1].copy()
    if not is_simple(C):
        return None
    clear = ribbon_self_clearance(C, ignore_arc=3.0 * w)
    w_ok = clear / (1.0 + wall)
    if w_ok < 0.5 * w:  # parts of the line nearly touch: would need a much narrower road
        return None
    w = min(w, w_ok)
    out = _const(C, w)
    out["params"] = params
    return out


# ---------------------------------------------------------------- OpenAI CarRacing loop
def oai(rng, checkpoints=None, rad_low=None, turn_rate=None):
    """The CarRacing-v0 track loop of ``map_generators/oai_generator.py`` with its constants randomized."""
    checkpoints = int(checkpoints or rng.integers(5, 15))
    rad_low = float(rad_low if rad_low is not None else rng.uniform(0.15, 0.6))
    turn_rate = float(turn_rate if turn_rate is not None else rng.uniform(0.2, 0.6))
    SCALE = 6.0
    TRACK_RAD = 900 / SCALE
    STEP = 21 / SCALE
    cps = []
    for c in range(checkpoints):
        alpha = 2 * math.pi * c / checkpoints + rng.uniform(0, 2 * math.pi / checkpoints)
        rad = rng.uniform(TRACK_RAD * rad_low, TRACK_RAD)
        if c == 0:
            alpha, rad = 0.0, 1.5 * TRACK_RAD
        if c == checkpoints - 1:
            alpha = 2 * math.pi * c / checkpoints
            rad = 1.5 * TRACK_RAD
        cps.append((alpha, rad * math.cos(alpha), rad * math.sin(alpha)))
    start_alpha = 2 * math.pi * (-0.5) / checkpoints
    x, y, beta = 1.5 * TRACK_RAD, 0.0, 0.0
    dest_i, laps, track, budget, other_side = 0, 0, [], 2500, False
    while True:
        alpha = math.atan2(y, x)
        if other_side and alpha > 0:
            laps += 1
            other_side = False
        if alpha < 0:
            other_side = True
            alpha += 2 * math.pi
        while True:
            failed = True
            while True:
                dest_alpha, dest_x, dest_y = cps[dest_i % len(cps)]
                if alpha <= dest_alpha:
                    failed = False
                    break
                dest_i += 1
                if dest_i % len(cps) == 0:
                    break
            if not failed:
                break
            alpha -= 2 * math.pi
        r1x, r1y = math.cos(beta), math.sin(beta)
        p1x, p1y = -r1y, r1x
        proj = (r1x * (dest_x - x) + r1y * (dest_y - y)) * SCALE
        while beta - alpha > 1.5 * math.pi:
            beta -= 2 * math.pi
        while beta - alpha < -1.5 * math.pi:
            beta += 2 * math.pi
        if proj > 0.3:
            beta -= min(turn_rate, abs(0.001 * proj))
        if proj < -0.3:
            beta += min(turn_rate, abs(0.001 * proj))
        x += p1x * STEP
        y += p1y * STEP
        track.append((alpha, x, y))
        if laps > 4:
            break
        budget -= 1
        if budget == 0:
            break
    i1 = i2 = -1
    i = len(track)
    while True:
        i -= 1
        if i == 0:
            return None
        through = track[i][0] > start_alpha and track[i - 1][0] <= start_alpha
        if through and i2 == -1:
            i2 = i
        elif through and i1 == -1:
            i1 = i
            break
    pts = np.array([(px, py) for _a, px, py in track[i1:i2 - 1]])
    if len(pts) < 20 or np.linalg.norm(pts[0] - pts[-1]) > 2 * STEP:
        return None
    w = 20.0  # the original corridor: +-10 units
    return _finish(smooth_closed(resample_closed(pts, 1.0), 2.0), w,
                   {"checkpoints": checkpoints, "rad_low": rad_low, "turn_rate": turn_rate})


# ---------------------------------------------------------------- random closed spline (star-shaped)
def spline(rng, n=None, noise=None, width_frac=None):
    n = int(n or rng.integers(4, 14))
    noise = float(noise if noise is not None else rng.uniform(0.1, 0.75))
    ang = np.sort((np.arange(n) + rng.uniform(-0.4, 0.4, n)) * 2 * math.pi / n)
    rad = 1.0 + noise * rng.uniform(-1, 1, n)
    aspect = rng.uniform(1.0, 2.5)
    P = np.column_stack((aspect * rad * np.cos(ang), rad * np.sin(ang)))
    try:
        tck, _ = splprep([np.r_[P[:, 0], P[0, 0]], np.r_[P[:, 1], P[0, 1]]], s=0, per=True)
    except Exception:
        return None
    u = np.linspace(0, 1, 2000, endpoint=False)
    C = np.column_stack(splev(u, tck))
    w = float(width_frac or rng.uniform(0.06, 0.2))
    return _finish(C, w, {"n": n, "noise": noise, "aspect": aspect, "width_frac": w})


# ---------------------------------------------------------------- building blocks
def pieces(rng, n_corners=None):
    """Straights joined by corners of random type (sweeper, corner, hairpin, chicane, S). Straight lengths are
    solved so that the loop closes."""
    from scipy.optimize import lsq_linear
    w = 1.0
    n = int(n_corners or rng.integers(3, 11))
    kinds = rng.choice(["corner", "sweeper", "hairpin", "chicane", "s"], size=n, p=[0.4, 0.15, 0.2, 0.12, 0.13])
    turns = []  # per corner: list of (radius, signed angle)
    for k in kinds:
        if k == "corner":
            turns.append([(rng.uniform(0.6, 3.0) * w, rng.uniform(0.4, 1.8))])
        elif k == "sweeper":
            turns.append([(rng.uniform(3.0, 10.0) * w, rng.uniform(0.3, 1.5))])
        elif k == "hairpin":
            turns.append([(rng.uniform(0.35, 1.0) * w, rng.uniform(2.6, 3.3))])
        elif k == "chicane":
            r, a = rng.uniform(0.6, 2.0) * w, rng.uniform(0.4, 1.0)
            turns.append([(r, a), (r, -2 * a), (r, a)])
        else:
            r, a = rng.uniform(1.0, 4.0) * w, rng.uniform(0.5, 1.4)
            turns.append([(r, a), (r, -a)])
    # signs: mostly left, some right; then scale the net corner angles so the total is +2 pi
    sign = np.where(rng.uniform(size=n) < 0.72, 1.0, -1.0)
    net = np.array([sum(a for _r, a in t) for t in turns]) * sign
    net_free = np.array([abs(sum(a for _r, a in t)) > 1e-6 for t in turns])
    total = net.sum()
    if total <= 0.5:
        return None
    f = 2 * math.pi / total
    if not (0.6 < f < 1.6):
        return None
    turns = [[(r, a * s * (f if nf else 1.0)) for r, a in t] for t, s, nf in zip(turns, sign, net_free)]

    def arc(p, h, r, a, ds=0.05):
        m = max(int(abs(a) * r / ds), 2)
        hs = h + np.linspace(0, a, m + 1)[1:]
        c = p + r * np.array([-math.sin(h), math.cos(h)]) * np.sign(a)
        pts = c + r * np.column_stack((np.sin(hs), -np.cos(hs))) * np.sign(a)
        return pts, h + a

    # straight directions and the displacement of the corners alone
    h, p = 0.0, np.zeros(2)
    dirs, corner_pts = [], []
    for t in turns:
        dirs.append((math.cos(h), math.sin(h)))
        seg = []
        for r, a in t:
            pts, h = arc(p, h, r, a)
            seg.append(pts)
            p = pts[-1]
        corner_pts.append(np.vstack(seg))
    disp = p
    A = np.array(dirs).T  # 2 x n
    l0 = rng.uniform(0.5, 8.0, n) * w
    # minimize |l - l0|^2 + big * |A l + disp|^2 with l >= 0.3 w
    big = 1e3
    M = np.vstack((np.eye(n), big * A))
    b = np.concatenate((l0, -big * disp))
    sol = lsq_linear(M, b, bounds=(0.3 * w, 25 * w))
    l = sol.x
    if np.linalg.norm(A @ l + disp) > 0.02 * w:
        return None
    # build the polyline
    h, p, out = 0.0, np.zeros(2), [np.zeros((1, 2))]
    for li, t in zip(l, turns):
        q = p + li * np.array([math.cos(h), math.sin(h)])
        m = max(int(li / 0.05), 1)
        out.append(p + np.outer(np.linspace(0, 1, m + 1)[1:], q - p))
        p = q
        for r, a in t:
            pts, h = arc(p, h, r, a)
            out.append(pts)
            p = pts[-1]
    C = np.vstack(out)[:-1]
    return _finish(C, w, {"kinds": list(map(str, kinds)), "n": n})


# ---------------------------------------------------------------- indoor right-angle loops
def rectilinear(rng, nx=None, ny=None):
    """Hallway loop around a 'building': the block is a random union of grid cells without holes, the road runs
    around it at a fixed offset, with sharp or rounded corners."""
    nx = int(nx or rng.integers(2, 7))
    ny = int(ny or rng.integers(2, 6))
    cells = {(int(rng.integers(nx)), int(rng.integers(ny)))}
    target = int(rng.integers(max(2, nx * ny // 3), nx * ny + 1))
    while len(cells) < target:
        cx, cy = list(cells)[rng.integers(len(cells))]
        dx, dy = [(1, 0), (-1, 0), (0, 1), (0, -1)][rng.integers(4)]
        c = (cx + dx, cy + dy)
        if 0 <= c[0] < nx and 0 <= c[1] < ny:
            cells.add(c)
    a = 1.0
    block = unary_union([Polygon([(x * a, y * a), ((x + 1) * a, y * a), ((x + 1) * a, (y + 1) * a), (x * a, (y + 1) * a)])
                         for x, y in cells]).buffer(0)
    if block.geom_type != "Polygon":
        return None
    block = Polygon(block.exterior)  # fill holes: the building has no courtyard reachable by the car
    w = float(rng.uniform(0.18, 0.4)) * a
    rounding = float(rng.choice([0.0, rng.uniform(0.05, 0.5)])) * a
    join = 2 if rounding == 0 else 1
    core = block.buffer(-rounding, join_style=2).buffer(rounding, join_style=1) if rounding else block
    if core.is_empty or core.geom_type != "Polygon":
        return None
    line = core.buffer(w / 2, join_style=join, mitre_limit=10)
    if line.geom_type != "Polygon":
        return None
    C = np.asarray(line.exterior.coords)[:-1]
    return _finish(C, w, {"nx": nx, "ny": ny, "cells": len(cells), "rounding": rounding}, ds_frac=0.03)


# ---------------------------------------------------------------- loops around random trees (non-star shapes)
def _tree_wrap(edges_xy, d, w, params, join=1):
    tree = unary_union([LineString(e) for e in edges_xy])
    shape = tree.buffer(d, join_style=join, cap_style=1 if join == 1 else 3, mitre_limit=10)
    if shape.geom_type != "Polygon":
        return None
    C = np.asarray(shape.exterior.coords)[:-1]
    return _finish(C, w, params, ds_frac=0.03)


def maze(rng, nx=None, ny=None):
    """Serpentine / maze loop: the road wraps a random spanning tree of an nx x ny grid (every lane next to its
    neighbour, like a Hamiltonian cycle of the doubled grid). Corners sharp or rounded."""
    nx = int(nx or rng.integers(2, 5))
    ny = int(ny or rng.integers(2, 4))
    seen = {(0, 0)}
    stack, edges = [(0, 0)], []
    while stack:  # randomized DFS
        x, y = stack[-1]
        nb = [(x + dx, y + dy) for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]
              if 0 <= x + dx < nx and 0 <= y + dy < ny and (x + dx, y + dy) not in seen]
        if not nb:
            stack.pop()
            continue
        c = nb[rng.integers(len(nb))]
        seen.add(c)
        edges.append(((x, y), c))
        stack.append(c)
    a = 1.0
    d = a / 4
    w = float(rng.uniform(0.25, 0.4)) * a
    join = 2 if rng.uniform() < 0.5 else 1
    return _tree_wrap([[(p[0] * a, p[1] * a), (q[0] * a, q[1] * a)] for p, q in edges], d, w,
                      {"nx": nx, "ny": ny, "join": join}, join=join)


def treewrap(rng, n=None):
    """Organic non-star loop: the road wraps a random geometric tree (minimum spanning tree of random points,
    with random branch thickness), giving combs, spirals, fingers."""
    from scipy.sparse.csgraph import minimum_spanning_tree
    from scipy.spatial.distance import cdist
    n = int(n or rng.integers(3, 10))
    P = rng.uniform(0, 1, (n, 2)) * np.array([rng.uniform(1, 2.5), 1.0]) * math.sqrt(n)
    T = minimum_spanning_tree(cdist(P, P)).tocoo()
    edges = [[P[i], P[j]] for i, j in zip(T.row, T.col)]
    spacing = float(np.median([np.linalg.norm(e[1] - e[0]) for e in edges]))
    d = spacing * rng.uniform(0.2, 0.35)
    w = d * rng.uniform(0.5, 0.9)
    return _tree_wrap(edges, d, w, {"n": n, "d": d})


# ---------------------------------------------------------------- spirals
def double_spiral(rng, turns=None, square=None):
    """Two interleaved spiral arms: in along one, S-bend in the middle, out along the other, U-turn outside.
    The polar angle does not determine the position (several laps of the spiral at each angle)."""
    turns = float(turns or rng.uniform(0.6, 1.75))
    square = bool(rng.uniform() < 0.3) if square is None else square
    pitch = 1.0  # distance between successive passes of the same arm; arms alternate -> lane spacing pitch / 2
    b = pitch / (2 * math.pi)
    th0 = math.pi * rng.uniform(0.6, 1.2)
    th1 = th0 + 2 * math.pi * turns
    th = np.linspace(th0, th1 + math.pi, 3000)
    A = np.column_stack((b * th * np.cos(th), b * th * np.sin(th)))  # outward
    thb = np.linspace(th0, th1, 3000)
    B = -np.column_stack((b * thb * np.cos(thb), b * thb * np.sin(thb)))  # point-reflected arm, outward
    # S-bend: B(th0) -> A(th0) through the middle; U-turn: A end -> B end
    def hermite(p0, t0, p1, t1, m=200):
        s = np.linspace(0, 1, m)[:, None]
        h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
        k = np.linalg.norm(p1 - p0)
        return h00 * p0 + h10 * t0 * k + h01 * p1 + h11 * t1 * k
    tA = np.gradient(A, axis=0)
    tB = np.gradient(B, axis=0)
    unit = lambda v: v / np.linalg.norm(v)
    s_bend = hermite(B[0], -unit(tB[0]), A[0], unit(tA[0]))
    u_turn = hermite(A[-1], unit(tA[-1]), B[-1], -unit(tB[-1]))
    C = np.vstack((s_bend[:-1], A[:-1], u_turn[:-1], B[::-1][:-1]))
    if square:  # squarish spiral: push the points towards the L-inf ball
        r2 = np.linalg.norm(C, axis=1, keepdims=True)
        rinf = np.max(np.abs(C), axis=1, keepdims=True)
        C = C * (r2 / np.maximum(rinf, 1e-9)) ** rng.uniform(0.5, 1.0)
    w = pitch / 2 * rng.uniform(0.45, 0.75)
    return _finish(smooth_closed(resample_closed(C, 0.01), 5), w, {"turns": turns, "square": square})


def twist_points(P, center, strength, r0, sign=1.0):
    """Bijective twist about ``center``: rotate every point by sign * strength * log(1 + r / r0). Circles map to
    themselves, so a simple closed curve stays simple."""
    d = P - center
    r = np.linalg.norm(d, axis=1)
    a = sign * strength * np.log1p(r / r0)
    c, s = np.cos(a), np.sin(a)
    return center + np.column_stack((c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]))


def twisted(rng):
    """An OAI or spline loop pushed through a strong random twist (bijective, so no crossings): spirals and
    hooks whose polar angle is not unique."""
    base = None
    for _ in range(10):
        base = (oai if rng.uniform() < 0.5 else spline)(rng)
        if base is not None:
            break
    if base is None:
        return None
    C = base["C"]
    w = float(np.median(base["wl"] + base["wr"]))
    span = np.ptp(C, axis=0).max()
    center = C.mean(axis=0) + rng.uniform(-0.25, 0.25, 2) * span
    strength = rng.uniform(1.5, 4.0)
    r0 = span * rng.uniform(0.05, 0.3)
    C2 = twist_points(resample_closed(C, w * 0.05), center, strength, r0, sign=rng.choice([-1.0, 1.0]))
    out = _finish(C2, w, {"base": base["params"], "strength": strength, "r0_frac": r0 / span})
    return out


# ---------------------------------------------------------------- blob: very uneven widths and islands
def blob(rng):
    """A spline loop whose road width changes a lot (wide halls, narrow passages, asymmetric), with islands in
    the widest parts."""
    base = spline(rng, n=int(rng.integers(5, 12)), noise=rng.uniform(0.1, 0.5), width_frac=rng.uniform(0.08, 0.14))
    if base is None:
        return None
    C = base["C"]
    w = float(np.median(base["wl"] + base["wr"]))
    L = length(C)
    s = np.linspace(0, 2 * math.pi, len(C), endpoint=False)
    def proc():
        k = rng.integers(1, 6, 4)
        return sum(rng.normal() * np.sin(kk * s + rng.uniform(0, 6.3)) for kk in k)
    amp = rng.uniform(0.35, 0.8)
    fl = np.exp(amp * proc() / 1.4)
    fr = np.exp(amp * proc() / 1.4)
    wl = 0.5 * w * np.clip(fl, 0.4, 6.0)
    wr = 0.5 * w * np.clip(fr, 0.4, 6.0)
    # keep the corridor from touching other parts of itself
    clear = ribbon_self_clearance(C, ignore_arc=3.0 * w * 3)
    cap = clear / 1.3 / 2
    wl, wr = np.minimum(wl, cap), np.minimum(wr, cap)
    islands = []
    tot = wl + wr
    n_isl = int(rng.integers(0, 3))
    n = left_normals_local(C)
    sarc = np.arange(len(C)) * (L / len(C))
    used = []
    for i in np.argsort(-tot):
        if len(islands) >= n_isl:
            break
        size = min(tot[i] - 2.0 * w, tot[i] * 0.45)
        if size < 0.25 * w:
            break
        if any(min(abs(sarc[i] - u), L - abs(sarc[i] - u)) < 6 * w for u in used):
            continue
        used.append(sarc[i])
        islands.append(_random_blob(rng, C[i] + n[i] * (wl[i] - wr[i]) / 2, size / 2))
    return {"C": C, "wl": wl, "wr": wr, "islands": islands,
            "params": {"base": base["params"], "islands": len(islands), "L_over_w": L / w}}


def left_normals_local(C):
    t = np.roll(C, -1, axis=0) - np.roll(C, 1, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    return np.column_stack((-t[:, 1], t[:, 0]))


def _random_blob(rng, c, r, n=12):
    a = np.sort(rng.uniform(0, 2 * math.pi, n))
    rr = r * rng.uniform(0.6, 1.0, n)
    P = c + np.column_stack((rr * np.cos(a), rr * np.sin(a)))
    return np.asarray(Polygon(P).convex_hull.buffer(0.1 * r).exterior.coords)[:-1]


# ---------------------------------------------------------------- compact: short tracks with few corners
def compact(rng, kind=None):
    """Short, simple loops like small lab tracks: oval, stadium, rounded triangle / quad / pentagon, L, D, kidney.
    Length / road width 8-22, so at normal road widths they are 15-35 m long."""
    from shapely.affinity import rotate as _rot, scale as _scale
    from shapely.geometry import box as _box
    kind = kind or rng.choice(["oval", "stadium", "polygon", "polygon", "L", "D", "kidney"])
    if kind == "oval":
        P = _scale(Point(0, 0).buffer(1.0, resolution=64), rng.uniform(1.0, 2.2), 1.0)
    elif kind == "stadium":
        a = rng.uniform(1.0, 3.0)
        P = _box(-a, -1, a, 1).buffer(0)
        r = rng.uniform(0.3, 1.0)
        P = P.buffer(-r, join_style=1).buffer(r, join_style=1)
    elif kind == "polygon":
        k = int(rng.integers(3, 6))
        ang = np.sort((np.arange(k) + rng.uniform(-0.25, 0.25, k)) * 2 * math.pi / k)
        rad = rng.uniform(0.7, 1.3, k)
        P = Polygon(np.column_stack((rad * np.cos(ang), rad * np.sin(ang)))).convex_hull
        r = rng.uniform(0.15, 0.45)
        P = P.buffer(-r, join_style=1).buffer(r, join_style=1)
    elif kind == "L":
        a, b, t = rng.uniform(1.5, 3.0), rng.uniform(1.5, 3.0), rng.uniform(0.8, 1.4)
        P = unary_union([_box(0, 0, a, t), _box(0, 0, t, b)])
        r = rng.uniform(0.2, 0.5)
        P = P.buffer(-r, join_style=1).buffer(2 * r, join_style=1).buffer(-r, join_style=1)
    elif kind == "D":
        P = unary_union([Point(0, 0).buffer(1.0, resolution=64).intersection(_box(0, -1, 1, 1)),
                         _box(-rng.uniform(0.3, 1.5), -1, 0, 1)])
        r = rng.uniform(0.2, 0.5)
        P = P.buffer(-r, join_style=1).buffer(r, join_style=1)
    else:  # kidney: an oval with a round bite out of one side
        P = _scale(Point(0, 0).buffer(1.0, resolution=64), rng.uniform(1.4, 2.2), 1.0)
        P = P.difference(Point(0, rng.uniform(0.9, 1.3)).buffer(rng.uniform(0.4, 0.7), resolution=64))
        r = rng.uniform(0.15, 0.35)
        P = P.buffer(r, join_style=1).buffer(-r, join_style=1)
    if P.is_empty or P.geom_type != "Polygon":
        return None
    P = _rot(P, rng.uniform(0, 360), origin=(0, 0))
    C = np.asarray(P.exterior.coords)[:-1]
    C = resample_closed(C, 0.01)
    ratio = rng.uniform(8.0, 22.0)
    w = length(C) / ratio
    return _finish(C, w, {"kind": str(kind), "ratio": ratio}, ds_frac=0.03)


GENERATORS = {"oai": oai, "spline": spline, "pieces": pieces, "rectilinear": rectilinear, "maze": maze,
              "treewrap": treewrap, "spiral": double_spiral, "twisted": twisted, "blob": blob,
              "compact": compact}
