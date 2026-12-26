"""Sample modified maps from the base maps, fast and in parallel.

    from RandomizedSimulator.track_generator.sampler import Sampler
    s = Sampler("RandomizedSimulator/config/tracks.yaml", workers=8)
    maps = s.sample(1000, seed=0)                         # list of TrackMap, in memory
    infos = s.sample(1000, seed=0, out_dir="/dev/shm/tracks")   # gym map folders instead (RAM disk)

Every instance is reproducible from (base map, seed, spec): ``meta["base"]``, ``meta["seed"]``, ``meta["params"]``.

CLI:  python -m RandomizedSimulator.track_generator.sampler --n 1000 --workers 8 [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import yaml

from . import modifiers as M
from .base import BASE_DIR, load
from .core import TrackMap, curvature, length, resample_closed, widths, write_gym_map
from .obstacles import place_obstacles
from .validate import (check, descriptors, extract_centerline, lanes_merged, offset_line, sample as sample_at,
                       slow_lap, smooth_line, topology_ok)

HERE = Path(__file__).resolve().parent
DEFAULT_SPEC = HERE.parent / "config" / "tracks.yaml"
STRAT_KEYS = ["hairpin_frac", "corner_frac", "width_cv", "L_over_W", "turning", "polar_multi",
              "longest_straight_frac", "aspect", "open_frac", "asym"]


def load_spec(spec):
    if spec is None:
        spec = DEFAULT_SPEC
    if isinstance(spec, (str, Path)):
        with open(spec, encoding="utf-8") as f:
            spec = yaml.safe_load(f)
    return spec


def load_index(root):
    with open(Path(root) / "index.json", encoding="utf-8") as f:
        return json.load(f)


def feature_matrix(entries):
    """Rank-normalized stratification descriptors (each column uniform in [0, 1])."""
    X = np.array([[e["descriptors"][k] for k in STRAT_KEYS] for e in entries], dtype=float)
    R = np.argsort(np.argsort(X, axis=0), axis=0).astype(float)
    return R / max(len(X) - 1, 1)


def base_weights(entries, spec):
    """Sampling probability of every base map: source share x density^-balance within the source."""
    bal = float(spec["base"].get("balance", 0.0))
    shares = spec["base"]["sources"]
    excl = set(spec["base"].get("exclude", []))
    src = np.array([e["source"] for e in entries])
    keep = np.array([e["source"] in shares and shares[e["source"]] > 0 and
                     not any(x == e["name"] or e["name"].endswith("_" + x) or e.get("orig") == x for x in excl)
                     for e in entries])
    X = feature_matrix(entries)
    w = np.zeros(len(entries))
    present = [s for s in shares if s in set(src[keep])]
    total = sum(shares[s] for s in present)
    for s in present:
        idx = np.where(keep & (src == s))[0]
        if len(idx) == 1:
            w[idx] = shares[s] / total
            continue
        from scipy.spatial import cKDTree
        k = min(10, len(idx) - 1)
        d, _ = cKDTree(X[idx]).query(X[idx], k + 1)
        dens = 1.0 / np.maximum(d[:, -1], 1e-6) ** X.shape[1]
        ws = dens ** -bal
        ws = ws / ws.sum()
        cap = float(spec["base"].get("max_weight_factor", 3.0)) / len(idx)  # no single outlier dominates
        for _ in range(10):
            ws = np.minimum(ws, cap)
            ws = ws / ws.sum()
        w[idx] = ws * shares[s] / total
    return w / w.sum()


def draw_target(rng, spec):
    """(median road width, centerline length) an instance is scaled towards. Width log-uniform; length log-normal
    around ``length_median`` (spread ``length_sigma`` in log units), cut to the ``length`` range, or log-uniform
    when no median is given."""
    sc = spec["scale"]
    lo, hi = sc["length"]
    if sc.get("length_median"):
        for _ in range(100):
            L = math.exp(rng.normal(math.log(sc["length_median"]), sc.get("length_sigma", 0.5)))
            if lo <= L <= hi:
                break
        else:
            L = min(max(L, lo), hi)
    else:
        L = _logu(rng, sc["length"])
    return _logu(rng, sc["median_width"]), L


def _u(rng, r):
    return float(rng.uniform(r[0], r[1]))


def _logu(rng, r):
    return float(math.exp(rng.uniform(math.log(r[0]), math.log(r[1]))))


def make_instance(base: TrackMap, spec, rng, target=None):
    """One modified copy of ``base``. ``target`` = (median width, length) to scale towards (drawn from the spec if
    None). Returns (TrackMap, None) or (None, reason)."""
    c = spec["constraints"]
    d0 = base.meta["descriptors"]
    P = {}
    tm = base.copy()
    tm.meta = {"base": base.meta["name"], "source": base.meta["source"]}
    if rng.uniform() < spec.get("reverse_p", 0.0):
        tm = M.reverse(tm)
        P["reverse"] = True

    # scale towards the target size, then the minimum gap of this instance
    af = spec["affine"]
    a = _logu(rng, af["anisotropy"]) if rng.uniform() < af.get("p", 1.0) and af["anisotropy"][1] > 1.0 else 1.0
    native = base.meta.get("native", False) and rng.uniform() < spec["base"].get("real_native_p", 0.0)
    W0, L0 = d0["width_median"], d0["length"]
    Wmin0 = base.meta.get("wmin_clear", d0["width_min"])  # narrowest road (from the wall distance on C)
    ext0 = float(np.ptp(base.C, axis=0).max()) + W0
    if target is None:
        target = draw_target(rng, spec)
    lw = float(spec["scale"].get("length_weight", 0.5))  # how much the length target counts against the width's
    s = 1.0 if native else (target[0] / W0) ** (1 - lw) * (target[1] / L0) ** lw
    s_lo = c["length"][0] / L0
    s_hi = min(c["length"][1] / L0, c["max_extent"] / (ext0 * math.sqrt(a)))
    # never so small that the road gets narrower than the gap floor allows (long winding maps: make them longer
    # instead of failing), nor narrower than the smallest target width
    s_w = c.get("gap_floor", 0.6) * 1.08 / (0.85 * Wmin0)
    s_lo = max(s_lo, s_w)
    if s_lo > s_hi:
        return None, "no scale satisfies length, extent and road width"
    s = min(max(s, s_lo), s_hi)
    a = min(a, (s / s_w) ** 2) if a > 1.0 else a  # less stretch rather than a road below the gap floor
    gap = min(_u(rng, c["gap"]), 0.85 * Wmin0 * s / math.sqrt(a))
    if gap < c.get("gap_floor", 0.6):
        return None, "too narrow at this scale"
    theta = rng.uniform(0, 2 * math.pi) if af.get("rotate", True) else 0.0
    phi = rng.uniform(0, 2 * math.pi) if a > 1.0 else 0.0
    refl = bool(rng.uniform() < af.get("reflect_p", 0.0))
    P["affine"] = {"scale": s, "anisotropy": a, "theta": theta, "phi": phi, "reflect": refl, "native": native}
    P["gap"] = gap
    tm = M.affine(tm, s, a, theta, phi, refl)
    if tm is None:
        return None, "map too large"
    tm.meta = {"base": base.meta["name"], "source": base.meta["source"]}

    ref_structure = M.structure(tm.grid)  # floor regions and wall pieces must survive every change below
    area0 = M.reach_area(tm)  # and the floor the car can reach must not grow more than intended
    from .validate import merge_pairs
    merge0 = merge_pairs(tm.grid, tm.C, tm.grid.clearance())  # nor may lanes merge (more than in the base)
    # wall distance changes, applied together
    W = spec.get("widths", {})
    ws = None
    for key in ("widen", "width_profile", "bottleneck", "open_area", "funnel"):
        if key not in W or rng.uniform() >= W[key]["p"]:
            continue
        q = W[key]
        if ws is None:
            ws = M.Widths(tm)
        if key == "widen":
            prm = {"factor": q["factor"]}
        elif key == "width_profile":
            prm = {"sigma": _u(rng, q["sigma"]), "corr_len": _u(rng, q["corr_len"]),
                   "asymmetric": bool(rng.uniform() < q.get("asymmetric_p", 0.5))}
        elif key == "bottleneck":  # the passage may be narrower than the drawn gap: the gap follows it below
            prm = {"count": int(rng.integers(q["count"][0], q["count"][1] + 1)), "factor": q["factor"],
                   "min_width": max(q["min_width"], c.get("gap_floor", 0.6) / 0.95 + 0.01), "length_m": q["length"]}
        else:
            prm = {"count": int(rng.integers(q["count"][0], q["count"][1] + 1)), "width": q.get("width"),
                   "length_m": q["length"]}
            if key == "funnel":
                prm.pop("width")
                prm["factor"] = q["factor"]
        getattr(M, key)(ws, rng, **prm)
        P[key] = prm
    if ws is not None:
        tm = ws.apply(floor=(P["bottleneck"]["min_width"] if "bottleneck" in P else gap * 1.1))
        if M.structure(tm.grid) != ref_structure:
            return None, "width change opened or closed a wall"
        if M.reach_area(tm) > 1.15 * area0 + 1.3 * max(ws.added_area(), 0.0) + 2.0:
            return None, "width change ate into a wall"
        if lanes_merged(tm.grid, tm.C, tm.grid.clearance(), merge0):
            return None, "width change merged two lanes"
    area1 = M.reach_area(tm)

    # deformations
    R = spec.get("raster", {})
    if "corner_rounding" in R and rng.uniform() < R["corner_rounding"]["p"]:
        prm = {"radius": _u(rng, R["corner_rounding"]["radius"])}
        tm = M.corner_rounding(tm, **prm)
        prm["radius"] = tm.meta.pop("rounding_radius", prm["radius"])  # what was actually used
        if prm["radius"] > 0:
            P["corner_rounding"] = prm
    if "elastic" in R and rng.uniform() < R["elastic"]["p"]:
        prm = {"amplitude": _u(rng, R["elastic"]["amplitude"]), "corr_len": _u(rng, R["elastic"]["corr_len"])}
        tm = M.elastic(tm, rng, **prm)
        P["elastic"] = prm
    if "twist" in R and rng.uniform() < R["twist"]["p"]:
        prm = {"strength": _u(rng, R["twist"]["strength"])}
        tm = M.twist(tm, rng, **prm)
        if tm is None:
            return None, "map too large"
        P["twist"] = prm
    for key in ("roughness", "wall_wobble"):  # fine and coarse wall noise, the same operation
        if key in R and rng.uniform() < R[key]["p"]:
            prm = {"amplitude": _u(rng, R[key]["amplitude"]), "corr_len": _u(rng, R[key]["corr_len"])}
            tm = M.roughness(tm, rng, **prm)
            P[key] = prm
    deform = "+".join(k for k in P if k in ("corner_rounding", "elastic", "twist", "roughness", "wall_wobble"))
    if M.structure(tm.grid) != ref_structure:
        return None, f"deformation opened or closed a wall ({deform})"
    if deform and M.reach_area(tm) > 1.2 * area1 + 2.0:  # bending and wobbling keep the area roughly
        return None, f"deformation ate into a wall ({deform})"
    if deform and lanes_merged(tm.grid, tm.C, tm.grid.clearance(), merge0):
        return None, f"deformation merged two lanes ({deform})"

    # the centerline was carried along by every modification; it must still be on the road, and walls must not
    # have opened (rounding, wobble and resampling can erase thin walls between neighbouring parts)
    clear = tm.grid.clearance()
    tm.C = M.relax_to_center(tm.grid, resample_closed(tm.C, 0.1), clear)
    c_at = sample_at(clear, tm.grid, tm.C)
    if c_at.min() < 0.5 * 0.25:
        return None, "centerline off the road (" + "+".join(k for k in P if k not in ("gap", "affine")) + ")"
    # deformations may have narrowed the road: the gap of this instance is at most what the road allows
    narrow = 2 * float(np.percentile(c_at, 0.5))
    tm.meta["narrowest_road"] = narrow  # [m] before obstacles
    if narrow > 8.0:  # even the narrowest point is a hall: the centerline left the corridor (open scanned maps)
        return None, "centerline outside the track"
    if narrow < gap / 0.95:
        if 0.95 * narrow < c.get("gap_floor", 0.6):
            return None, "too narrow after deformation"
        gap = 0.95 * narrow
        P["gap"] = gap
    if base.meta.get("single_route", True) and any(k in P for k in ("corner_rounding", "roughness", "wall_wobble",
                                                                     "elastic", "twist", "open_area")):
        ok, _ = topology_ok(tm.grid, clear, tm.C)
        if not ok:
            return None, "shortcut after deformation"

    Wl = spec.get("walls", {})
    if "thin_walls" in Wl and rng.uniform() < Wl["thin_walls"]["p"]:
        prm = {"thickness": _u(rng, Wl["thin_walls"]["thickness"])}
        tm = M.thin_walls(tm, **prm)
        P["thin_walls"] = prm
    if "wall_gaps" in Wl and rng.uniform() < Wl["wall_gaps"]["p"]:
        prm = {"count": int(rng.integers(Wl["wall_gaps"]["count"][0], Wl["wall_gaps"]["count"][1] + 1)),
               "width": Wl["wall_gaps"]["width"], "depth": Wl["wall_gaps"]["depth"]}
        tm = M.wall_gaps(tm, rng, **prm)
        P["wall_gaps"] = prm
    tm = M.crop_to_track(tm, 1.0)
    clear = tm.grid.clearance()
    ext = float(np.ptp(tm.C, axis=0).max())
    if ext > c["max_extent"]:
        return None, "too large after deformation"
    if not c["length"][0] <= length(tm.C) <= c["length"][1] * 1.15:
        return None, "length out of range after deformation"

    # start: a straight-ish, clear point
    k = curvature(tm.C)
    ca = sample_at(clear, tm.grid, tm.C)
    cand = np.where((np.abs(k) < 0.5) & (ca >= gap / 2 + 0.05))[0]
    if not len(cand):
        return None, "no start position"
    i0 = int(rng.choice(cand))
    tm.C = np.roll(tm.C, -i0, axis=0)

    # obstacles
    O = spec.get("obstacles")
    if O and rng.uniform() < O.get("p", 0.0):
        place_obstacles(tm, rng, O, gap, start_idx=0, start_clear=c.get("start_clear", 3.0))
        clear = tm.grid.clearance()
        P["obstacles"] = len(tm.obstacles)

    ok, line, info = check(tm.grid, tm.C, gap, clear, need_topology=False)
    if not ok:
        return None, info.get("reason", "check")
    sm_cfg = c.get("line_smoothing")
    if sm_cfg:   # curvature-limited smoothing of the drive line; kept only if the slow lap still passes
        need = min(float(sm_cfg.get("clearance", 0.3)), gap / 2)
        sm_line, r0, r1 = smooth_line(tm.grid, clear, line, need, r_target=float(sm_cfg.get("r_target", 0.6)),
                                      iters=int(sm_cfg.get("iters", 300)))
        ok_s, _ = slow_lap(tm.grid, clear, sm_line)
        P["line_smoothing"] = {"min_radius_before": round(r0, 3), "min_radius_after": round(r1, 3), "kept": bool(ok_s)}
        if ok_s:
            line = sm_line
    ol_cfg = c.get("offset_line")
    if ol_cfg:   # cheap raceline-like line (tracks_v2 tight regime, 2026-11-25); kept only if the slow lap passes
        ol = offset_line(tm.grid, clear, line, rng, gain=float(ol_cfg.get("gain", 1.0)),
                         sigma_m=float(ol_cfg.get("sigma_m", 1.0)), wander=float(ol_cfg.get("wander", 0.5)),
                         wander_corr_m=tuple(ol_cfg.get("wander_corr_m", (3.0, 8.0))),
                         clearance=max(float(ol_cfg.get("clearance", 0.15)), 0.0))
        ok_o, _ = slow_lap(tm.grid, clear, ol)
        P["offset_line"] = {"kept": bool(ok_o)}
        if ok_o:
            line = ol
    tm.drive = line
    yaw = float(math.atan2(*(line[1] - line[0])[::-1]))
    tm.start = (float(line[0, 0]), float(line[0, 1]), yaw)
    wl, wr, _, _ = widths(tm.grid, tm.C)
    tm.meta.update({"params": P, "descriptors": descriptors(tm.C, wl, wr), "lap_check": info.get("lap"),
                    "line": info.get("line")})
    return tm, None


# ---------------------------------------------------------------- parallel sampling
_W = {}


def _init(spec, root, names, probs, log_lw):
    import cv2
    cv2.setNumThreads(1)  # one thread per worker process; the pool is the parallelism
    _W.update(spec=spec, root=root, names=names, probs=probs, log_lw=log_lw, cache=OrderedDict(),
              spec_tight=tight_spec(spec), spec_broad=broad_spec(spec))


def tight_spec(spec):
    """IPZ50-like instances (spec "tight": p, median_width, length, gap, gap_floor): narrow road,
    passages down to the car width + a few cm (pairing max_width), short loops. None without a "tight" section."""
    t = spec.get("tight")
    if not t:
        return None
    import copy
    sp = copy.deepcopy(spec)
    sp["constraints"].update(gap=t["gap"], gap_floor=t["gap_floor"])
    sp["scale"].update(median_width=t["median_width"], length=t["length"], length_median=None)
    if "line_smoothing" in t:   # IPZ50-like drive line: corner-cutting, closer to the walls (2026-11-25)
        sp["constraints"]["line_smoothing"] = dict(t["line_smoothing"])
    if "offset_line" in t:
        sp["constraints"]["offset_line"] = dict(t["offset_line"])
    if "length_weight" in t:   # how much the scale follows the length target instead of the width target
        sp["scale"]["length_weight"] = float(t["length_weight"])
    if "bottleneck" in t:
        sp["widths"]["bottleneck"] = dict(t["bottleneck"])
    return sp


def broad_spec(spec):
    """icra2022-like broad instances (icra2022: median road 1.96 m, 65 m lap): the scale follows the
    width target (long winding bases get long instead of narrow), sometimes the whole road is widened. None without
    a "broad" section."""
    b = spec.get("broad")
    if not b:
        return None
    import copy
    sp = copy.deepcopy(spec)
    sp["scale"].update(median_width=b["median_width"], length=b["length"], length_median=b.get("length_median"),
                       length_sigma=b.get("length_sigma", 0.5), length_weight=float(b.get("length_weight", 0.1)))
    if "max_length" in b:
        sp["constraints"]["length"] = [sp["constraints"]["length"][0], b["max_length"]]
    if "max_extent" in b:
        sp["constraints"]["max_extent"] = b["max_extent"]
    if "widen" in b:
        sp.setdefault("widths", {})["widen"] = dict(b["widen"])
    for k, v in (b.get("raster") or {}).items():   # v6: strongly distorted broad maps
        sp.setdefault("raster", {})[k] = dict(v)
    return sp


def _base(name):
    """Base map from the worker's cache (bit-packed, ~60 kB per map, so all base maps fit) or from disk."""
    cache = _W["cache"]
    if name not in cache:
        tm = load(name, _W["root"])
        tm.meta["wmin_clear"] = 2 * float(np.percentile(sample_at(tm.grid.clearance(), tm.grid, tm.C), 0.5))
        cache[name] = (np.packbits(tm.grid.free), tm.grid.free.shape, tm)
        if len(cache) > 4000:
            cache.popitem(last=False)
    bits, shape, tm = cache[name]
    out = TrackMap(type(tm.grid)(np.unpackbits(bits, count=shape[0] * shape[1]).reshape(shape), tm.grid.origin,
                                 tm.grid.res), tm.C, tm.meta)
    return out


def _task(args):
    seed, out_dir = args[:2]
    forced = args[2] if len(args) > 2 else None   # stratified sampling (2026-11-26): this base map first
    rng = np.random.default_rng(seed)
    reasons = {}
    u_ = rng.uniform()
    tight = _W.get("spec_tight") is not None and u_ < _W["spec"]["tight"]["p"]
    p_b = 0.0
    if _W.get("spec_broad") is not None:   # v6: broad share per source of the assigned base map
        bs = _W["spec"]["broad"]
        p_b = (bs.get("p_source") or {}).get(str(forced).split("/")[0] if forced is not None else None, bs["p"])
    broad = (not tight and _W.get("spec_broad") is not None
             and u_ < _W["spec"].get("tight", {}).get("p", 0.0) * (_W.get("spec_tight") is not None) + p_b)
    spec = _W["spec_tight"] if tight else (_W["spec_broad"] if broad else _W["spec"])
    for _ in range(20):
        target = draw_target(rng, spec)
        # prefer base maps whose length / width is near the target's (soft: a factor 2.5 off still counts half),
        # weighted as usual
        lr = np.log(target[1] / target[0])
        near = np.exp(-0.5 * ((_W["log_lw"] - lr) / math.log(2.5)) ** 2 * 1.39)
        p = _W["probs"] * np.maximum(near, 0.05)
        name = _W["names"][rng.choice(len(_W["names"]), p=p / p.sum())]
        if forced is not None and _ < 19:   # the assigned base (19 draws of a target), then the weighted draw
            name = forced
        base = _base(name)
        for _t in range(spec["constraints"].get("tries", 6)):
            tm, why = make_instance(base, spec, rng, target)
            if tm is not None:
                tm.meta["seed"] = int(seed)
                tm.meta["tight"] = bool(tight)
                tm.meta["broad"] = bool(broad)
                tm.meta["rejects"] = reasons
                if out_dir:
                    nm = f"inst_{seed:08d}"
                    write_gym_map(tm, Path(out_dir) / nm, nm)
                    return {"name": nm, **tm.meta}
                tm.grid.free = (np.packbits(tm.grid.free), tm.grid.free.shape)  # 8x less to send back
                return tm
            reasons[why] = reasons.get(why, 0) + 1
    return {"failed": True, "seed": int(seed), "rejects": reasons}


class Sampler:
    def __init__(self, spec=None, root=None, workers=8):
        self.spec = load_spec(spec)
        self.root = Path(root or self.spec["base"].get("root") or BASE_DIR)
        self.index = load_index(self.root)
        self.probs = base_weights(self.index, self.spec)
        keep = self.probs > 0
        self.names = [e["path"] for e, k in zip(self.index, keep) if k]
        self.p = self.probs[keep] / self.probs[keep].sum()
        self.log_lw = np.log([e["descriptors"]["L_over_W"] for e, k in zip(self.index, keep) if k])
        self.workers = workers
        self._pool = None  # kept alive between calls: workers keep their base-map cache

    def sample(self, n, seed=0, out_dir=None, idx=None):
        """idx (2026-11-26, pool rotation): only these instance indices of the n (the same maps as in the full set)."""
        seeds = [int(x) for x in np.random.SeedSequence(seed).generate_state(n)]
        args = [(s, str(out_dir) if out_dir else None) for s in seeds]
        if self.spec["base"].get("stratified"):   # every base map equally often (round robin)
            args = [(s_, o_, self.names[i % len(self.names)]) for i, (s_, o_) in enumerate(args)]
        if idx is not None:
            args = [args[int(i)] for i in idx]
        if self.workers <= 1:
            _init(self.spec, self.root, self.names, self.p, self.log_lw)
            res = [_task(a) for a in args]
            for r in res:
                if isinstance(r, TrackMap) and isinstance(r.grid.free, tuple):
                    bits, shape = r.grid.free
                    r.grid.free = np.unpackbits(bits, count=shape[0] * shape[1]).reshape(shape)
            return res
        import multiprocessing as mp
        ctx = mp.get_context("fork")
        if self._pool is None:
            self._pool = ctx.Pool(self.workers, initializer=_init,
                                  initargs=(self.spec, self.root, self.names, self.p, self.log_lw))
        res = self._pool.map(_task, args, chunksize=max(1, len(args) // (self.workers * 8)))
        for r in res:
            if isinstance(r, TrackMap) and isinstance(r.grid.free, tuple):
                bits, shape = r.grid.free
                r.grid.free = np.unpackbits(bits, count=shape[0] * shape[1]).reshape(shape)
        return res

    def close(self):
        if self._pool is not None:
            self._pool.close()
            self._pool = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default=str(DEFAULT_SPEC))
    ap.add_argument("--root", default=None)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None, help="write gym map folders here (e.g. /dev/shm/tracks)")
    a = ap.parse_args()
    s = Sampler(a.spec, a.root, a.workers)
    t = time.time()
    res = s.sample(a.n, a.seed, a.out)
    dt = time.time() - t
    failed = sum(1 for r in res if isinstance(r, dict) and r.get("failed"))
    print(f"{a.n} instances in {dt:.2f} s ({1000 * dt / a.n:.1f} ms each, {a.workers} workers), {failed} failed")


if __name__ == "__main__":
    main()
