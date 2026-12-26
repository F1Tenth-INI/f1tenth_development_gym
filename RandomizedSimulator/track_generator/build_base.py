"""Build the base-map library: generated tracks (over-generated, then thinned to an even spread in descriptor
space), real maps (utilities/maps + external collections), real circuit shapes re-ribboned to F1TENTH
proportions, and drawn images (track_generator/drawn/*.png).

    python -m RandomizedSimulator.track_generator.build_base --quota 100 --oversample 2.5 \
        --circuit-variants 2 --workers 8 [--out DIR] [--only real,drawn]

Writes one gym map folder per base map and ``index.json`` into --out (default RandomizedSimulator/base_maps).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import base as B
from . import generators as G
from .core import _json_default

HERE = Path(__file__).resolve().parent
GYM = HERE.parents[1]
EXTERNAL = HERE / "external"
DRAWN = HERE / "drawn"
GEN_SOURCES = list(G.GENERATORS)
SKIP_REAL = {
    "spielberg",  # a downscaled F1 circuit drawn with dotted walls; the circuit source has it already
    "ai_makerspace",  # a room with shelves, not a track: the "loop" is just around one shelf
    "levine",  # hallway scan with open, unwalled surroundings: scaled copies lose the corridor
    "ipz33",  # a room with only a hook-shaped inner wall: the outer track boundary is not in the scan
}


def _gen_one(args):
    source, seed = args
    rng = np.random.default_rng(seed)
    for _ in range(30):
        out = G.GENERATORS[source](rng)
        if out is None:
            continue
        tm = B.from_ribbon(out)
        if tm is None:
            continue
        tm = B.finalize(tm, source, f"{source}_s{seed}")
        if tm is not None:
            tm.meta["seed"] = int(seed)
            return tm
    return None


def real_folders():
    """(name, folder, yaml stem) of every gym/ROS map we can read, deduplicated by name."""
    seen, out = set(), []
    roots = [GYM / "utilities" / "maps", EXTERNAL / "race_stack", EXTERNAL / "f1tenth_simulator",
             EXTERNAL / "f1tenth_gym", EXTERNAL / "f1tenth-maps"]
    for root in roots:
        for y in sorted(root.rglob("*.yaml")):
            if y.stem in ("pf_map", "speed_scaling", "ot_sectors", "config_map_gym") or "wp" in y.stem \
                    or y.stem.startswith("OAI_generator"):
                continue
            try:
                txt = y.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if "image:" not in txt or "resolution" not in txt:
                continue
            name = y.stem.replace("_map", "")
            if name.lower() in SKIP_REAL or name.lower() in seen:
                continue
            seen.add(name.lower())
            out.append((name, y.parent, y.stem))
    return out


def _real_one(args):
    name, folder, stem = args
    try:
        tm = B.from_gym_folder(folder, yaml_name=stem)
    except Exception as e:  # unreadable or not a loop
        return None, f"{name}: {e!r}"
    if tm is None:
        return None, f"{name}: no ring-shaped track"
    tm.meta["orig"] = name
    r = B.finalize(tm, "real", f"real_{name}")
    return r, None if r is not None else f"{name}: {tm.meta.get('reject')}"


def circuit_shapes():
    """(name, centerline, relative width) of every real circuit (TUM database, f1tenth_racetracks)."""
    out, seen = [], set()
    for f in sorted((EXTERNAL / "racetrack-database" / "tracks").glob("*.csv")):
        d = np.loadtxt(f, delimiter=",", comments="#")
        out.append((f.stem, d[:, :2], d[:, 2] + d[:, 3]))
        seen.add(f.stem.lower())
    for f in sorted((EXTERNAL / "f1tenth_racetracks").glob("*/*_centerline.csv")):
        nm = f.parent.name.replace(" ", "")
        if nm.lower() in seen:
            continue
        d = np.loadtxt(f, delimiter=",", comments="#")
        out.append((nm, d[:, :2], d[:, 2] + d[:, 3]))
    return out


def _circuit_one(args):
    name, C, wrel, seed = args
    rng = np.random.default_rng(seed)
    for _ in range(10):
        out = B.from_centerline_shape(C, wrel, rng)
        if out is None:
            continue
        tm = B.from_ribbon(out)
        if tm is None:
            continue
        tm = B.finalize(tm, "circuit", f"circuit_{name}_s{seed}")
        if tm is not None:
            tm.meta["orig"] = name
            return tm
    return None


def _drawn_one(path):
    """track_generator/drawn/*.png -> source "drawn"; track_generator/drawn/<sub>/*.png -> source <sub> (e.g. "claude")."""
    source = "drawn" if path.parent == DRAWN else path.parent.name
    tm = B.from_image(path)
    if tm is None:
        return None, f"{path.name}: no ring-shaped track"
    tm.meta["orig"] = path.stem
    r = B.finalize(tm, source, f"{source}_{path.stem}")
    return r, None if r is not None else f"{path.name}: {tm.meta.get('reject')}"


def fps_select(tms, k, rng):
    """Farthest-point selection of k maps in rank-normalized descriptor space (even coverage)."""
    from .sampler import feature_matrix
    if len(tms) <= k:
        return tms
    X = feature_matrix([{"descriptors": t.meta["descriptors"]} for t in tms])
    chosen = [int(rng.integers(len(tms)))]
    d = np.linalg.norm(X - X[chosen[0]], axis=1)
    while len(chosen) < k:
        i = int(np.argmax(d))
        chosen.append(i)
        d = np.minimum(d, np.linalg.norm(X - X[i], axis=1))
    return [tms[i] for i in chosen]


def overviews(out, index, sources):
    """base_maps/<source>/overview.png: all maps of each (re)built source on one sheet."""
    from .contact_sheet import sheet
    for src in sorted(sources):
        ents = [e for e in index if e["source"] == src]
        tms = [B.load(e["path"], out) for e in ents]
        for t in tms:
            t.start = None
        titles = [f"{e['name']}\nL {e['descriptors']['length']:.0f} m  W {e['descriptors']['width_median']:.2f} m"
                  for e in ents]
        sheet(tms, titles, Path(out) / src / "overview.png", cols=min(8, max(len(tms), 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(B.BASE_DIR))
    ap.add_argument("--quota", type=int, default=100, help="maps per generator")
    ap.add_argument("--quotas", default="", help="per-generator overrides, e.g. maze=60,spiral=60")
    ap.add_argument("--oversample", type=float, default=2.5)
    ap.add_argument("--circuit-variants", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default="", help="comma list of: generated,real,circuit,drawn")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    only = set(a.only.split(",")) if a.only else {"generated", "real", "circuit", "drawn"}
    quotas = {s: a.quota for s in GEN_SOURCES}
    for kv in filter(None, a.quotas.split(",")):
        k, v = kv.split("=")
        quotas[k] = int(v)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    import multiprocessing as mp
    pool = mp.get_context("fork").Pool(a.workers)
    built, log = [], []
    t0 = time.time()
    if "generated" in only:
        for s in GEN_SOURCES:
            if quotas[s] <= 0:
                continue
            n = int(quotas[s] * a.oversample)
            seeds = [(s, int(x)) for x in np.random.SeedSequence([a.seed, GEN_SOURCES.index(s)]).generate_state(n)]
            tms = [t for t in pool.map(_gen_one, seeds) if t is not None]
            sel = fps_select(tms, quotas[s], rng)
            for k, t in enumerate(sel):
                t.meta["name"] = f"{s}_{k:04d}"
            built += sel
            print(f"{s:12s} {len(tms)} valid of {n}, kept {len(sel)}  ({time.time() - t0:.0f} s)", flush=True)
    if "real" in only:
        res = pool.map(_real_one, real_folders())
        for t, why in res:
            if t is not None:
                built.append(t)
            else:
                log.append(why)
        print(f"real         {sum(t is not None for t, _ in res)} of {len(res)}  ({time.time() - t0:.0f} s)", flush=True)
    if "circuit" in only:
        shapes = circuit_shapes()
        tasks = [(nm, C, w, int(rng.integers(1 << 30))) for nm, C, w in shapes for _ in range(a.circuit_variants)]
        res = pool.map(_circuit_one, tasks)
        for k, t in enumerate(r for r in res if r is not None):
            t.meta["name"] = f"circuit_{t.meta['orig']}_{k:03d}"
            built.append(t)
        print(f"circuit      {sum(r is not None for r in res)} of {len(tasks)}  ({time.time() - t0:.0f} s)", flush=True)
    if "drawn" in only and DRAWN.is_dir():
        res = [_drawn_one(p) for p in sorted(DRAWN.rglob("*.png"))]
        for t, why in res:
            if t is not None:
                built.append(t)
            else:
                log.append(why)
        print(f"drawn        {sum(t is not None for t, _ in res)} of {len(res)}", flush=True)
    pool.close()

    index_path = out / "index.json"
    index = json.load(open(index_path)) if index_path.is_file() else []
    names = {t.meta["name"] for t in built}
    index = [e for e in index if e["name"] not in names]
    for t in built:
        B.save(t, t.meta["name"], out)
        index.append({"name": t.meta["name"], "path": f"{t.meta['source']}/{t.meta['name']}",
                      "source": t.meta["source"], "orig": t.meta.get("orig"),
                      "native": bool(t.meta.get("native", False)),
                      "single_route": bool(t.meta.get("single_route", True)),
                      "descriptors": t.meta["descriptors"]})
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(index, f, indent=1, default=_json_default)
    with open(out / "build_log.txt", "a", encoding="utf-8") as f:
        f.write("\n".join(filter(None, log)) + "\n")
    print(f"{len(built)} base maps written to {out} ({len(index)} in the index), {time.time() - t0:.0f} s")
    overviews(out, index, {t.meta["source"] for t in built})
    for line in log:
        print("  rejected", line)


if __name__ == "__main__":
    main()
