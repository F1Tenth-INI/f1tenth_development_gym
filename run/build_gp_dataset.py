"""Build GP training sets (Zhu et al., arXiv 2204.12533, Sec. III-B) from run/collect_gp_data.py trajectories.

Writes one .npz per opponent controller: train/val/test splits made by episode (neighbouring samples are nearly
identical, so a random split would leak), unnormalised X/Y and the train-set normalisation statistics.

Run from the repository root, e.g.:
    python run/build_gp_dataset.py traj_*.npz --stride 3 --V 5 --delta 1.0 --max-train 5000
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np

sys.path.insert(0, os.getcwd())  # repository root

from utilities.gp_dataset import Raceline, feature_names, load_trajectory, pairs_from_trajectory, target_names


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", help="trajectory .npz files (globs allowed)")
    p.add_argument("--stride", type=int, default=1,
                   help="prediction step in control steps: Ts = stride * dt (paper: Ts = 0.1 s)")
    p.add_argument("--V", type=int, default=5, help="number of look-ahead curvatures")
    p.add_argument("--delta", type=float, default=1.0, help="spacing of the look-ahead curvatures [m]")
    p.add_argument("--track-width", action="store_true", help="add d_left/d_right at the opponent as features")
    p.add_argument("--skip-start", type=int, default=3, help="drop the first N control steps of every episode")
    p.add_argument("--subsample", type=int, default=1,
                   help="keep every n-th pair (consecutive pairs are almost identical)")
    p.add_argument("--max-train", type=int, default=5000, help="random subset size of the training split (paper: 5000)")
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.15)
    p.add_argument("--controller", default=None, help="only build the dataset for this opponent controller")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=os.path.join("ExperimentRecordings", "gp_datasets"))
    return p.parse_args()


def main():
    args = parse_args()
    files = sorted({f for pattern in args.files for f in glob.glob(pattern)})
    if not files:
        sys.exit("No trajectory files found.")
    rng = np.random.default_rng(args.seed)
    dt_values = set()
    racelines = {}
    per_controller = defaultdict(lambda: defaultdict(list))   # controller -> field -> list of arrays

    for file_idx, path in enumerate(files):
        traj = load_trajectory(path)
        meta = traj["meta"]
        dt_values.add(meta["dt"])
        key = (meta["map"], bool(meta.get("reverse_direction", False)))
        if key not in racelines:
            racelines[key] = Raceline(*key)
        pairs = pairs_from_trajectory(traj, racelines[key], stride=args.stride, V=args.V, delta=args.delta,
                                      skip_start=args.skip_start, include_width=args.track_width)
        if pairs is None:
            print(f"{os.path.basename(path)}: no valid pairs")
            continue
        controllers = meta["agent_controllers"]
        for j in np.unique(pairs["opponent"]):
            name = controllers[j]
            if args.controller and name != args.controller:
                continue
            sel = np.flatnonzero(pairs["opponent"] == j)[:: args.subsample]
            d = per_controller[name]
            d["X"].append(pairs["X"][sel])
            d["Y"].append(pairs["Y"][sel])
            d["unit"].append(np.stack([np.full(len(sel), file_idx), pairs["episode"][sel]], axis=1))
            d["map"].append(np.full(len(sel), meta["map"]))
            d["files"].append(os.path.basename(path))
        print(f"{os.path.basename(path)}: {len(pairs['X'])} pairs "
              f"(map {meta['map']}, opponents {sorted(set(controllers[1:]))})")

    if len(dt_values) != 1:
        sys.exit(f"Trajectory files use different control time steps {dt_values}; build them separately.")
    Ts = args.stride * dt_values.pop()
    os.makedirs(args.out, exist_ok=True)
    fnames, tnames = feature_names(args.V, args.track_width), target_names()

    for controller, d in per_controller.items():
        X, Y = np.concatenate(d["X"]), np.concatenate(d["Y"])
        units = np.concatenate(d["unit"])
        maps = np.concatenate(d["map"])

        # ---- split by episode (file, episode) ----
        unique_units = np.unique(units, axis=0)
        order = rng.permutation(len(unique_units))
        n_test = int(round(args.test_frac * len(unique_units)))
        n_val = int(round(args.val_frac * len(unique_units)))
        split_of = {}
        for rank, u in enumerate(order):
            split_of[tuple(unique_units[u])] = "test" if rank < n_test else ("val" if rank < n_test + n_val else "train")
        split = np.array([split_of[tuple(u)] for u in units])
        episodes_per_split = Counter(split_of.values())

        out = {}
        for name in ("train", "val", "test"):
            idx = np.flatnonzero(split == name)
            if name == "train" and args.max_train and len(idx) > args.max_train:
                idx = np.sort(rng.choice(idx, size=args.max_train, replace=False))
            out[f"X_{name}"], out[f"Y_{name}"] = X[idx], Y[idx]
            out[f"unit_{name}"], out[f"map_{name}"] = units[idx], maps[idx]

        if len(out["X_train"]) == 0:
            print(f"[{controller}] no training samples - skipped")
            continue
        x_mean, x_std = out["X_train"].mean(0), out["X_train"].std(0)
        y_mean, y_std = out["Y_train"].mean(0), out["Y_train"].std(0)
        x_std[x_std < 1e-12] = 1.0
        y_std[y_std < 1e-12] = 1.0

        meta = dict(
            created=f"{datetime.now():%Y-%m-%d %H:%M:%S}",
            controller=controller, Ts=Ts, stride=args.stride, V=args.V, delta=args.delta,
            track_width=args.track_width, skip_start=args.skip_start, subsample=args.subsample,
            max_train=args.max_train, seed=args.seed, reference_line="raceline",
            source_files=sorted(set(d["files"])),
            n_episodes={s: episodes_per_split[s] for s in ("train", "val", "test")},
            note="X/Y are unnormalised; normalise with x_mean/x_std, y_mean/y_std (train statistics).",
        )
        path = os.path.join(args.out, f"gp_dataset_{controller}_Ts{Ts:.2f}_{datetime.now():%Y-%m-%d_%H-%M-%S}.npz")
        np.savez_compressed(path, **out, feature_names=np.array(fnames), target_names=np.array(tnames),
                            x_mean=x_mean, x_std=x_std, y_mean=y_mean, y_std=y_std, meta=json.dumps(meta))

        ds = out["X_train"][:, 0]
        print(f"[{controller}] Ts={Ts:.2f}s  train/val/test = "
              f"{len(out['X_train'])}/{len(out['X_val'])}/{len(out['X_test'])} samples "
              f"({meta['n_episodes']['train']}/{meta['n_episodes']['val']}/{meta['n_episodes']['test']} episodes)")
        print(f"    ds coverage (train): |ds|<2 m: {np.mean(np.abs(ds) < 2):.0%}, "
              f"|ds|<5 m: {np.mean(np.abs(ds) < 5):.0%}, ego ahead: {np.mean(ds > 0):.0%}")
        print(f"    saved to {path}")


if __name__ == "__main__":
    main()
