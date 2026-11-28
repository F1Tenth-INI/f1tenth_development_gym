"""Compare opponent predictors offline on run/collect_gp_data.py trajectories (use runs not used for training).

From every --every-th valid start step (full horizon in one episode, no collision), each predictor predicts the
opponent's next --horizon control steps. Errors are positions in the map frame [m]:
    ADE = mean error over the horizon, FDE = error at the end, e@t = error after t seconds,
    cov95 = share of true positions inside the 95% ellipse of the samples (sampling GPs only).

Predictors: static (stands still), cv (constant speed along the raceline), pp (exact pure-pursuit model, only
meaningful for pp opponents), gp-mean (rollout of the GP mean), gp-sample (Algorithm 1, latent variance),
gp-sample-noise (latent + observation-noise variance).

Run from the repository root, e.g.:
    python run/evaluate_opponent_predictors.py traj_RCA1_pp_<test>.npz --model models/gp_pp_....npz
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.getcwd())  # repository root


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+")
    p.add_argument("--model", required=True, help="GP model from run/train_gp_predictor.py")
    p.add_argument("--horizon", type=int, default=40, help="prediction horizon in control steps")
    p.add_argument("--every", type=int, default=10, help="evaluate every n-th step")
    p.add_argument("--samples", type=int, default=10, help="M for the sampling GP")
    p.add_argument("--ego", choices=["cv", "true"], default="cv",
                   help="ego information for the GP: constant velocity (realistic) or the true future (oracle plan)")
    p.add_argument("--predictors", nargs="+", default=["static", "cv", "pp", "gp-mean", "gp-sample", "gp-sample-noise"])
    p.add_argument("--max-starts", type=int, default=400, help="cap on evaluated start points per file")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    from utilities.Settings import Settings
    from utilities.state_utilities import POSE_X_IDX, POSE_Y_IDX
    from utilities.gp_dataset import Raceline
    from utilities.gp_opponent_predictor import GPOpponentPredictor

    files = sorted({f for pat in args.files for f in glob.glob(pat)})
    H, dt = args.horizon, None
    rng = np.random.default_rng(args.seed)
    errors = {name: [] for name in args.predictors}          # list of (H+1,) position errors
    inside = {name: [] for name in args.predictors}
    timing = {name: [] for name in args.predictors}
    gp_variants = {
        "gp-mean": dict(mode="mean"),
        "gp-sample": dict(mode="sample", num_samples=args.samples, seed=args.seed),
        "gp-sample-noise": dict(mode="sample", num_samples=args.samples, include_noise=True, seed=args.seed),
    }

    for path in files:
        data = np.load(path)
        meta = json.loads(str(data["meta"]))
        info = json.loads(str(data["episode_info"]))
        dt = meta["dt"]
        states, ep, step, coll, controls = (data["states"], data["episode"], data["step"],
                                            data["collision"], data["controls"])
        T, n_agents = states.shape[:2]
        Settings.MAP_NAME = meta["map"]
        Settings.recalculate_paths()
        Settings.REVERSE_DIRECTION = bool(meta.get("reverse_direction", False))
        raceline = Raceline(meta["map"], Settings.REVERSE_DIRECTION)

        predictors = {name: GPOpponentPredictor(horizon_steps=H, model_path=args.model, dt=dt, map_name=meta["map"], **kw)
                      for name, kw in gp_variants.items() if name in args.predictors}
        if "pp" in args.predictors:
            from utilities.pp_predictor import PurePursuitPredictor
            from utilities.waypoint_utils import WaypointUtils
            wu = WaypointUtils(waypoint_file_name=meta["map"] + "_wp", map_path=Settings.MAP_PATH,
                               map_name=meta["map"], speed_scaling_file_name=meta["map"] + "_speed_scaling.csv")
            predictors["pp"] = PurePursuitPredictor(wu, horizon_steps=H)

        # valid start points: whole window in one episode, consecutive, no collision of anyone involved
        ks = np.arange(1, T - H - 1)
        same = (ep[ks + H + 1] == ep[ks - 1]) & (step[ks + H + 1] - step[ks - 1] == H + 2) & (step[ks] >= 3)
        csum = np.vstack([np.zeros((1, n_agents)), np.cumsum(coll, axis=0)])
        clean = (csum[ks + H + 1] - csum[ks]).sum(1) == 0
        ks = ks[same & clean][:: args.every]
        if len(ks) > args.max_starts:
            ks = np.sort(rng.choice(ks, args.max_starts, replace=False))
        print(f"{os.path.basename(path)}: {len(ks)} start points x {n_agents - 1} opponent(s)")

        for k in ks:
            ego_now = states[k, 0]
            ego_plan = states[k:k + H + 1, 0] if args.ego == "true" else None
            for j in range(1, n_agents):
                truth = states[k:k + H + 1, j][:, [POSE_X_IDX, POSE_Y_IDX]]
                opp = states[k, j]
                c = raceline.curvilinear_states(opp)
                for name in args.predictors:
                    t0 = time.perf_counter()
                    cov = None
                    if name == "static":
                        pred = np.repeat(opp[None, [POSE_X_IDX, POSE_Y_IDX]], H + 1, axis=0)
                    elif name == "cv":
                        s = c[0] + c[3] * np.cos(c[2]) * np.arange(H + 1) * dt
                        x, y = raceline.to_global(s, np.full(H + 1, c[1]))
                        pred = np.stack([x, y], 1)
                    elif name == "pp":
                        factors = info[ep[k]]["opponent_vel_factors"]
                        vf = factors[j - 1] if factors and factors[j - 1] is not None else Settings.OPPONENTS_VEL_FACTOR
                        pending = [controls[k, j], controls[k + 1, j]]   # issued at k-1 and k, not yet executed
                        pred = predictors["pp"].predict(opp, pending_controls=pending, vel_factor=vf)[:, [POSE_X_IDX, POSE_Y_IDX]]
                    elif name in gp_variants:
                        pr = predictors[name]
                        pred = pr.predict(opp, ego_state=ego_now, ego_plan=ego_plan)[:, [POSE_X_IDX, POSE_Y_IDX]]
                        cov = pr.last_cov_xy if name != "gp-mean" else None
                    else:
                        continue
                    timing[name].append(time.perf_counter() - t0)
                    err = np.linalg.norm(pred - truth, axis=1)
                    errors[name].append(err)
                    if cov is not None:
                        d = truth[1:] - pred[1:]
                        c2 = cov[1:] + 1e-9 * np.eye(2)
                        maha = np.einsum("hi,hij,hj->h", d, np.linalg.inv(c2), d)
                        inside[name].append(maha <= 5.991)       # chi2(2) 95% quantile

    if dt is None:
        sys.exit("No data.")
    horizons = [h for h in (5, 10, 20, 30, 40) if h <= H]
    header = f"{'predictor':16s} {'ADE':>7s} {'FDE':>7s} " + " ".join(f"{'e@' + format(h * dt, '.1f') + 's':>8s}" for h in horizons) \
             + f" {'cov95':>6s} {'ms/call':>8s} {'n':>6s}"
    print(f"\nPosition errors [m] over {H} steps ({H * dt:.2f} s), ego info for GP: {args.ego}\n{header}")
    for name in args.predictors:
        if not errors[name]:
            continue
        E = np.array(errors[name])
        cov = f"{np.mean(inside[name]):6.0%}" if inside[name] else f"{'-':>6s}"
        print(f"{name:16s} {E[:, 1:].mean():7.3f} {E[:, -1].mean():7.3f} "
              + " ".join(f"{E[:, h].mean():8.3f}" for h in horizons)
              + f" {cov} {1000 * np.mean(timing[name]):8.2f} {len(E):6d}")


if __name__ == "__main__":
    main()
