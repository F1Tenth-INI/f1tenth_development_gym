"""Proof of concept: how fast does a GP trained on one opponent (e.g. pure pursuit) adapt to another (e.g. RPGD)?

The new opponent's trajectories (--stream) are replayed in time order. Every --eval-every seconds of stream data,
each method is updated on the newest --cap transitions and evaluated on held-out data (--test): one-step RMSE and
NLL (normalised units) at every checkpoint, rollout ADE/FDE [m] (GP mean, H control steps) every --rollout-every
seconds. Writes one CSV row per method and checkpoint. Assumes one map and one opponent.

Methods (one GP per output, in the base model's normalised units):
    base     pretrained model without updates
    A        continued ELBO training of the base SVGP on the buffer
    B        online variational conditioning (Maddox et al. 2021, GPyTorch get_fantasy_model), base hyperparameters
    C        base model + exact GP fitted to the residuals y - mu_base(x)
    scratch  exact GP fitted to the buffer alone
    oracle   optional (--oracle): GP trained offline on the new opponent

Run from the repository root, e.g.:
    python run/adapt_gp_online.py --base-model models/gp_pp_Ts0.12.pt \\
        --stream "ExperimentRecordings/gp_trajectories/rpgd_stream/*.npz" \\
        --test "ExperimentRecordings/gp_trajectories/rpgd_test/*.npz" \\
        --oracle models/gp_rpgd_oracle_Ts0.12.pt --out ExperimentRecordings/adaptation/pp_to_rpgd.csv
"""
import argparse
import copy
import csv
import glob
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.getcwd())  # repository root

import torch
import gpytorch

from utilities.gp_dataset import Raceline, load_trajectory, pairs_from_trajectory
from utilities.gp_model import GPModel
from utilities.gp_opponent_predictor import GPOpponentPredictor
from utilities.state_utilities import POSE_X_IDX, POSE_Y_IDX

DTYPE = torch.float64
H = 40  # rollout horizon in control steps (planner horizon)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-model", required=True, help="pretrained GP (.pt), e.g. trained on pp")
    p.add_argument("--stream", required=True, help="glob of the new opponent's trajectory files (replayed in name order)")
    p.add_argument("--test", required=True, help="glob of held-out trajectory files of the new opponent")
    p.add_argument("--oracle", default=None, help="optional GP (.pt) trained offline on the new opponent")
    p.add_argument("--methods", nargs="+", default=["A", "B", "C", "scratch"], choices=["A", "B", "C", "scratch"])
    p.add_argument("--eval-every", type=float, default=5.0, help="checkpoint spacing [s of stream data]")
    p.add_argument("--rollout-every", type=float, default=30.0, help="rollout evaluation spacing [s]")
    p.add_argument("--max-seconds", type=float, default=None, help="stop after this much stream data")
    p.add_argument("--cap", type=int, default=1000, help="buffer size (newest transitions)")
    p.add_argument("--a-steps", type=int, default=100, help="method A: Adam steps per checkpoint")
    p.add_argument("--exact-steps", type=int, default=50, help="methods C/scratch: hyperparameter steps per checkpoint")
    p.add_argument("--rollout-starts", type=int, default=100, help="number of test start points for rollouts")
    p.add_argument("--out", default=os.path.join("ExperimentRecordings", "adaptation", "adaptation.csv"))
    return p.parse_args()


# ---------------------------------------------------------------- data
def transitions(files, raceline, meta, every):
    """(X, Y, t) of all files in replay order; t = time at which a transition has been observed.
    every: keep only pairs starting at every n-th step (n = stride gives non-overlapping pairs)."""
    X, Y, T, offset = [], [], [], 0
    for path in files:
        traj = load_trajectory(path)
        assert traj["meta"]["map"] == raceline.map_name, f"{path}: different map"
        assert abs(traj["meta"]["dt"] * meta["stride"] - meta["Ts"]) < 1e-9, f"{path}: time step does not match the model"
        p = pairs_from_trajectory(traj, raceline, stride=meta["stride"], V=meta["V"], delta=meta["delta"],
                                  include_width=meta["track_width"])
        if p is not None:
            keep = p["k"] % every == 0
            X.append(p["X"][keep])
            Y.append(p["Y"][keep])
            T.append((offset + p["k"][keep] + meta["stride"]) * traj["meta"]["dt"])
        offset += len(traj["step"])
    X, Y, T = (np.concatenate(a) for a in (X, Y, T))
    order = np.argsort(T, kind="stable")
    return X[order], Y[order], T[order]


def rollout_starts(files, n, rng):
    """(ego window, opponent window) pairs of H+1 states: one episode, consecutive steps, no collision."""
    starts = []
    for path in files:
        traj = load_trajectory(path)
        ep, step, states = traj["episode"], traj["step"], traj["states"]
        hits = np.concatenate([[0], np.cumsum(traj["collision"].any(axis=1))])
        for k in range(0, len(ep) - H, 10):
            if ep[k] == ep[k + H] and step[k + H] - step[k] == H and step[k] >= 3 and hits[k + H + 1] == hits[k]:
                starts.append((states[k:k + H + 1, 0], states[k:k + H + 1, 1]))
    idx = rng.choice(len(starts), min(n, len(starts)), replace=False)
    return [starts[i] for i in idx]


# ---------------------------------------------------------------- models
class ExactGP(gpytorch.models.ExactGP):
    """Exact GP, Matern 3/2 with ARD, zero mean (residual model of C, and scratch)."""

    def __init__(self, x, y):
        super().__init__(x, y, gpytorch.likelihoods.GaussianLikelihood())
        self.mean_module = gpytorch.means.ZeroMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.MaternKernel(nu=1.5, ard_num_dims=x.size(-1)))

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))


def fit_exact(prev, x, y, steps):
    """Exact GP on (x, y); hyperparameters warm-started from the previous checkpoint's model."""
    model = ExactGP(x, y).to(DTYPE)
    if prev is not None:
        model.load_state_dict(prev.state_dict())       # hyperparameters only; the data are not in the state dict
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(model.likelihood, model)
    for _ in range(steps):
        optimizer.zero_grad()
        loss = -mll(model(x), y)
        loss.backward()
        optimizer.step()
    model.eval()
    return model


def train_svgp(model, likelihood, x, y, steps, num_data):
    """Method A: continue the variational training of a copy of the base SVGP."""
    model.train()
    likelihood.train()
    optimizer = torch.optim.Adam(list(model.parameters()) + list(likelihood.parameters()), lr=0.01)
    elbo = gpytorch.mlls.VariationalELBO(likelihood, model, num_data=num_data)
    for _ in range(steps):
        idx = torch.randperm(len(y))[:256]
        optimizer.zero_grad()
        loss = -elbo(model(x[idx]), y[idx])
        loss.backward()
        optimizer.step()
    model.eval()
    likelihood.eval()


def gp_output(model, likelihood):
    """One output as a function: normalised inputs -> (mean, latent variance, noise variance)."""
    def f(Xn):
        q = model(Xn)
        return q.mean, q.variance, likelihood.noise
    return f


def residual_output(base_model, residual_model):
    """C: f_new = f_base + g. Means and variances add (independent); the noise is the residual GP's."""
    def f(Xn):
        qb, qr = base_model(Xn), residual_model(Xn)
        return qb.mean + qr.mean, qb.variance + qr.variance, residual_model.likelihood.noise
    return f


class AdaptedModel:
    """meta + predict(): the interface of utilities.gp_model.GPModel that GPOpponentPredictor uses."""

    def __init__(self, base, outputs):
        self.meta, self.outputs = base.meta, outputs
        self.x_mean, self.x_std, self.y_mean, self.y_std = base.x_mean, base.x_std, base.y_mean, base.y_std

    def predict(self, X, include_noise=False):
        Xn = torch.as_tensor((np.atleast_2d(X) - self.x_mean) / self.x_std, dtype=DTYPE)
        with torch.no_grad():
            res = [f(Xn) for f in self.outputs]
        mean = np.stack([m.numpy() for m, _, _ in res], axis=1)
        var = np.stack([(v + s if include_noise else v).numpy() for _, v, s in res], axis=1)
        return mean * self.y_std + self.y_mean, np.maximum(var, 1e-12) * self.y_std ** 2


# ---------------------------------------------------------------- main
def main():
    args = parse_args()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    stream_files, test_files = sorted(glob.glob(args.stream)), sorted(glob.glob(args.test))
    assert stream_files and test_files, "no stream or test files found"
    assert not set(stream_files) & set(test_files), "stream and test files overlap"
    meta0 = load_trajectory(stream_files[0])["meta"]
    raceline = Raceline(meta0["map"], bool(meta0.get("reverse_direction", False)))

    base = GPModel(args.base_model)
    oracle = GPModel(args.oracle) if args.oracle else None
    predictor = GPOpponentPredictor(horizon_steps=H, model_path=args.base_model, mode="mean", dt=meta0["dt"],
                                    map_name=meta0["map"], reverse=bool(meta0.get("reverse_direction", False)))
    torch.set_num_threads(os.cpu_count())    # GPModel limits torch to 1 thread (meant for the simulator)

    SX, SY, ST = transitions(stream_files, raceline, base.meta, every=base.meta["stride"])
    TX, TY, _ = transitions(test_files, raceline, base.meta, every=1)
    sub = rng.choice(len(TX), min(1000, len(TX)), replace=False)
    TX, TY = TX[sub], TY[sub]
    starts = rollout_starts(test_files, args.rollout_starts, rng)
    t_end = ST[-1] if args.max_seconds is None else min(ST[-1], args.max_seconds)
    print(f"stream: {len(SX)} transitions over {ST[-1]:.0f} s (using {t_end:.0f} s) | "
          f"test: {len(TX)} transitions, {len(starts)} rollout starts")

    def evaluate(model, with_rollout):
        mean, var = model.predict(TX, include_noise=True)
        z, v = (TY - mean) / base.y_std, var / base.y_std ** 2          # normalised units
        rmse = float(np.mean(np.sqrt(np.mean(z ** 2, axis=0))))         # mean over the outputs
        nll = float(np.mean(0.5 * np.log(2 * np.pi * v) + z ** 2 / (2 * v)))
        if not with_rollout:
            return rmse, nll, "", ""
        predictor.model = model                                         # Algorithm 1 unchanged, GP swapped
        E = []
        for ego, opp in starts:
            p = predictor.predict(opp[0], ego_state=ego[0])[:, [POSE_X_IDX, POSE_Y_IDX]]
            E.append(np.linalg.norm(p - opp[:, [POSE_X_IDX, POSE_Y_IDX]], axis=1))
        E = np.array(E)
        return rmse, nll, float(E[:, 1:].mean()), float(E[:, -1].mean())

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as fh, gpytorch.settings.max_cholesky_size(100000):
        # max_cholesky_size: exact GPs above 800 points would otherwise switch to approximate solves
        writer = csv.writer(fh)
        writer.writerow(["method", "t", "n_buffer", "update_s", "rmse_norm", "nll_norm", "ade", "fde"])

        def record(method, t, n, update_s, model, with_rollout):
            row = [method, t, n, round(update_s, 2), *evaluate(model, with_rollout)]
            writer.writerow(row)
            fh.flush()
            print("  " + "  ".join(f"{x:.3f}" if isinstance(x, float) else str(x) for x in row))

        record("base", 0.0, 0, 0.0, base, True)
        if oracle is not None:
            record("oracle", 0.0, 0, 0.0, oracle, True)

        n_out = len(base.models)
        a_models, a_liks = copy.deepcopy(base.models), copy.deepcopy(base.likelihoods)
        b_models = copy.deepcopy(base.models)
        for m, lik in zip(b_models, base.likelihoods):
            m.likelihood = copy.deepcopy(lik)                           # get_fantasy_model needs it in the model
        c_prev, s_prev = [None] * n_out, [None] * n_out
        roll_every = max(1, round(args.rollout_every / args.eval_every))
        n_ckpt = int(t_end // args.eval_every)

        for c in range(1, n_ckpt + 1):
            t = c * args.eval_every
            n_seen = int(np.searchsorted(ST, t, side="right"))
            if n_seen < 20:
                continue
            buf = slice(max(0, n_seen - args.cap), n_seen)
            Xb = torch.as_tensor((SX[buf] - base.x_mean) / base.x_std, dtype=DTYPE)
            Yb = torch.as_tensor((SY[buf] - base.y_mean) / base.y_std, dtype=DTYPE)
            with_rollout = c % roll_every == 0 or c == n_ckpt

            for method in args.methods:
                t0 = time.time()
                outputs = []
                for j in range(n_out):
                    if method == "A":
                        train_svgp(a_models[j], a_liks[j], Xb, Yb[:, j], args.a_steps,
                                   num_data=max(len(Yb), base.meta["n_train"]))
                        outputs.append(gp_output(a_models[j], a_liks[j]))
                    elif method == "B":
                        with torch.no_grad():
                            cond = b_models[j].variational_strategy.get_fantasy_model(inputs=Xb, targets=Yb[:, j])
                        cond.eval()
                        outputs.append(gp_output(cond, cond.likelihood))
                    elif method == "C":
                        with torch.no_grad():
                            residual = Yb[:, j] - base.models[j](Xb).mean
                        c_prev[j] = fit_exact(c_prev[j], Xb, residual, args.exact_steps)
                        outputs.append(residual_output(base.models[j], c_prev[j]))
                    else:  # scratch
                        s_prev[j] = fit_exact(s_prev[j], Xb, Yb[:, j], args.exact_steps)
                        outputs.append(gp_output(s_prev[j], s_prev[j].likelihood))
                record(method, t, len(Yb), time.time() - t0, AdaptedModel(base, outputs), with_rollout)

    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
