"""Train the GP opponent model (Zhu et al., arXiv 2204.12533): one SVGP per output, saved as a .pt checkpoint.

<dataset.npz> is a run/build_gp_dataset.py file: a path, or a file name in ExperimentRecordings/gp_datasets/.
Run from the repository root, e.g.:
    python run/train_gp_predictor.py <dataset.npz> --inducing 200 --steps 4000 --out models/gp_pp.pt
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
import numpy as np
sys.path.insert(0, os.getcwd())
import torch
import gpytorch
from utilities.gp_model import GPModel, SVGPModel


def parse_args():
    parser = argparse.ArgumentParser(description='Train GP opponent model', formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dataset', help='dataset file in .npz format from run/build_gp_dataset.py (file name or path)')
    parser.add_argument('--inducing', type=int, default=200, help='number of inducing points per output (default: 200)')
    parser.add_argument('--steps', type=int, default=4000, help='number of training steps (default: 4000)')
    parser.add_argument('--batch', type=int, default=512, help='batch size (default: 512)')
    parser.add_argument('--lr', type=float, default=0.01, help='learning rate (default: 0.01)')
    parser.add_argument('--out', type=str, default=None, help='output .pt (default: models/gp_<controller>_Ts<..>_gpytorch_<date>.pt)')
    parser.add_argument('--seed', type=int, default=0, help='random seed (default: 0)')
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    # Load and normalize the dataset (accepts a path, or a file name inside ExperimentRecordings/gp_datasets)
    datapath = args.dataset if os.path.isfile(args.dataset) \
        else os.path.join(os.getcwd(), "ExperimentRecordings", "gp_datasets", args.dataset)
    data = np.load(datapath)
    meta_data = json.loads(str(data['meta']))
    x_mean, x_std, y_mean, y_std = data['x_mean'], data['x_std'], data['y_mean'], data['y_std']
    X = torch.as_tensor((data['X_train'] - x_mean) / x_std, dtype=torch.float64)
    Y = torch.as_tensor((data['Y_train'] - y_mean) / y_std, dtype=torch.float64)

    n, n_out = Y.shape
    names = [str(t) for t in data['target_names']]
    print(f"Training {n_out} GPs on {n} samples, {X.shape[1]} features, {args.inducing} inducing points "
          f"(controller={meta_data['controller']}, Ts={meta_data['Ts']:.2f}s)")

    # Choose the inducing points as a random subset at first
    Z0 = X[torch.randperm(n)[:args.inducing]]

    # Train a separate GP for each output dimension
    model_states, likelihood_states = [], []
    for i in range(n_out):
        model = SVGPModel(Z0.clone()).to(torch.float64)
        likelihood = gpytorch.likelihoods.GaussianLikelihood().to(torch.float64)
        model.train()
        likelihood.train()
        optimizer = torch.optim.Adam(list(model.parameters()) + list(likelihood.parameters()), lr=args.lr)
        elbo = gpytorch.mlls.VariationalELBO(likelihood, model, num_data=n)
        t0 = time.time()

        for j in range(1, args.steps + 1):
            optimizer.zero_grad()
            index = torch.randperm(n)[:args.batch]
            loss = -elbo(model(X[index]), Y[index, i])
            loss.backward()
            optimizer.step()

            if j % 1000 == 0 or j == args.steps:
                print(f"  [{names[i]}] step {j:5d}  -ELBO/N = {loss.item():8.4f}  ({time.time() - t0:.0f} s)")

        model_states.append(model.state_dict())
        likelihood_states.append(likelihood.state_dict())

    meta = dict(
        created=f"{datetime.now():%Y-%m-%d %H:%M:%S}",
        backend="gpytorch",
        dataset=os.path.abspath(datapath),
        dataset_meta=meta_data,
        controller=meta_data['controller'],
        Ts=meta_data['Ts'],                       # time step of the model in seconds (stride * control time step of the logged data)
        stride=meta_data['stride'],
        V=meta_data['V'],                         # number of look-ahead curvatures in the features
        delta=meta_data['delta'],                 # spacing of the look-ahead points in meters (default: 1.0)
        track_width=meta_data['track_width'],
        kernel='matern32_ard',
        inducing=args.inducing,
        steps=args.steps,
        batch=args.batch,
        lr=args.lr,
        seed=args.seed,
        n_train=int(n),
    )

    out = args.out or os.path.join('models', f"gp_{meta_data['controller']}_Ts{meta_data['Ts']:.2f}_gpytorch_{datetime.now():%Y-%m-%d_%H-%M-%S}.pt")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    torch.save(dict(
        n_inducing=int(Z0.shape[0]),
        n_features=int(X.shape[1]),
        model_states=model_states,
        likelihood_states=likelihood_states,
        x_mean=torch.as_tensor(x_mean, dtype=torch.float64),
        x_std=torch.as_tensor(x_std, dtype=torch.float64),
        y_mean=torch.as_tensor(y_mean, dtype=torch.float64),
        y_std=torch.as_tensor(y_std, dtype=torch.float64),
        feature_names=[str(f) for f in data['feature_names']],
        target_names=names,
        meta=json.dumps(meta)), out)
    print(f"\nSaved GP model to {out}")

    # Reload the model to make sure saving worked and evaluate on validation set
    gp = GPModel(out)
    print("\nMost relevant features per target (smallest length scales; large = ignored):")
    for i, t in enumerate(names):
        order = np.argsort(gp.lengthscale[i])[:4]                   # indices of the 4 most relevant features
        print(f"  {t:8s} " + ", ".join(f"{gp.feature_names[k]} ({gp.lengthscale[i, k]:.2g})" for k in order))

    if len(data['X_val']) > 0:
        mean, var = gp.predict(data['X_val'], include_noise=True)
        err = data['Y_val'] - mean
        rmse = np.sqrt(np.mean(err ** 2, axis=0))
        baseline = np.sqrt(np.mean((data['Y_val'] - y_mean) ** 2, axis=0))
        cov95 = np.mean(np.abs(err) <= 1.96 * np.sqrt(var), axis=0)     # Can the model's uncertainty be trusted? (95% interval)
        print(f"\nValidation ({len(err)} samples, unseen episodes):")
        print(f"  {'target':8s} {'RMSE':>10s} {'baseline':>10s} {'ratio':>6s} {'cov95':>6s}")
        for j, t in enumerate(names):
            print(f"  {t:8s} {rmse[j]:10.5f} {baseline[j]:10.5f} {rmse[j] / baseline[j]:6.2f} {cov95[j]:6.0%}")


if __name__ == "__main__":
    main()