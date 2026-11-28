"""Export a GPyTorch GP checkpoint (.pt) to the closed form (.npz) read by utilities/closed_gp_model.py.

Run from the repository root, e.g.:
    python run/compute_gp_closed_form.py --pt_path models/gp_pp_Ts0.12.pt --npz_path models/gp_pp_Ts0.12.npz
"""
import numpy as np
import torch
import argparse
import json
import os
import sys

sys.path.insert(0, os.getcwd())

from utilities.gp_model import GPModel


def load_parameters(path):
    gp = GPModel(path)
    outputs = []

    with torch.no_grad():
        for model, likelihood in zip(gp.models, gp.likelihoods):
            strategy = model.variational_strategy
            q = strategy.variational_distribution       # whitened q(v) = N(m, S)
            outputs.append(dict(
                Z=strategy.inducing_points.double().numpy(),
                m=q.mean.double().numpy(),
                S=q.covariance_matrix.double().numpy(),
                lengthscale=model.covar_module.base_kernel.lengthscale.double().reshape(-1).numpy(),
                outputscale=float(model.covar_module.outputscale),
                noise=float(likelihood.noise.reshape(-1)[0]),
                jitter=float(getattr(strategy, "jitter_val", None) or 1e-6),   # jitter GPyTorch adds to K_ZZ
            ))
    common = dict(x_mean=gp.x_mean, x_std=gp.x_std, y_mean=gp.y_mean, y_std=gp.y_std,
                  feature_names=list(gp.feature_names), target_names=list(gp.target_names), meta=gp.meta)
    return outputs, common


def matern32(X1, X2, lengthscale, outputscale):
    """Matern 3/2 ARD kernel, identical to GPyTorch's ScaleKernel(MaternKernel(nu=1.5)) and ClosedGPModel.kernel."""
    d = (X1[:, None, :] - X2[None, :, :]) / lengthscale
    r = np.sqrt(np.sum(d ** 2, axis=-1))
    return outputscale * (1.0 + np.sqrt(3.0) * r) * np.exp(-np.sqrt(3.0) * r)


def export_output(p):
    """Closed form of one output (p = one dict from load_parameters):
    alpha = L^-T m and B = L^-T (I - S) L^-1, with L = chol(K_ZZ + jitter I)."""
    M = len(p["Z"])
    K = matern32(p["Z"], p["Z"], p["lengthscale"], p["outputscale"]) + p["jitter"] * np.eye(M)
    L = np.linalg.cholesky(K)
    Linv = np.linalg.solve(L, np.eye(M))
    return dict(alpha=Linv.T @ p["m"], B=Linv.T @ (np.eye(M) - p["S"]) @ Linv)


def export(pt_path, npz_path):
    outputs, common = load_parameters(pt_path)
    closed = [export_output(p) for p in outputs]
    np.savez_compressed(
        npz_path,
        Z=np.stack([p["Z"] for p in outputs]),                         # (outputs, M, d)
        lengthscale=np.stack([p["lengthscale"] for p in outputs]),     # (outputs, d)
        outputscale=np.array([p["outputscale"] for p in outputs]),     # (outputs,)
        noise=np.array([p["noise"] for p in outputs]),                 # (outputs,)
        alpha=np.stack([c["alpha"] for c in closed]),                  # (outputs, M)
        B=np.stack([c["B"] for c in closed]),                          # (outputs, M, M)
        x_mean=common["x_mean"], x_std=common["x_std"], y_mean=common["y_mean"], y_std=common["y_std"],
        feature_names=np.array(common["feature_names"]), target_names=np.array(common["target_names"]),
        meta=json.dumps(dict(common["meta"], exported_from=os.path.abspath(pt_path))))


def main(pt_path, npz_path):

    export(pt_path, npz_path)

    print(f"Closed form stored at: \n {npz_path}")

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument('--pt_path', type=str, required=True, help="Path of the gpytorch model relative to project root.")
    parser.add_argument('--npz_path', type=str, required=True, help="Destination path of the computed closed form relative to the project root.")

    args = parser.parse_args()

    main(pt_path=args.pt_path, npz_path=args.npz_path)
