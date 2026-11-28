"""One-step SVGP model of the opponent (GPyTorch; Hensman et al., arXiv 1411.2005).

Based on https://docs.gpytorch.ai/en/v1.12/examples/04_Variational_and_Approximate_GPs/SVGP_Regression_CUDA.html
"""

import json

import numpy as np
import torch
import gpytorch

class SVGPModel(gpytorch.models.ApproximateGP):
    def __init__(self, inducing_points):
        variational_distribution = gpytorch.variational.CholeskyVariationalDistribution(inducing_points.size(0))
        variational_strategy = gpytorch.variational.VariationalStrategy(self, inducing_points, variational_distribution, learn_inducing_locations=True)
        super().__init__(variational_strategy)
        
        self.mean_module = gpytorch.means.ZeroMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.MaternKernel(nu=1.5, ard_num_dims=inducing_points.size(1)))
        

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)


class GPModel:

    """The six per-output SVGPs of a run/train_gp_predictor.py checkpoint, combined for inference.

    predict() takes unnormalised features (N, n_features) and returns mean and variance (N, 6) in physical units.
    Side effect: __init__ sets torch's global thread count to num_threads.
    """
    def __init__(self, path, num_threads=1):

        torch.set_num_threads(num_threads)
        checkpoint = torch.load(path, map_location=torch.device('cpu'), weights_only=True)
        self.meta = json.loads(checkpoint['meta'])
        self.feature_names, self.target_names = checkpoint['feature_names'], checkpoint['target_names']
        self.x_mean, self.x_std = checkpoint['x_mean'].numpy(), checkpoint['x_std'].numpy()
        self.y_mean, self.y_std = checkpoint['y_mean'].numpy(), checkpoint['y_std'].numpy()

        # Load and combine the six trained GP models
        self.models, self.likelihoods = [], []

        for model_state, likelihood_state in zip(checkpoint['model_states'], checkpoint['likelihood_states']):
            model = SVGPModel(torch.zeros(checkpoint['n_inducing'], checkpoint['n_features'], dtype=torch.float64)).to(torch.float64)
            likelihood = gpytorch.likelihoods.GaussianLikelihood().to(torch.float64)
            model.load_state_dict(model_state)
            likelihood.load_state_dict(likelihood_state)
            model.eval()
            likelihood.eval()
            self.models.append(model)
            self.likelihoods.append(likelihood)

        self.lengthscale = np.stack([m.covar_module.base_kernel.lengthscale.detach().reshape(-1).numpy()
                                     for m in self.models])

    def predict(self, X, include_noise=False):

        Xn = torch.as_tensor((np.atleast_2d(X) - self.x_mean) / self.x_std, dtype=torch.float64)
        means, variances = [], []
        with torch.no_grad():
            for model, likelihood in zip(self.models, self.likelihoods):
                prior = model(Xn)
                var = prior.variance + likelihood.noise if include_noise else prior.variance
                means.append(prior.mean.numpy())
                variances.append(var.numpy())

            mean = np.stack(means, axis=-1)
            var = np.maximum(np.stack(variances, axis=-1), 1e-12)

            # return prediction back into physical units
            return mean * self.y_std + self.y_mean, var * (self.y_std ** 2)