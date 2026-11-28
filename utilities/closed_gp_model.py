"""Fast numpy GP inference from the closed form (a, B) written by run/compute_gp_closed_form.py.

Per output: mean = k(x, Z) a and variance = sigma_f^2 - k(x, Z) B k(Z, x), with the Matern 3/2 ARD kernel k,
inducing points Z and signal variance sigma_f^2. Same interface as GPModel (meta, predict).
"""

import json
import numpy as np

SQRT3 = np.sqrt(3.0)

class ClosedGPModel:

    def __init__(self, path):
        data = np.load(path)
        self.Z = data["Z"]                                          # shape (m, M, d), inducing inputs (normalised)
        self.lengthscale  = data["lengthscale"]                     # shape (m, d)
        self.outputscale = data["outputscale"]                      # (m, ) signal variance sigma_f^2
        self.noise = data["noise"]                                  # (m, ) optional noise sigma_n^2
        self.alpha = data["alpha"]                                  # (m, M) "a" described above
        self.B = data["B"]                                          # (m, M, M) "B" described above
        self.x_mean, self.x_std = data["x_mean"], data["x_std"]
        self.y_mean, self.y_std = data["y_mean"], data["y_std"]     
        self.meta = json.loads(str(data["meta"]))
        self.Z_scaled = self.Z/self.lengthscale[:, None, :]        # (m, M, d)
        self.Z_sq = np.sum(self.Z_scaled**2, axis=-1)              # (m, M)

    def kernel(self, Xn):
        Xs = Xn[None, :, :] / self.lengthscale[:, None, :]
        sq = np.sum(Xs**2, axis=-1)[:, :, None] + self.Z_sq[:, None, :] - 2.0*np.matmul(Xs, self.Z_scaled.transpose(0, 2, 1))
        r = np.sqrt(np.maximum(sq, 0.0))
        return self.outputscale[:, None, None]*(1.0 + SQRT3 * r) * np.exp(-SQRT3*r)

    def predict(self, x, include_noise=False):
        """Mean and variance (N, n_outputs) in physical units for unnormalised features x (N, d)."""

        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        Xn = (x- self.x_mean) / self.x_std
        K = self.kernel(Xn)
        mean = np.matmul(K, self.alpha[:, :, None])[..., 0].T
        var = self.outputscale[None, :] - np.sum(np.matmul(K, self.B)*K, axis=-1).T

        if include_noise:
            var += self.noise[None, :]

        var = np.maximum(var, 1e-12)

        return mean * self.y_std + self.y_mean, var*self.y_std**2
