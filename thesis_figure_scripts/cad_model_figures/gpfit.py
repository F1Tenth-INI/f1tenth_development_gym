"""GP hyperparameters by gradient ascent on the marginal likelihood (Adam, exact GP): one length scale per input, signal variance and noise
variance for each output, from length scales 1, signal variance 1, noise variance 0.1. In 10-12 inputs this can end in a poor optimum for some
outputs; several starting points were tried on fewer points and gave a larger error on the test stretch, so the thesis uses this version."""
import math, torch
START = (1.0, 1.0, 0.1)                                    # length scales, signal variance, noise variance
def kf(A, B, ls, sf2):
    a, b = A / ls, B / ls; return sf2 * torch.exp(-0.5 * (a.pow(2).sum(1)[:, None] + b.pow(2).sum(1)[None] - 2 * a @ b.T).clamp_min(0))
def fit(X, Y, steps=300, lr=0.05):
    """X, Y normalized (float64, on the device) -> [(ls, sf2, sn2)] per output"""
    I, out = torch.eye(len(X), dtype=torch.float64, device=X.device), []
    for p in range(Y.shape[1]):
        y = Y[:, p]
        q = [torch.full((X.shape[1],), math.log(START[0]), dtype=torch.float64, device=X.device), *(torch.tensor(math.log(v), dtype=torch.float64, device=X.device) for v in START[1:])]
        q = [v.requires_grad_() for v in q]; opt = torch.optim.Adam(q, lr=lr)
        for _ in range(steps):
            L = torch.linalg.cholesky(kf(X, X, q[0].exp(), q[1].exp()) + (q[2].exp() + 1e-6) * I)
            loss = 0.5 * (y @ torch.cholesky_solve(y[:, None], L)[:, 0]) + torch.log(torch.diagonal(L)).sum()
            opt.zero_grad(); loss.backward(); opt.step()
        out.append((q[0].detach().exp(), q[1].detach().exp(), q[2].detach().exp() + 1e-6))
    return out
