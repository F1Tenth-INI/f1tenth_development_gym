import numpy as np, glob
def at(d, T):
    k = T / 0.04; a = int(k); f = k - a; b = min(a + 1, 50); return np.hypot(*(((1 - f) * (d["pos"][:, a] - d["true"][:, a]) + f * (d["pos"][:, b] - d["true"][:, b])).T))
for n in ("pac", "gp", "mlp_off_s*", "cad_set"):
    R = np.array([[at(d, T).mean() for T in (.5, 1, 2)] + [np.median(at(d, 2.)), np.percentile(at(d, 2.), 95)] for d in map(np.load, sorted(glob.glob(f"predictions/{n}.npz")))]); print(f"{n:7s} mean .5 1 2 s, median 2 s, 95 % 2 s", R.mean(0).round(3), "range", R.min(0).round(3), R.max(0).round(3), len(R))
