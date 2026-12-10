"""Score SAC training runs by sample efficiency: laps vs actor timesteps (from learning_metrics.csv)."""
import ast
import sys

import numpy as np
import pandas as pd

BUCKETS = [(0, 25e3), (25e3, 50e3), (50e3, 75e3), (75e3, 100e3), (100e3, 125e3), (125e3, 150e3), (150e3, 1e9)]


def laps_of(path):
    df = pd.read_csv(path)
    laps = []
    for _, r in df.iterrows():
        lt = r.get("lap_times")
        if isinstance(lt, str):
            for t in ast.literal_eval(lt):
                laps.append((r.total_timesteps, float(t)))
    return df, np.array(laps).reshape(-1, 2)


def score(name, path):
    df, laps = laps_of(path)
    total = int(df.total_timesteps.iloc[-1])
    first = f"{int(laps[0, 0] / 1e3)}k" if len(laps) else "never"
    cells = []
    for lo, hi in BUCKETS:
        if lo >= total:
            break
        m = (laps[:, 0] >= lo) & (laps[:, 0] < hi) if len(laps) else np.zeros(0, bool)
        cells.append(f"{m.sum():3d}x {np.median(laps[m, 1]):5.2f}" if m.any() else "   -     ")
    print(f"{name:28s} steps={total // 1000:4d}k UDT={df.UDT.iloc[-1]:.2f} first_lap={first:6s} | " + " | ".join(cells))


if __name__ == "__main__":
    print(f"{'run':28s} {'':30s} | laps x median lap time per 25k-step bucket")
    for arg in sys.argv[1:]:
        name, path = arg.split("=", 1) if "=" in arg else (arg.split("/")[-2], arg)
        try:
            score(name, path)
        except Exception as e:
            print(f"{name:28s} error: {e}")
