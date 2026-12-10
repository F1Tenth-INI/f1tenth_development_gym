"""Compare races: gap to opponent over time, overtaking-lock phases (from the run log), overtakes, collisions.
usage: python utilities/plot_opponent_race_comparison.py out.png LABEL RECORDING_BASE RUN_LOG [LABEL RECORDING_BASE RUN_LOG ...]
  RECORDING_BASE = ExperimentRecordings/<run>_ (the .csv and _opponent_lut.npz must exist); RUN_LOG = captured stdout of run.py"""
import re, sys
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utilities.opponent_lookup_table import OpponentLookupTable

INK, INK2, GRID, VIOLET, ORANGE = "#0b0b0b", "#52514e", "#e4e3df", "#6250d6", "#eb6834"

def completed_passes(gap, L, clear=1.5):
    """Indices where ego completes a pass: from >= ``clear`` m behind to >= ``clear`` m ahead of the
    opponent (gap = unwrapped distance to it, passes happen at multiples of L). Side-by-side
    driving does not count; passing again only counts after falling fully behind again."""
    out, lap = [], None  # lap: ego is fully behind the opponent, between lap*L and (lap+1)*L
    for i, g in enumerate(gap):
        k = int(np.floor(g / L))
        if not clear <= g - k * L <= L - clear:
            continue  # side by side
        if lap is not None and k < lap:
            out.append(i)
        lap = k
    return np.array(out, dtype=int)

def align_ground_truth(ego_xy, gt):
    """Ground-truth rows that belong to the rows of the recording.

    Every env reset adds one extra row to the ground-truth log (the reset itself), so it runs ahead
    of the recording by the number of resets so far."""
    n_resets = np.cumsum(np.r_[False, np.hypot(*np.diff(ego_xy, axis=0).T) > 0.8])
    index = np.arange(len(ego_xy)) + n_resets
    valid = index < len(gt)
    return gt[index[valid]], valid


def analyse(base):
    T = OpponentLookupTable.load(base + "_opponent_lut.npz")
    df = pd.read_csv(base + ".csv", comment="#"); L = T.track_length
    gt, valid = align_ground_truth(df[["pose_x", "pose_y"]].values, np.asarray(T._gt_log))
    n = len(gt)
    ex, ey = df["pose_x"].values[valid], df["pose_y"].values[valid]
    se = np.array([T.project(np.array(p))[1] for p in zip(ex, ey)])
    so = np.array([T.project(p)[1] for p in gt[:n, 1:3]])
    t = gt[:n, 0]
    jump = np.r_[False, (np.hypot(np.diff(ex), np.diff(ey)) > 0.8) | (np.hypot(np.diff(gt[:n, 1]), np.diff(gt[:n, 2])) > 0.8)]
    epoch = np.cumsum(jump); gap = np.zeros(n); overt = []
    for e in np.unique(epoch):
        m = np.flatnonzero(epoch == e)
        g = np.unwrap(so[m], period=L) - np.unwrap(se[m], period=L)
        g -= np.round(g[0] / L) * L if abs(g[0]) > L / 2 else 0.0
        gap[m] = g
        overt += list(t[m][completed_passes(g, L)])
    dist = np.hypot(ex - gt[:n, 1], ey - gt[:n, 2])
    # one reset = consecutive jump steps; collision = cars within 0.7 m right before it
    resets, crashes, kinds = [], [], []
    for j in np.flatnonzero(jump):
        if resets and t[j] - resets[-1] < 1.0:
            continue
        resets.append(t[j])
        i = max(0, j - 3)
        if dist[i] < 0.7:
            ds = (so[i] - se[i] + L / 2) % L - L / 2
            crashes.append(t[j]); kinds.append("rear" if ds > 0.2 else ("hit" if ds < -0.2 else "side"))
    resets = np.array(resets)
    return dict(L=L, t=t, gap=gap, overt=np.array(overt), resets=resets, crashes=np.array(crashes),
                kinds=kinds, lap=T.reliability())

def lock_intervals(logfile, t_end):
    ev = [(float(m.group(1)), m.group(2) in ("LOCKED", "FOLLOWING")) for m in
          re.finditer(r"\[opponent LUT\] t=([\d.]+)s (?:overtaking )?(LOCKED|ALLOWED|FOLLOWING|FREE)", open(logfile).read())]
    out, start = [], None
    for t, locked in ev:
        if locked and start is None: start = t
        if not locked and start is not None: out.append((start, t)); start = None
    if start is not None: out.append((start, t_end))
    return out

def main():
    out = sys.argv[1]; runs = [sys.argv[i:i + 3] for i in range(2, len(sys.argv), 3)]
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(len(runs), 1, figsize=(14, 3.6 * len(runs)), sharex=True, constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, (label, base, log) in zip(axes, runs):
        r = analyse(base)
        locks = lock_intervals(log, r["t"][-1])
        for j, (a, b) in enumerate(locks):
            ax.axvspan(a, b, color=ORANGE, alpha=0.15, lw=0, label="following (not enough room / locked)" if j == 0 else None)
        g = np.mod(r["gap"] + 5, r["L"]) - 5  # distance to the opponent ahead, wrapped to [-5, L-5) m
        g = np.where(np.r_[False, np.abs(np.diff(g)) > 20], np.nan, g)
        ax.plot(r["t"], g, color=VIOLET, lw=1.2, label="opponent ahead of ego by [m along track]")
        for j, x in enumerate(r["overt"]):
            ax.axvline(x, color=INK, lw=1.0, ls=":", label="overtake" if j == 0 else None)
        for j, x in enumerate(r["crashes"]):
            ax.axvline(x, color="#d03b3b", lw=1.6, label="collision → reset" if j == 0 else None)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_ylim(-5, 92); ax.set_ylabel("gap [m]"); ax.grid(color=GRID, lw=0.6)
        k = r["kinds"]
        ax.set_title(f"{label}: {len(r['overt'])} overtakes, {len(r['crashes'])} collisions "
                     f"(ego rear-ends opp {k.count('rear')}, opp hits ego {k.count('hit')}, side {k.count('side')}), "
                     f"{len(r['resets']) - len(r['crashes'])} other resets in {r['t'][-1]:.0f} s", color=INK, fontsize=9)
        ax.legend(loc="upper right", fontsize=7, frameon=False, ncol=4)
        print(f"{label}: overtakes {len(r['overt'])}, collisions {len(r['crashes'])} "
              f"(rear {k.count('rear')}, hit {k.count('hit')}, side {k.count('side')}), "
              f"other resets {len(r['resets']) - len(r['crashes'])}, first unlock {locks[0][1] if locks else None}")
    axes[-1].set_xlabel("time [s]")
    fig.savefig(out, dpi=120); print("saved", out)


if __name__ == "__main__":
    main()
