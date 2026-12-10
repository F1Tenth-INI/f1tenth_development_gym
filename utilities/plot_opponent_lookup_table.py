"""Plot an opponent lookup table saved by ``OpponentLookupTable.save``.

Usage:
    python utilities/plot_opponent_lookup_table.py ExperimentRecordings/<run>_opponent_lut.npz [--show]

Writes ``<run>_opponent_lut.png`` next to the input file.
"""

import argparse
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utilities.opponent_lookup_table import OpponentLookupTable, _C, _wrap  # noqa: E402

BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def band(ax, x, m, s, color, label=True):
    ax.fill_between(x, m - 2 * s, m + 2 * s, color=color, alpha=0.18, lw=0, label="±2σ over laps" if label else None)
    ax.fill_between(x, m - s, m + s, color=color, alpha=0.32, lw=0, label="±1σ over laps" if label else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--horizon", type=float, default=2.0)
    args = ap.parse_args()

    T = OpponentLookupTable.load(args.npz)
    log = T.log
    c = {k: log[:, i] for k, i in _C.items()}
    L, wp_s, wp_xy = T.track_length, T.wp_s, T.wp_xy
    st = T.bin_statistics()
    P = T.passes()
    rel = T.reliability()
    seen = st["n_passes"] > 0
    normal = np.stack([-T.wp_tangent[:, 1], T.wp_tangent[:, 0]], axis=1)
    print("evaluating predictions ...")
    E = T.evaluate(horizon_s=args.horizon)

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(14, 25), constrained_layout=True)
    gs = fig.add_gridspec(6, 2, height_ratios=[1.6, 0.9, 0.9, 0.9, 0.9, 0.9])
    ax_map = fig.add_subplot(gs[0, :])
    ax_d = fig.add_subplot(gs[1, :])
    ax_v = fig.add_subplot(gs[2, :], sharex=ax_d)
    ax_p = fig.add_subplot(gs[3, :], sharex=ax_d)
    ax_n, ax_m = fig.add_subplot(gs[4, 0]), fig.add_subplot(gs[4, 1])
    ax_h, ax_l = fig.add_subplot(gs[5, 0]), fig.add_subplot(gs[5, 1])

    # --- Map with table + example predictions ------------------------------
    closed = np.vstack([wp_xy, wp_xy[:1]])
    ax_map.plot(closed[:, 0], closed[:, 1], color=INK2, lw=0.8, alpha=0.6, label="ego raceline")
    ax_map.scatter(c["x"], c["y"], s=2, color=BLUE, alpha=0.06, lw=0, label="LiDAR detections (all laps)")
    md, sd = np.nan_to_num(st["mean_d"]), np.nan_to_num(st["std_d"])
    mxy = wp_xy + normal * md[:, None]
    ok = st["n_passes"] >= 2
    idx = np.where(ok)[0]
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if len(idx) else []
    for k, a in ((2, 0.2), (1, 0.35)):
        first = True
        for r in runs:
            if len(r) < 2:
                continue
            poly = np.vstack([(mxy - normal * (k * sd)[:, None])[r], (mxy + normal * (k * sd)[:, None])[r][::-1]])
            ax_map.fill(poly[:, 0], poly[:, 1], color=ORANGE, alpha=a, lw=0, label=f"±{k}σ lateral" if first else None)
            first = False
    m = np.where(seen, 1.0, np.nan)
    ax_map.plot(mxy[:, 0] * m, mxy[:, 1] * m, color=ORANGE, lw=1.4, label="table mean position")
    # example predictions late in the run (table is mature)
    if E is not None and len(E["t0"]):
        gt = np.asarray(T._gt_log)
        late = np.where(E["t0"] > 0.6 * E["t0"].max())[0]
        picks = late[np.linspace(0, len(late) - 1, min(4, len(late))).astype(int)] if len(late) else []
        for j, q in enumerate(picks):
            t0 = E["t0"][q]
            row = log[np.argmin(np.abs(c["time"] - t0))]
            pred = T.predict(row[[_C["x"], _C["y"]]], args.horizon, until=t0, velocity=row[[_C["vx"], _C["vy"]]])
            sel = (gt[:, 0] >= t0) & (gt[:, 0] <= t0 + args.horizon)
            gxy = gt[sel, 1:].reshape(sel.sum(), -1, 3)[:, :, :2]
            k = int(np.argmin(np.linalg.norm(gxy[0] - row[[_C["x"], _C["y"]]], axis=1)))
            ax_map.plot(gxy[:, k, 0], gxy[:, k, 1], color=INK, lw=2.2, alpha=0.8,
                        label=f"true opponent future ({args.horizon:.1f} s)" if j == 0 else None)
            ax_map.plot(pred["xy"][:, 0], pred["xy"][:, 1], color=VIOLET, lw=1.6,
                        label="table prediction, ±1σ along-track" if j == 0 else None)
            tk = np.arange(0, len(pred["t"]), int(round(0.5 / (pred["t"][1] - pred["t"][0]))))
            for i in tk[1:]:
                lo = T.sd_to_xy(pred["s"][i:i+1] - pred["sigma_s"][i], pred["d"][i:i+1])
                hi = T.sd_to_xy(pred["s"][i:i+1] + pred["sigma_s"][i], pred["d"][i:i+1])
                ax_map.plot([lo[0, 0], hi[0, 0]], [lo[0, 1], hi[0, 1]], color=VIOLET, lw=5, alpha=0.45,
                            solid_capstyle="butt")
            ax_map.scatter(pred["xy"][tk, 0], pred["xy"][tk, 1], s=14, color=VIOLET, zorder=5)
            ax_map.scatter(gxy[tk.clip(max=len(gxy) - 1), k, 0], gxy[tk.clip(max=len(gxy) - 1), k, 1],
                           s=14, color=INK, zorder=5)
    ax_map.set_aspect("equal")
    ax_map.set_title("Opponent lookup table on the map, with example predictions (dots every 0.5 s)")
    ax_map.legend(loc="center", fontsize=8, frameon=False, markerscale=3)
    ax_map.set_xlabel("x [m]"); ax_map.set_ylabel("y [m]")

    # --- d(s), v(s), pace(s) ----------------------------------------------
    ps = wp_s[P["bin"]]
    for ax, pv, mean, std, gtv, lab in (
        (ax_d, P["d"], st["mean_d"], st["std_d"], c["gt_d"], "lateral offset d [m] (+left)"),
        (ax_v, P["v"], st["mean_v"], st["std_v"], c["gt_v"], "speed v [m/s]"),
        (ax_p, P["pace"], st["mean_pace"], st["std_pace"], None, "pace dt/ds [s/m]  (from timestamps)"),
    ):
        mm = np.where(seen, mean, np.nan)
        band(ax, wp_s, mm, std, ORANGE, label=ax is ax_d)
        if gtv is not None:
            ax.scatter(c["gt_s"], gtv, s=1.5, color=INK2, alpha=0.2, lw=0,
                       label="ground truth (sim)" if ax is ax_d else None)
        ax.scatter(ps, pv, s=6, c=P["pass"], cmap="Blues", vmin=-3, alpha=0.8, lw=0,
                   label="per-lap table entry (darker = later lap)" if ax is ax_d else None)
        ax.plot(wp_s, mm, color=ORANGE, lw=1.4, label="table mean" if ax is ax_d else None)
        ax.set_ylabel(lab)
        ax.grid(color=GRID, lw=0.6)
        ax.set_xlim(0, L)
    ax_d.set_title("Observed opponent state along the track, all laps")
    ax_d.legend(loc="upper right", fontsize=7, frameon=False, ncol=3, markerscale=3)
    pr = np.nanpercentile(P["pace"], [1, 99]) if np.isfinite(P["pace"]).any() else (0, 1)
    ax_p.set_ylim(max(0, pr[0] * 0.8), pr[1] * 1.2)
    ax_p.set_xlabel("arc length s along ego raceline [m]")

    # --- coverage ---------------------------------------------------------
    ax_n.bar(wp_s, st["n_passes"], width=np.median(T.bin_len), color=BLUE, lw=0)
    ax_n.set_xlim(0, L)
    ax_n.set_xlabel("s [m]"); ax_n.set_ylabel("laps observed per bin")
    ax_n.set_title("Table coverage (rows per bin)")
    ax_n.grid(color=GRID, lw=0.6, axis="y")

    # --- LiDAR measurement error -------------------------------------------
    g = np.isfinite(c["gt_x"])
    if g.any():
        e_s = _wrap(c["s"][g] - c["gt_s"][g], L)
        e_d = c["d"][g] - c["gt_d"][g]
        e_v = c["v"][g] - c["gt_v"][g]
        bins = np.linspace(-0.6, 0.6, 61)
        ax_m.hist(np.clip(e_s, -0.6, 0.6), bins=bins, color=BLUE, alpha=0.75,
                  label=f"along-track μ={e_s.mean():+.2f} σ={e_s.std():.2f} m")
        ax_m.hist(np.clip(e_d, -0.6, 0.6), bins=bins, color=AQUA, alpha=0.75,
                  label=f"lateral     μ={e_d.mean():+.2f} σ={e_d.std():.2f} m")
        ax_m.set_xlabel("LiDAR estimate − ground truth [m]"); ax_m.set_ylabel("samples")
        ax_m.set_title(f"LiDAR measurement error (speed μ={e_v.mean():+.2f}, σ={e_v.std():.2f} m/s)")
        ax_m.legend(frameon=False, loc="upper left", prop={"family": "monospace", "size": 7})
        ax_m.grid(color=GRID, lw=0.6, axis="y")

    # --- prediction error vs horizon ----------------------------------------
    if E is not None:
        t = E["t"]
        mature = E["laps"] >= 3
        sel = mature if mature.sum() >= 10 else np.ones(len(E["t0"]), bool)
        for arr, col, lab in ((E["e_xy"][sel], VIOLET, "lookup table"),
                              (E["e_cv"][sel], INK2, "constant velocity")):
            q25, q50, q75 = np.percentile(arr, [25, 50, 75], axis=0)
            ax_h.fill_between(t, q25, q75, color=col, alpha=0.2, lw=0)
            ax_h.plot(t, q50, color=col, lw=2, label=f"{lab} (median, IQR)")
        sig = np.median(np.hypot(E["sig_s"][sel], E["sig_d"][sel]), axis=0)
        ax_h.plot(t, sig, color=VIOLET, lw=1.2, ls="--", label="table predicted 1σ (median)")
        ax_h.set_ylim(0, max(1.0, 1.3 * np.percentile(E["e_xy"][sel], 75, axis=0).max()))
        ax_h.set_xlabel("prediction horizon [s]"); ax_h.set_ylabel("position error [m]")
        ax_h.set_title(f"Prediction error vs ground truth ({sel.sum()} predictions, table ≥3 laps"
                       f"{'' if sel is mature else ' not reached; all shown'})")
        ax_h.legend(frameon=False, fontsize=7, loc="upper left")
        ax_h.grid(color=GRID, lw=0.6)

        k15 = int(round(min(1.5, t[-1]) / (t[1] - t[0])))
        ax_l.scatter(E["laps"], E["e_xy"][:, k15], s=8, color=VIOLET, alpha=0.5, lw=0)
        laps_u = np.unique(E["laps"])
        ax_l.plot(laps_u, [np.median(E["e_xy"][E["laps"] == u, k15]) for u in laps_u],
                  color=INK, lw=1.5, marker="o", ms=4, label="median")
        ax_l.set_xlabel("laps of timing data in table (max per bin) at prediction time")
        ax_l.set_ylabel(f"error at {t[k15]:.1f} s [m]")
        ax_l.set_title("Does the table improve with more laps?")
        ax_l.set_yscale("log")
        ax_l.legend(frameon=False, fontsize=7)
        ax_l.grid(color=GRID, lw=0.6)

    fig.suptitle(
        f"Opponent lookup table — {len(log)} timestamped detections over {T.time:.0f} s, "
        f"max {int(st['n_passes'].max())} laps/bin, {100 * rel['bins_observed_frac']:.0f}% of track seen, "
        f"{100 * rel['bins_multi_pass_frac']:.0f}% with ≥2 laps\n"
        f"Reliability over laps: median σ_d = {100 * rel['median_std_d']:.1f} cm, "
        f"median σ_v = {rel['median_std_v']:.2f} m/s, median σ_pace = {100 * rel['median_rel_std_pace']:.1f} %, "
        f"opponent lap time {rel['lap_time_pace']:.1f} ± {rel['lap_time_pace_std']:.1f} s (pace integral)"
        + (f", {rel['lap_time_measured_mean']:.1f} ± {rel['lap_time_measured_std']:.1f} s (measured)"
           if np.isfinite(rel['lap_time_measured_std']) else ""),
        fontsize=11, color=INK,
    )
    out = os.path.splitext(args.npz)[0] + ".png"
    fig.savefig(out, dpi=120)
    print("saved", out)
    if E is not None:
        for h in (0.5, 1.0, 1.5, 2.0):
            k = int(round(h / (E["t"][1] - E["t"][0])))
            if k < len(E["t"]):
                print(f"h={h:.1f}s  table median err {np.median(E['e_xy'][:, k]):.3f} m   "
                      f"CV median err {np.median(E['e_cv'][:, k]):.3f} m   "
                      f"pred sigma {np.median(np.hypot(E['sig_s'][:, k], E['sig_d'][:, k])):.3f} m")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
