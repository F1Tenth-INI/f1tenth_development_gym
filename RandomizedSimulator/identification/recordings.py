"""Physical recordings (AnalyseData/PhysicalData) for the realism study: loading, sessions, time-base check.

A recording's time column is the nominal 40 ms per step, not sensor stamps. In some sessions the wheel speed and the
gyro yaw rate (independent sensors) are both ~11 % below the pose-derived speed and heading rate, which means the
loop ran slower than 40 ms there. `time_scale` estimates real seconds per nominal second from both channels;
`load` can resample a recording onto a true 40 ms grid with it.
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

GYM = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA = os.path.join(GYM, "AnalyseData", "PhysicalData")
DT = 0.04
COLS = ["angular_vel_z", "linear_vel_x", "linear_vel_y", "pose_x", "pose_y", "pose_theta",
        "angular_control_executed", "translational_control_executed"]
SKIP = ("sac_agent", "_filtered")   # SAC run: corrupt speeds (26 m/s); *_filtered: copy of another file


def files():
    out = {}
    for f in sorted(glob.glob(os.path.join(DATA, "**", "*.csv"), recursive=True)):
        if any(s in f for s in SKIP):
            continue
        h = pd.read_csv(f, comment="#", nrows=0).columns
        alias = {"angular_control_executed": "angular_control", "translational_control_executed": "translational_control"}
        if all(c in h or alias.get(c) in h for c in COLS):
            out[f] = os.path.relpath(f, DATA).split(os.sep)[0]          # session = top folder
    return out


def read(f):
    h = pd.read_csv(f, comment="#", nrows=0).columns
    lidar = [c for c in h if c.startswith("LIDAR_")]
    alias = {"angular_control_executed": "angular_control", "translational_control_executed": "translational_control"}
    cols = [c if c in h else alias[c] for c in COLS]
    d = pd.read_csv(f, comment="#", usecols=cols + lidar).rename(columns={v: k for k, v in alias.items()})
    return {"r": d.angular_vel_z.values, "vx": d.linear_vel_x.values, "vy": d.linear_vel_y.values,
            "x": d.pose_x.values, "y": d.pose_y.values, "th": np.unwrap(d.pose_theta.values),
            "steer": d.angular_control_executed.values, "acc": d.translational_control_executed.values,
            "wall": _wall(d[lidar].values) if lidar else np.zeros(len(d), bool)}


def _wall(X):
    """Wall contact (a beam closer than 0.15 m), ignoring beams that see the car itself (close in > 30 % of the rows,
    e.g. the outermost beams on the 2026-11 car, which hit its own body at ~0.2 m)."""
    X = np.nan_to_num(np.asarray(X, float), nan=np.inf)
    self_seen = (X < 0.15).mean(0) > 0.3
    return (X[:, ~self_seen] < 0.15).any(1)


def _gain(meas, ref, max_lag=5):
    """Best lag (samples) and least-squares gain of meas ~ g * ref(t - lag) on moving samples."""
    best = None
    for lag in range(0, max_lag + 1):
        a, b = meas[lag:], ref[:len(ref) - lag]
        ok = np.isfinite(a) & np.isfinite(b) & (np.abs(b) > 0.3)
        g = (a[ok] * b[ok]).sum() / (b[ok] ** 2).sum()
        res = np.mean((a[ok] - g * b[ok]) ** 2)
        if best is None or res < best[2]:
            best = (lag, g, res)
    return best[0], best[1]


def time_scale(rec):
    """Real seconds per nominal 40 ms step, from wheel speed and gyro vs the pose (both should give the same)."""
    x, y, th = rec["x"], rec["y"], rec["th"]
    dx = savgol_filter(x, 9, 2, deriv=1) / DT
    dy = savgol_filter(y, 9, 2, deriv=1) / DT
    speed = np.hypot(dx, dy) * np.sign(rec["vx"])
    dth = savgol_filter(th, 9, 2, deriv=1) / DT
    jump = np.r_[False, np.hypot(np.diff(x), np.diff(y)) > 0.4]       # localisation jumps
    speed[jump], dth[jump] = np.nan, np.nan
    _, gv = _gain(rec["vx"], speed)
    _, gr = _gain(rec["r"], dth)
    return 1.0 / gv, 1.0 / gr     # >1: samples are further apart than 40 ms


def consistency(rec):
    """Plausibility of a recording's pose against its own motion sensors (moving forward samples):
    median |direction of travel - pose_theta| [rad], median pose step / (v_x dt), share of steps whose position
    jump or heading jump (vs gyro) is implausible."""
    x, y, th, vx, r = rec["x"], rec["y"], rec["th"], rec["vx"], rec["r"]
    dx, dy = np.diff(x), np.diff(y)
    mv = vx[1:] > 1.0
    if mv.sum() < 50:
        return {"heading_err": np.nan, "step_ratio": np.nan, "bad_steps": 1.0, "ok": False}
    travel = np.arctan2(dy, dx)
    herr = np.abs(np.angle(np.exp(1j * (travel - th[1:]))))[mv]
    step = np.hypot(dx, dy)[mv] / (vx[1:][mv] * DT)
    bad = (np.abs(np.hypot(dx, dy) - np.abs(vx[1:]) * DT) > 0.15) | (np.abs(np.diff(th) - r[1:] * DT) > 0.2)
    out = {"heading_err": float(np.median(herr)), "step_ratio": float(np.median(step)), "bad_steps": float(bad.mean())}
    out["ok"] = bool(out["heading_err"] < 0.35 and 0.7 < out["step_ratio"] < 1.4 and out["bad_steps"] < 0.05)
    return out


def resample(rec, scale):
    """Recording on a true 40 ms grid when each nominal step lasted scale * 40 ms (commands held)."""
    n = len(rec["vx"])
    t = np.arange(n) * DT * scale
    tn = np.arange(0.0, t[-1], DT)
    out = {k: np.interp(tn, t, rec[k]) for k in ("r", "vx", "vy", "x", "y", "th")}
    idx = np.clip(np.searchsorted(t, tn, side="right") - 1, 0, n - 1)
    for k in ("steer", "acc", "wall"):
        out[k] = rec[k][idx]
    return out


if __name__ == "__main__":
    for f, sess in files().items():
        rec = read(f)
        sv, sr = time_scale(rec)
        print(f"{sess:26s} {os.path.basename(f)[:40]:40s} n={len(rec['vx']):5d}  time scale from v_x {sv:.3f}  "
              f"from yaw rate {sr:.3f}")
