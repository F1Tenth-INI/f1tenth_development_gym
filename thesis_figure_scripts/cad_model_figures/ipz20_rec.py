"""The 2026-01-16 IPZ20 session (RPGD driving, 15 recordings, 16.9 min) as one recording in time order.

Files are joined; the first rows of every file are marked as `wall` so that no window (pre-roll + horizon) spans a
file boundary (fit_real.windows skips windows with wall contact). `t_min` is the driving time in minutes at each
row, counted over the files in order; `file` the file index. The test lap is chosen after minute 10.
"""
import glob
import os
import sys

import numpy as np

GYM = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(GYM, "RandomizedSimulator", "identification"))
os.environ.setdefault("FIT_CAR", "yokomo1_sysid_car_parameters.yml")
import fit_real as F  # noqa: E402
import fit_real3 as F3  # noqa: E402
import recordings as RC  # noqa: E402

DIR = os.path.join(GYM, "AnalyseData/PhysicalData/2026_01_16")
ORDER = ["IPZ20_rpgd_slow.csv", "IPZ20_rpgd_mid.csv"] + sorted(os.path.basename(f) for f in glob.glob(os.path.join(DIR, "2026-01-16_*.csv")))
MARGIN = F.PRE + 8 + F.H + 2
STOP_MARGIN = 25          # 1 s before an end-of-run stop command


def load():
    parts, files, scales = [], [], []
    for k, name in enumerate(ORDER):
        r, sv, _ = F3.prepare(RC.read(os.path.join(DIR, name)))
        r = {key: np.asarray(v).copy() for key, v in r.items()}
        r["wall"] = r["wall"].astype(bool)
        r["wall"][:MARGIN] = True
        parts.append(r)
        files.append(np.full(len(r["vx"]), k))
        scales.append(sv)
    rec = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    rec["file"] = np.concatenate(files)
    rec["t_min"] = np.arange(len(rec["vx"])) * 0.04 / 60.0
    # end-of-run stops (broken data at the top of the track): five runs end with the
    # stop command (acceleration -5, steering 0), three of them after a spin-out (yaw rate up to 4.7 rad/s, the car
    # slides backwards), followed by ~20 s of standstill. Marked as `wall` (no window touches them) from 1 s before
    # the stop command (the spin-out starts ~0.5 s before it) to the end of the file.
    stop = (rec["acc"] <= -4.99) & (np.abs(rec["steer"]) < 1e-6)
    global STOP_ROWS
    STOP_ROWS = np.flatnonzero(np.diff(np.r_[0, stop.astype(int)]) == 1)
    for i in STOP_ROWS:
        end = np.flatnonzero(rec["file"] == rec["file"][i])[-1]
        rec["wall"][max(0, i - STOP_MARGIN):end + 1] = True
    return rec, scales


if __name__ == "__main__":
    rec, scales = load()
    print(len(rec["vx"]), "rows,", round(rec["t_min"][-1], 2), "min; time scales", np.round(scales, 3))


def windows(rec, stride=3, blocks=(0, 1, 2, 3), t_offset=0.0):
    """fit_real.windows with the same output, but memory-light: the measurement and target arrays are stacked once
    and copied per window (fit_real.windows slices a freshly stacked full-length array per window, so every window
    keeps a whole copy of the recording alive: ~25 GB on this 25k-row session)."""
    M, PRE, H, BLOCK = F.M, F.PRE, F.H, F.BLOCK
    n = len(rec["vx"])
    jump = np.r_[False, np.hypot(np.diff(rec["x"]), np.diff(rec["y"])) > np.abs(rec["vx"][1:]) * 0.04 + 0.15]
    jump = jump | np.r_[False, np.abs(np.diff(rec["th"]) - rec["r"][1:] * 0.04) > 0.2]
    S = np.stack([rec["r"], rec["vx"], rec["th"], rec["x"], rec["y"]], 1)
    W = {k: [] for k in ("car0", "buf", "u", "meas", "tgt", "t")}
    lf, lr = 0.13, 0.12
    for i in range(PRE + 8, n - H - 1, stride):
        if (i // BLOCK) % 4 not in blocks:
            continue
        sl = slice(i - PRE - 8, i + H + 1)
        if np.any(np.abs(rec["steer"][sl]) > 0.45) or np.any(rec["wall"][sl]) or np.any(jump[sl]):
            continue
        if np.abs(rec["vx"][i - PRE:i + H]).max() < 0.5:
            continue
        j = i - PRE
        d0 = rec["steer"][j - 1]
        car0 = [rec["r"][j], rec["vx"][j], rec["vx"][j] * np.tan(d0) * lr / (lf + lr), rec["th"][j],
                np.cos(rec["th"][j]), np.sin(rec["th"][j]), rec["x"][j], rec["y"][j], 0.0, d0]
        k = j - 1 - np.arange(M.DELAY_SLOTS) // F.SUB
        buf = np.stack([rec["steer"][np.maximum(k, 0)], rec["acc"][np.maximum(k, 0)]], 1)
        u = np.stack([rec["steer"][j:i + H], rec["acc"][j:i + H]], 1)
        W["car0"].append(car0), W["buf"].append(buf), W["u"].append(u), W["meas"].append(S[j + 1:i + 1].copy())
        W["tgt"].append(S[i + 1:i + H + 1].copy()), W["t"].append(t_offset + i * 0.04)
    return {k: np.asarray(v, np.float32) for k, v in W.items()}


def check_windows():
    """Same output as fit_real.windows (on the IPZ53 recording, small enough for the original)."""
    rec53, _, _ = F3.prepare(RC.read([f for f, s in RC.files().items() if s == "2026_11_16_IPZ53"][0]))
    a, b = F.windows(rec53, stride=1), windows(rec53, stride=1)
    return all(np.array_equal(a[k], b[k]) for k in a)
