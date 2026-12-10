"""Live plot of the opponent lookup table: observed history, our estimate and its uncertainty.

Drawn in a separate Python process so it never slows the simulation down. The simulation sends a
snapshot every few seconds (``OpponentLivePlot.send``); only the newest one is drawn if the plot is
busy. Every update is saved as a picture (``live_plot_path()``), which the web renderer shows at
``/opponent-plot`` (link in its menu). With a display, a matplotlib window opens as well; closing it
does not stop the picture.

Enable with ``--OPPONENT_LIVE_PLOT True``. Offline:
``python -m utilities.opponent_live_plot TABLE.npz [out.png]`` draws one saved lookup table.
"""
from __future__ import annotations

import os
import pickle
import struct
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

_HEADER = struct.Struct("<Q")


# ---------------------------------------------------------------------------------------------- #
# Snapshot (simulation side)
# ---------------------------------------------------------------------------------------------- #
def snapshot(table, observation=None, status=None, horizon_s=2.0, dt=0.1, max_points=6000) -> dict:
    """Everything the plot needs, as plain numpy arrays (cheap to send to the plot process).

    ``observation``: (xy, velocity) of the opponent's latest sighting, for the prediction.
    """
    log = table.log
    from utilities.opponent_lookup_table import _C

    if len(log) > max_points:  # keep the newest samples in full, thin out older ones
        keep = np.r_[np.linspace(0, len(log) - max_points // 2 - 1, max_points // 2).astype(int),
                     np.arange(len(log) - max_points // 2, len(log))]
        log = log[keep]
    st = table.bin_statistics()
    sp = table.lap_spread()
    measured = (sp["n_d"] >= 2) & (sp["n_dt"] >= 2) & np.isfinite(st["mean_pace"])
    sigma_d = np.full(table.n_bins, np.nan)
    if measured.any():
        var = table._combined_variance(sp["n_d"], sp["ss_d"], sp["var_d"], sp["nu_d"])
        sigma_d[measured] = np.sqrt(var[measured])
    frame = {
        "time": float(table.time),
        "track_length": float(table.track_length),
        "wp_s": table.wp_s.copy(),
        "history": {k: log[:, _C[k]].copy() for k in ("time", "s", "d", "v")},
        "mean_d": st["mean_d"], "sigma_d": sigma_d, "mean_v": st["mean_v"], "std_v": st["std_v"],
        "laps": sp["n_d"], "measured": measured,
        "inflation": float(getattr(table, "inflation", 1.0)),
        "status": dict(status or {}),
        "prediction": None,
    }
    if observation is not None:
        xy, velocity = observation
        pred = table.predict(np.asarray(xy, float), horizon_s, dt, velocity=np.asarray(velocity, float))
        if pred is not None:
            frame["prediction"] = {k: np.asarray(pred[k]) for k in
                                   ("t", "s", "d", "sigma_s", "sigma_d", "region_lo", "region_hi")}
            frame["prediction"]["all_measured"] = bool(pred.get("all_measured", False))
    return frame


def live_plot_path() -> str:
    """Picture the live plot is saved to (Settings.OPPONENT_LIVE_PLOT_FILE, default in the recordings folder)."""
    from utilities.Settings import Settings
    path = getattr(Settings, "OPPONENT_LIVE_PLOT_FILE", None) or os.path.join(
        Settings.RECORDING_FOLDER, "opponent_live_plot.png")
    return os.path.abspath(path)


class OpponentLivePlot:
    """Starts the plot process and sends it snapshots; never blocks the simulation."""

    def __init__(self, png_path: str):
        self._latest, self._event, self._alive = None, threading.Event(), True
        env = dict(os.environ)
        env.setdefault("PYTHONNOUSERSITE", "1")
        try:
            self._proc = subprocess.Popen(
                [sys.executable, "-m", "utilities.opponent_live_plot", "--live", png_path],
                stdin=subprocess.PIPE, cwd=str(Path(__file__).resolve().parents[1]), env=env)
        except OSError as exc:
            print(f"[opponent live plot] could not start: {exc}")
            self._alive = False
            return
        threading.Thread(target=self._writer, daemon=True).start()

    @property
    def alive(self) -> bool:
        return self._alive and self._proc.poll() is None

    def send(self, frame: dict) -> None:
        if self.alive:
            self._latest = frame
            self._event.set()

    def close(self) -> None:
        if self._alive:
            self._alive = False
            self._event.set()

    def _writer(self):
        while True:
            self._event.wait()
            self._event.clear()
            frame, self._latest = self._latest, None
            try:
                if not self._alive:
                    self._proc.stdin.close()
                    return
                if frame is not None:
                    data = pickle.dumps(frame, protocol=pickle.HIGHEST_PROTOCOL)
                    self._proc.stdin.write(_HEADER.pack(len(data)) + data)
                    self._proc.stdin.flush()
            except (BrokenPipeError, OSError, ValueError):  # window closed
                self._alive = False
                return


# ---------------------------------------------------------------------------------------------- #
# Drawing (plot process)
# ---------------------------------------------------------------------------------------------- #
def make_figure(plt):
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), gridspec_kw={"height_ratios": [3, 2, 1.6]})
    fig.subplots_adjust(left=0.08, right=0.98, top=0.92, bottom=0.07, hspace=0.42)
    return fig, axes


def _shade_unmeasured(ax, wp_s, measured, length):
    edges = np.append(wp_s, length)
    start = None
    for i, m in enumerate(np.append(measured, True)):
        if not m and start is None:
            start = edges[i]
        elif m and start is not None:
            ax.axvspan(start, edges[i], color="0.88", lw=0, zorder=0)
            start = None


def draw(fig, axes, frame):
    ax_d, ax_v, ax_u = axes
    for ax in axes:
        ax.clear()
    L, wp_s, h = frame["track_length"], frame["wp_s"], frame["history"]
    age = frame["time"] - h["time"]
    order = np.argsort(-age)  # newest drawn last (on top)
    color = np.clip(age[order] / 120.0, 0.0, 1.0)  # dark = last two minutes, light = older
    pred = frame["prediction"]

    # --- lateral position
    _shade_unmeasured(ax_d, wp_s, frame["measured"], L)
    ax_d.scatter(h["s"][order], h["d"][order], c=color, cmap="Blues_r", vmin=0, vmax=1.4, s=3, lw=0,
                 label="observed (dark = recent)")
    md, sd = frame["mean_d"], frame["sigma_d"]
    ax_d.fill_between(wp_s, md - 2 * sd, md + 2 * sd, color="tab:purple", alpha=0.12, lw=0, label="estimate ±2σ")
    ax_d.fill_between(wp_s, md - sd, md + sd, color="tab:purple", alpha=0.25, lw=0, label="±1σ")
    ax_d.plot(wp_s, md, color="tab:purple", lw=1.2, label="estimated line")
    if pred is not None:
        s = pred["s"] % L
        # the predicted line can lie slightly outside the lateral range (clipped to the track)
        below = np.maximum(pred["d"] - pred["region_lo"], 0.0)
        above = np.maximum(pred["region_hi"] - pred["d"], 0.0)
        ax_d.errorbar(s, pred["d"], xerr=np.maximum(pred["sigma_s"], 0.0), yerr=[below, above],
                      fmt="o", ms=3, color="tab:orange", ecolor="tab:orange", alpha=0.75, elinewidth=0.8,
                      label=f"prediction next {pred['t'][-1]:.1f} s (±1σ / lateral range)")
        ax_d.plot(s[:1], pred["d"][:1], "o", ms=9, mfc="none", mec="tab:red", mew=2, label="opponent now")
    ax_d.set_xlim(0, L)
    ax_d.set_ylabel("lateral offset d [m] (+ left)")
    ax_d.set_title("Lateral position along the track (grey: < 2 laps measured, physical limits apply)", fontsize=9)
    ax_d.legend(loc="upper right", fontsize=7, ncol=3, markerscale=2)
    ax_d.grid(alpha=0.3)

    # --- speed
    _shade_unmeasured(ax_v, wp_s, frame["measured"], L)
    ax_v.scatter(h["s"][order], h["v"][order], c=color, cmap="Blues_r", vmin=0, vmax=1.4, s=3, lw=0)
    mv, sv = frame["mean_v"], np.nan_to_num(frame["std_v"], nan=0.0)
    ax_v.fill_between(wp_s, mv - sv, mv + sv, color="tab:green", alpha=0.25, lw=0, label="±1σ (lap to lap)")
    ax_v.plot(wp_s, mv, color="tab:green", lw=1.2, label="mean speed")
    if pred is not None and len(pred["t"]) > 1:
        dist = np.diff(np.unwrap(pred["s"], period=L))
        speed = dist / np.diff(pred["t"])
        ax_v.plot(pred["s"][1:] % L, speed, "o", ms=3, color="tab:orange", label="predicted speed")
    ax_v.set_xlim(0, L)
    ax_v.set_xlabel("position along the raceline s [m]")
    ax_v.set_ylabel("speed [m/s]")
    ax_v.legend(loc="upper right", fontsize=7, ncol=3)
    ax_v.grid(alpha=0.3)

    # --- uncertainty over the prediction horizon
    if pred is not None:
        ax_u.plot(pred["t"], pred["sigma_s"], color="tab:blue", label="σ along track")
        ax_u.plot(pred["t"], pred["sigma_d"], color="tab:purple", label="σ lateral")
        ax_u.set_yscale("log")
        ax_u.set_ylim(0.01, 20)
        ax_u.set_title("Uncertainty of the current prediction" + (" (all measured)" if pred["all_measured"]
                       else " (partly physical limits)"), fontsize=9)
        ax_u.legend(loc="upper left", fontsize=7)
    else:
        ax_u.text(0.5, 0.5, "opponent not in sight", ha="center", va="center", transform=ax_u.transAxes)
    ax_u.set_xlabel("time ahead [s]")
    ax_u.set_ylabel("σ [m]")
    ax_u.grid(alpha=0.3, which="both")

    laps = frame["laps"]
    stat = frame["status"]
    parts = [f"t = {frame['time']:.0f} s", f"track with ≥ 2 laps: {np.mean(frame['measured']):.0%}",
             f"laps per bin (median): {np.median(laps):.0f}", f"inflation ×{frame['inflation']:.1f}"]
    if "follow" in stat:
        parts.append("FOLLOWING" if stat.get("locked") else "free to overtake")
        parts.append(f"follow weight {stat['follow']:.2f}")
    fig.suptitle("Opponent lookup table — " + " | ".join(parts), fontsize=10)


def _read_frame(stream):
    header = stream.read(_HEADER.size)
    if len(header) < _HEADER.size:
        return None
    (size,) = _HEADER.unpack(header)
    return pickle.loads(stream.read(size))


def _save(fig, png_path):
    """Write the picture to a temporary file first, so readers never see a half-written one."""
    os.makedirs(os.path.dirname(png_path) or ".", exist_ok=True)
    tmp = png_path + ".tmp.png"
    fig.savefig(tmp, dpi=90)
    os.replace(tmp, png_path)


def _live(png_path):
    import queue

    import matplotlib
    window = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    if window:
        try:
            matplotlib.use("TkAgg")
            import matplotlib.pyplot as plt
            fig, axes = make_figure(plt)
            fig.canvas.manager.set_window_title("Opponent lookup table")
        except Exception as exc:
            print(f"[opponent live plot] no window ({exc}); saving the picture only")
            window = False
    if not window:
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = make_figure(plt)
    print(f"[opponent live plot] picture: {png_path} (web renderer: /opponent-plot)", flush=True)
    frames = queue.Queue()

    def reader():
        while True:
            frame = _read_frame(sys.stdin.buffer)
            frames.put(frame)
            if frame is None:
                return

    threading.Thread(target=reader, daemon=True).start()
    if window:
        plt.show(block=False)
    while True:
        if window and not plt.fignum_exists(fig.number):
            window = False  # window closed: keep saving the picture
        item = frames.get() if not window else (frames.get() if not frames.empty() else False)
        if item is False:
            plt.pause(0.2)
            continue
        frame, done = item, item is None
        while not frames.empty():  # only draw the newest snapshot
            newer = frames.get()
            if newer is None:
                done = True
            else:
                frame = newer
        if frame is not None:
            try:
                draw(fig, axes, frame)
                _save(fig, png_path)
            except Exception as exc:  # skip this update, keep the plot running
                print(f"[opponent live plot] update skipped: {exc!r}")
            if window:
                fig.canvas.draw_idle()
                plt.pause(0.05)
        if done:  # simulation ended: a window keeps the last plot until it is closed
            if window:
                plt.show()
            return


def main(argv):
    if argv and argv[0] == "--live":
        _live(argv[1])
        return
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import matplotlib
    if len(argv) > 1:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from utilities.opponent_lookup_table import OpponentLookupTable
    table = OpponentLookupTable.load(argv[0])
    last = table.log[-1]
    from utilities.opponent_lookup_table import _C
    frame = snapshot(table, (last[[_C["x"], _C["y"]]], last[[_C["vx"], _C["vy"]]]))
    fig, axes = make_figure(plt)
    draw(fig, axes, frame)
    if len(argv) > 1:
        fig.savefig(argv[1], dpi=110)
        print(f"saved {argv[1]}")
    else:
        plt.show()


if __name__ == "__main__":
    main(sys.argv[1:])
