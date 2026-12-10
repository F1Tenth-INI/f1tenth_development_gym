"""Baseline opponent model: a lap-indexed, timestamped lookup table built from ego LiDAR tracks.

Idea (deliberately simple, used as a baseline for the learned / model-based
opponent predictors):

* The track is discretised into bins along the ego raceline (one bin per
  raceline waypoint, i.e. by arc length ``s``).
* Whenever the ego's :class:`~utilities.opponent_tracker.OpponentTracker` has a
  confirmed opponent track, its position is projected onto the raceline and a
  **timestamped** sample ``(t, s, d, v, x, y)`` is written into the table.
* A bin that has not been observed for ``new_pass_gap_s`` seconds starts a new
  *pass* (= the opponent driving through that bin once, i.e. one lap). So every
  lap the opponent is seen adds one row per bin -> the table grows with laps.
* Samples are also grouped into *segments* (uninterrupted LiDAR contact). Inside a
  segment the timestamps give the opponent's **pace** ``dt/ds`` [s/m] (local
  secant of interpolated t(s) over ``pace_window_m``), stored per bin and lap.
* Reliability = spread over laps: per-bin std of lateral offset ``d``, speed
  ``v`` and pace, plus the spread of the opponent's lap time.
* Prediction (:meth:`predict`): integrate the mean pace forward from the
  opponent's current ``s`` -> ``s(t)``; lateral offset from the table, blended
  from the currently observed offset. Uncertainty from the pace / d variances.

No opponent identity is needed. Only the most-established track is used each
step, so this is a single-opponent baseline (``NUMBER_OF_OPPONENTS = 1``).
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from utilities.waypoint_utils import (
    WP_D_LEFT_IDX, WP_D_RIGHT_IDX, WP_S_IDX, WP_VX_IDX, WP_X_IDX, WP_Y_IDX,
)

# One row per accepted LiDAR sample. gt_* is simulator ground truth, logged only
# for offline evaluation; the table never uses it.
LOG_COLUMNS = (
    "time", "epoch", "bin", "pass", "seg", "s", "d", "v", "vx", "vy", "x", "y",
    "gt_x", "gt_y", "gt_s", "gt_d", "gt_v", "ego_x", "ego_y",
)
_C = {k: i for i, k in enumerate(LOG_COLUMNS)}

# Student-t factor: 1-sigma (68 %) interval when sigma itself is estimated from NU comparisons
_T_NU = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 9.0, 20.0, 100.0])
_T_C = np.array([1.84, 1.32, 1.20, 1.14, 1.11, 1.06, 1.026, 1.005])


def _small_sample_factor(nu):
    nu = np.maximum(nu, 1e-6)
    return np.where(nu < 1.0, _T_C[0] / nu, np.interp(nu, _T_NU, _T_C))


def _wrap(x, L):
    return (x + L / 2) % L - L / 2


class OpponentLookupTable:
    def __init__(
        self,
        waypoints: np.ndarray,
        *,
        min_track_hits: int = 3,
        new_pass_gap_s: float = 2.0,
        max_lateral_offset: float = 2.0,
        segment_gap_s: float = 0.3,
        segment_max_jump_m: float = 1.0,
        pace_window_m: float = 0.75,
        measurement_std_m: float = 0.08,
        stats_refresh_samples: int = 10,
        accel_limit: float = 5.9,
        drive_limit: Optional[float] = None,
        speed_limit: float = 10.0,
        velocity_error: float = 0.8,
        car_width: float = 0.25,
        similarity_length_m: float = 10.0,
        pool_weight: float = 2.0,
        replay_length_m: float = 16.0,
        speed_memory_s: float = 3.0,
    ):
        wp = np.asarray(waypoints, dtype=np.float64)
        self._init_geometry(wp[:, WP_S_IDX], wp[:, [WP_X_IDX, WP_Y_IDX]], wp[:, WP_VX_IDX],
                            wp[:, WP_D_LEFT_IDX], wp[:, WP_D_RIGHT_IDX])
        # Physical limits of the opponent: worst case where the table has < 2 laps (see _physical_reach)
        self.accel_limit = float(accel_limit)        # [m/s^2] total grip (cornering, braking, accelerating)
        self.drive_limit = float(accel_limit if drive_limit is None else drive_limit)  # [m/s^2] braking / accelerating
        self.speed_limit = float(speed_limit)        # [m/s]
        self.car_width = float(car_width)            # [m] the whole car stays between the borders
        self.velocity_error = float(velocity_error)  # [m/s] bound (~99 %) on the observed velocity error
        self.min_track_hits = int(min_track_hits)
        self.new_pass_gap_s = float(new_pass_gap_s)
        self.max_lateral_offset = float(max_lateral_offset)
        self.segment_gap_s = float(segment_gap_s)
        self.segment_max_jump_m = float(segment_max_jump_m)
        self.pace_window_m = float(pace_window_m)
        # LiDAR centroid vs. car centre error (calibrated in sim: ~0.07-0.09 m), added to the prediction sigma
        self.measurement_std_m = float(measurement_std_m)
        # live use: statistics are recomputed at most every N new samples (cheap enough per control step)
        self.stats_refresh_samples = max(1, int(stats_refresh_samples))
        # Lap-to-lap differences are related over about this length of track: one independent
        # comparison of two laps per similarity_length_m
        self.similarity_length_m = float(similarity_length_m)
        self.pool_weight = float(pool_weight)  # laps' worth of weight of the track-wide spread at each spot
        self.replay_length_m = float(replay_length_m)  # longest replayed stretch (extrapolated beyond)
        # The opponent's current speed compared to its earlier laps fades out over this time (0 = ignored)
        self.speed_memory_s = float(speed_memory_s)
        self.reset()

    def _init_geometry(self, wp_s, wp_xy, wp_vx=None, d_left=None, d_right=None):
        self.wp_vx = None if wp_vx is None else np.asarray(wp_vx, dtype=np.float64).copy()
        self.wp_s = np.asarray(wp_s, dtype=np.float64).copy()
        self.wp_xy = np.asarray(wp_xy, dtype=np.float64).copy()
        self.n_bins = len(self.wp_s)
        # distance raceline -> track border; no limit if unknown (tables saved by older versions)
        self.d_left, self.d_right = (
            np.full(self.n_bins, np.inf) if w is None else np.asarray(w, dtype=np.float64).copy()
            for w in (d_left, d_right))
        tangent = np.roll(self.wp_xy, -1, axis=0) - self.wp_xy
        self.wp_tangent = tangent / np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
        self.track_length = float(self.wp_s[-1] + np.linalg.norm(self.wp_xy[0] - self.wp_xy[-1]))
        self.bin_len = np.diff(np.append(self.wp_s, self.track_length))
        dpsi = np.arctan2(self.wp_tangent[:, 1], self.wp_tangent[:, 0])
        dpsi = dpsi - np.roll(dpsi, 1)
        self.kappa = np.arctan2(np.sin(dpsi), np.cos(dpsi)) / self.bin_len  # + = left turn
        self._speed_grid_cache = None

    # ------------------------------------------------------------------ #
    # Online recording
    # ------------------------------------------------------------------ #
    def reset(self) -> None:
        self.time = 0.0  # monotonic clock, survives env resets
        self._epoch = 0  # incremented on env resets (opponent respawns -> timing across resets is meaningless)
        self._last_seen = np.full(self.n_bins, -np.inf)
        self._pass_count = np.zeros(self.n_bins, dtype=np.int64)
        self._seg = -1
        self._seg_last_t = -np.inf
        self._seg_last_s = np.nan
        self._log: list[tuple] = []
        self._gt_log: list[tuple] = []
        self._cache = {}
        self._seg_pace: dict[int, np.ndarray] = {}  # pace of closed segments never changes
        self._open_seg_cache = None
        self._log_arr = np.zeros((0, len(LOG_COLUMNS)))
        self.inflation = 1.0  # >= 1: recent predictions were worse than their uncertainty (see _check_predictions)
        self._pending: list[tuple] = []
        self._last_check_t = -np.inf

    def new_epoch(self) -> None:
        """Call on env reset: the table is kept, but timing is not compared across resets."""
        self._epoch += 1
        self._pending = []
        self._seg_last_t = -np.inf
        self._last_seen[:] = -np.inf

    def project(self, xy: np.ndarray) -> tuple[int, float, float]:
        """Return (bin, s, signed lateral offset d; +left) of a map point."""
        diff = self.wp_xy - np.asarray(xy, dtype=np.float64)[None, :]
        i = int(np.argmin(np.einsum("ij,ij->i", diff, diff)))
        rel = xy - self.wp_xy[i]
        t = self.wp_tangent[i]
        s = (self.wp_s[i] + float(rel @ t)) % self.track_length
        d = float(t[0] * rel[1] - t[1] * rel[0])
        b = int(np.searchsorted(self.wp_s, s, side="right") - 1)
        return b, s, d

    def update(
        self,
        dt: float,
        tracks: Sequence,
        ground_truth_states: Optional[Sequence[np.ndarray]] = None,
        ego_xy: Optional[np.ndarray] = None,
    ) -> None:
        """Feed one control step of tracker output into the table.

        ``ground_truth_states``: list of opponent ``[x, y, v]`` from the simulator,
        only logged for offline evaluation.
        """
        self.time += float(dt)
        ego_xy = np.full(2, np.nan) if ego_xy is None else np.asarray(ego_xy, float)
        gt = None
        if ground_truth_states is not None and len(ground_truth_states) > 0:
            gt = np.asarray(ground_truth_states, dtype=np.float64).reshape(-1, 3)
            self._gt_log.append((self.time, *gt.ravel()))

        cands = [t for t in tracks if t.hits >= self.min_track_hits and t.missed == 0]
        if not cands:
            return
        track = max(cands, key=lambda t: t.hits)
        xy = np.asarray(track.position_global, dtype=np.float64)
        b, s, d = self.project(xy)
        if abs(d) > self.max_lateral_offset:
            return
        vel = np.asarray(track.velocity_global, dtype=np.float64)

        if (self.time - self._seg_last_t > self.segment_gap_s
                or abs(_wrap(s - self._seg_last_s, self.track_length)) > self.segment_max_jump_m):
            self._seg += 1
        self._seg_last_t, self._seg_last_s = self.time, s

        if self.time - self._last_seen[b] > self.new_pass_gap_s:
            self._pass_count[b] += 1
        self._last_seen[b] = self.time

        g = (np.nan,) * 5
        if gt is not None:
            k = int(np.argmin(np.linalg.norm(gt[:, :2] - xy[None, :], axis=1)))
            _, gs, gd = self.project(gt[k, :2])
            g = (gt[k, 0], gt[k, 1], gs, gd, gt[k, 2])
        self._log.append((self.time, self._epoch, b, self._pass_count[b] - 1, self._seg, s, d,
                          float(np.linalg.norm(vel)), vel[0], vel[1], xy[0], xy[1], *g, *ego_xy))
        if len(self._log) % self.stats_refresh_samples == 0:
            self._cache = {}
        self._check_predictions(xy, s, d, vel)

    def _check_predictions(self, xy, s, d, vel, every_s=0.2, horizon_s=0.8, recover_s=5.0, limit=5.0):
        """Compare earlier predictions with where the opponent really is now. Errors beyond 2 sigma
        widen the uncertainty quickly (``inflation``); it recovers slowly (recover_s)."""
        while self._pending and self._pending[0][0] < self.time - 0.06:
            self._pending.pop(0)  # opponent not seen at that time
        if self._pending and self._pending[0][0] <= self.time + 1e-6:
            _, sp, dp, sig_s, sig_d = self._pending.pop(0)
            z = max(abs(_wrap(s - sp, self.track_length)) / sig_s, abs(d - dp) / sig_d)
            target = float(np.clip(z / 2.0, 1.0, limit))
            gain = 0.5 if target > self.inflation else 1.0 - np.exp(-every_s / recover_s)
            self.inflation += gain * (target - self.inflation)
        if self.time - self._last_check_t < every_s - 1e-6:
            return
        self._last_check_t = self.time
        inflation, self.inflation = self.inflation, 1.0  # judge the uninflated uncertainty
        pred = self.predict(xy, horizon_s=horizon_s, dt=horizon_s, velocity=vel)
        self.inflation = inflation
        if pred is not None and pred["all_measured"]:
            # both the prediction's start and the later sighting carry measurement error
            m = max(self.measurement_std_m, 0.02)
            self._pending.append((self.time + horizon_s, pred["s"][-1], pred["d"][-1],
                                  float(np.hypot(pred["sigma_s"][-1], m)), float(np.hypot(pred["sigma_d"][-1], m))))

    # ------------------------------------------------------------------ #
    # Table statistics (all computed from the timestamped log; ``until``
    # restricts to data available at that time -> honest online evaluation)
    # ------------------------------------------------------------------ #
    @property
    def _version(self) -> int:
        return len(self._log) // self.stats_refresh_samples

    @property
    def log(self) -> np.ndarray:
        """Log as array, as of the last statistics refresh (see stats_refresh_samples)."""
        n = self._version * self.stats_refresh_samples
        if len(self._log_arr) != n:
            new = np.asarray(self._log[len(self._log_arr):n], dtype=np.float64).reshape(-1, len(LOG_COLUMNS))
            self._log_arr = np.vstack([self._log_arr, new]) if len(self._log_arr) < n else \
                np.asarray(self._log[:n], dtype=np.float64).reshape(-1, len(LOG_COLUMNS))
        return self._log_arr

    def _full_pace(self, full: np.ndarray) -> np.ndarray:
        """Per-sample pace for the whole log, reusing results of segments that are closed."""
        pace = np.full(len(full), np.nan)
        if not len(full):
            return pace
        seg = full[:, _C["seg"]]
        cuts = np.flatnonzero(np.diff(seg)) + 1
        for idx in np.split(np.arange(len(full)), cuts):
            sid = int(seg[idx[0]])
            closed = idx[-1] < len(full) - 1 or sid != self._seg
            if closed and sid in self._seg_pace and len(self._seg_pace[sid]) == len(idx):
                pace[idx] = self._seg_pace[sid]
                continue
            if closed:
                pace[idx] = self._sample_pace(full[idx])
                self._seg_pace[sid] = pace[idx]
                self._open_seg_cache = None
                continue
            # Open (still growing) segment: samples whose fit window lies completely in the past
            # will not change any more -> reuse them, refit only the tail. (With continuous
            # observation, e.g. ground truth, a segment spans a whole episode.)
            cache = getattr(self, "_open_seg_cache", None)
            start = cache["done"] if cache is not None and cache["sid"] == sid and cache["done"] <= len(idx) else 0
            seg_pace = self._sample_pace(full[idx], start_index=start)
            if start:
                seg_pace[:start] = cache["pace"][:start]
            pace[idx] = seg_pace
            s_unw = np.unwrap(full[idx, _C["s"]], period=self.track_length)
            done = int(np.searchsorted(np.maximum.accumulate(s_unw), s_unw[-1] - self.pace_window_m, side="left"))
            self._open_seg_cache = {"sid": sid, "done": max(start, done), "pace": seg_pace.copy()}
        return pace

    def _sample_pace(self, log: np.ndarray, start_index: int = 0) -> np.ndarray:
        """dt/ds [s/m] per sample: secant of the interpolated time profile t(s) of its segment.

        The observations of a segment are connected by straight lines (t linear in s between
        consecutive samples); pace at sample j = [t(s_j + h) - t(s_j - h)] / 2h with
        h = pace_window_m / 2. Independent of sample density (fast straights give few samples
        per metre); the window only averages out position noise. Near segment ends the window
        is clipped to the observed range (needs >= 0.6 * pace_window_m).

        ``start_index`` (single-segment logs): only evaluate samples from this index on (NaN before)."""
        pace = np.full(len(log), np.nan)
        seg = log[:, _C["seg"]]
        half = 0.5 * self.pace_window_m
        segs = np.unique(seg)
        for sid in segs:
            idx = np.where(seg == sid)[0]
            if len(idx) < 2:
                continue
            t = log[idx, _C["time"]]
            s = np.maximum.accumulate(np.unwrap(log[idx, _C["s"]], period=self.track_length))
            first = start_index if len(segs) == 1 else 0
            sj = s[first:]
            lo = np.maximum(sj - half, s[0])
            hi = np.minimum(sj + half, s[-1])
            span = hi - lo
            ok = span >= 0.6 * self.pace_window_m
            p = np.full(len(sj), np.nan)
            p[ok] = (np.interp(hi[ok], s, t) - np.interp(lo[ok], s, t)) / span[ok]
            p[~((p > 0.05) & (p < 5.0))] = np.nan  # 0.2 .. 20 m/s
            pace[idx[first:]] = p
        return pace

    def _trim_cache(self, until):
        for k in [k for k in self._cache if k[0] in ("passes", "stats") and k[1] not in (None, until)]:
            del self._cache[k]

    def passes(self, until: Optional[float] = None) -> dict[str, np.ndarray]:
        """One row per (bin, lap): mean timestamp and state of that lap in that bin."""
        self._trim_cache(until)
        key = ("passes", until, self._version)
        if key in self._cache:
            return self._cache[key]
        full = self.log
        fkey = ("pace_full", self._version)
        if fkey not in self._cache:
            self._cache[fkey] = self._full_pace(full)
        pace = self._cache[fkey]
        log = full
        if until is not None:
            m = full[:, _C["time"]] <= until
            log, pace = full[m], pace[m].copy()
            if len(log):  # refit the segment cut by `until` with past samples only (causal)
                last = log[:, _C["seg"]] == log[-1, _C["seg"]]
                pace[last] = self._sample_pace(log[last])
        if len(log) == 0:
            out = {k: np.zeros(0) for k in ("epoch", "bin", "pass", "t", "d", "v", "x", "y", "pace")}
        else:
            k = log[:, _C["bin"]].astype(np.int64) * 1_000_000 + log[:, _C["pass"]].astype(np.int64)
            _, inv = np.unique(k, return_inverse=True)
            n = np.bincount(inv)
            mean = lambda col: np.bincount(inv, log[:, _C[col]]) / n
            pv = np.isfinite(pace)
            pn = np.bincount(inv, pv.astype(float), minlength=len(n))
            psum = np.bincount(inv, np.where(pv, pace, 0.0), minlength=len(n))
            out = {
                "epoch": np.round(mean("epoch")).astype(int),
                "bin": np.round(mean("bin")).astype(int), "pass": np.round(mean("pass")).astype(int),
                "t": mean("time"), "d": mean("d"), "v": mean("v"), "x": mean("x"), "y": mean("y"),
                "pace": np.where(pn > 0, psum / np.maximum(pn, 1), np.nan),
            }
        self._cache[key] = out
        return out

    def bin_statistics(self, until: Optional[float] = None) -> dict[str, np.ndarray]:
        """Per-bin mean / std over laps (NaN where not enough data)."""
        key = ("stats", until, self._version)
        if key in self._cache:
            return self._cache[key]
        P = self.passes(until)
        names = ("mean_d", "std_d", "mean_v", "std_v", "mean_x", "mean_y",
                 "mean_pace", "std_pace")
        out = {k: np.full(self.n_bins, np.nan) for k in names}
        out["n_passes"] = np.zeros(self.n_bins, dtype=np.int64)
        out["n_pace"] = np.zeros(self.n_bins, dtype=np.int64)
        order = np.argsort(P["bin"], kind="stable")
        bins = P["bin"][order]
        splits = np.flatnonzero(np.diff(bins)) + 1
        for grp in np.split(order, splits) if len(order) else []:
            b = P["bin"][grp[0]]
            out["n_passes"][b] = len(grp)
            out["mean_d"][b], out["mean_v"][b] = P["d"][grp].mean(), P["v"][grp].mean()
            out["mean_x"][b], out["mean_y"][b] = P["x"][grp].mean(), P["y"][grp].mean()
            if len(grp) >= 2:
                out["std_d"][b], out["std_v"][b] = P["d"][grp].std(ddof=1), P["v"][grp].std(ddof=1)
            pc = P["pace"][grp]
            pc = pc[np.isfinite(pc)]
            out["n_pace"][b] = len(pc)
            if len(pc):
                out["mean_pace"][b] = pc.mean()
            if len(pc) >= 2:
                out["std_pace"][b] = pc.std(ddof=1)
        self._cache[key] = out
        return out

    def lap_spread(self, until: Optional[float] = None) -> dict[str, np.ndarray]:
        """How much the opponent's laps differ, from replaying whole laps.

        The log is cut into chains (continuous progress along the track) and each chain into cells
        (one visit of a bin). A sighting only counts as a new lap if a full lap at the speed limit
        fits in between. From every bin, all earlier laps are replayed over 1..J bins: the spread of
        their travel times over the same stretch, in metres, is the along-track uncertainty (no
        assumption on how pace errors add up).

        Returns (n_bins,) ``n_d`` / ``ss_d`` (laps, squared deviations of d), ``n_dt`` (laps with
        timing); (J, n_bins) ``n_s`` / ``ss_s`` for a replay over j+1 bins; and over the whole track
        ``var_d``, ``nu_d`` and (J,) ``var_s``, ``nu_s`` (typical lap-to-lap variance and number of
        independent comparisons it is based on).
        """
        key = ("spread", until, self._version)
        if key in self._cache:
            return self._cache[key]
        for k in [k for k in self._cache if k[0] == "spread" and k[1] not in (None, until)]:
            del self._cache[k]
        n, L = self.n_bins, self.track_length
        ds = L / n
        J = max(int(round(self.replay_length_m / ds)), 1)
        out = {"n_d": np.zeros(n), "ss_d": np.zeros(n), "n_dt": np.zeros(n),
               "n_s": np.zeros((J, n)), "ss_s": np.zeros((J, n)),
               "var_d": np.nan, "nu_d": 0.0, "var_s": np.full(J, np.nan), "nu_s": np.zeros(J)}
        self._cache[key] = out
        log = self.log
        if until is not None:
            log = log[log[:, _C["time"]] <= until]
        if len(log) < 2:
            return out
        t, seg = log[:, _C["time"]], log[:, _C["seg"]]
        # --- chains: unwrapped progress; shorter gaps than the fastest possible lap do not start a new lap
        step = np.diff(log[:, _C["s"]]) % L
        step = np.where(step > L - 2.0, step - L, step)  # small backward jitter
        new_chain = (np.diff(log[:, _C["epoch"]]) != 0) | (np.diff(t) >= L / self.speed_limit)
        chain = np.concatenate([[0], np.cumsum(new_chain)])
        prog = np.concatenate([[0.0], np.cumsum(np.where(new_chain, 0.0, step))])
        starts = np.concatenate([[0], np.flatnonzero(new_chain) + 1])
        prog = prog - prog[starts][chain] + log[starts, _C["s"]][chain] + L  # + L: keep it positive
        base = chain.astype(np.int64) * (n * 100_000)
        g = base + np.floor(prog / L).astype(np.int64) * n + \
            np.clip(np.searchsorted(self.wp_s, prog % L, side="right") - 1, 0, n - 1)
        cells, inv = np.unique(g, return_inverse=True)
        b = (cells % n).astype(np.int64)
        cell_d = np.bincount(inv, log[:, _C["d"]]) / np.bincount(inv)
        # --- time through each cell: interpolated between the sightings of one segment
        cell_dt = np.full(len(cells), np.nan)
        cuts = np.flatnonzero((np.diff(seg) != 0) | new_chain) + 1
        for idx in np.split(np.arange(len(log)), cuts):
            if len(idx) < 3:
                continue
            sp = np.maximum.accumulate(prog[idx])
            gg = np.arange(g[idx[0]] - base[idx[0]] + 1, g[idx[-1]] - base[idx[0]] + 1)
            if len(gg) < 2:
                continue
            dt_cell = np.diff(np.interp((gg // n) * L + self.wp_s[gg % n], sp, t[idx]))
            pos = np.searchsorted(cells, gg[:-1] + base[idx[0]])
            pos_ok = np.minimum(pos, len(cells) - 1)
            ok = (cells[pos_ok] == gg[:-1] + base[idx[0]]) & (dt_cell > 0) & (dt_cell < 5.0 * ds)
            cell_dt[pos_ok[ok]] = dt_cell[ok]

        def spread(bins, x):
            cnt = np.bincount(bins, minlength=n).astype(float)
            mean = np.bincount(bins, x, minlength=n) / np.maximum(cnt, 1)
            return cnt, np.bincount(bins, (x - mean[bins]) ** 2, minlength=n), mean

        out["n_d"], out["ss_d"], _ = spread(b, cell_d)
        has_t = np.isfinite(cell_dt)
        out["n_dt"] = np.bincount(b[has_t], minlength=n).astype(float)
        dof = np.maximum(out["n_d"] - 1, 0).sum()
        if dof > 0:
            out["var_d"], out["nu_d"] = out["ss_d"].sum() / dof, dof * ds / self.similarity_length_m
        # --- replays over j consecutive cells
        cum = np.concatenate([[0.0], np.cumsum(np.where(has_t, cell_dt, 0.0))])
        bad = np.concatenate([[0], np.cumsum(~has_t)])
        brk = np.concatenate([[0], np.cumsum(np.diff(cells) != 1)])  # jumps between neighbouring cells
        for j in range(1, min(J, len(cells)) + 1):
            i = np.arange(len(cells) - j + 1)
            i = i[(bad[i + j] == bad[i]) & (brk[i + j - 1] == brk[i])]
            if not len(i):
                break
            cnt, ss, mean = spread(b[i], cum[i + j] - cum[i])
            speed = j * ds / np.maximum(mean, 1e-6)  # time difference -> metres
            out["n_s"][j - 1], out["ss_s"][j - 1] = cnt, np.where(cnt > 0, ss * speed ** 2, 0.0)
            dof = np.maximum(cnt - 1, 0).sum()
            if dof > 0:
                out["var_s"][j - 1] = out["ss_s"][j - 1].sum() / dof
                out["nu_s"][j - 1] = dof * ds / max(self.similarity_length_m, j * ds)
        return out

    def _combined_variance(self, n, ss, var_track, nu):
        """Predictive variance for the next lap: spread at this spot (n laps) combined with the
        track-wide spread, so a chance match at one spot cannot remove the uncertainty; widened for
        the uncertain mean (1 + 1/n) and for few independent comparisons."""
        n = np.maximum(n, 2.0)
        k = self.pool_weight
        return (1.0 + 1.0 / n) * _small_sample_factor(nu) ** 2 * (k * var_track + ss) / (k + n - 1.0)

    def lap_time_samples(self, until: Optional[float] = None, max_lap_time: float = 120.0) -> np.ndarray:
        """Opponent lap times from timestamps: time between consecutive passes of the same bin.

        The ego often sees a bin only every k-th opponent lap, so each interval is
        divided by k = round(interval / T_pace), with T_pace = lap time implied by the
        table's pace profile (integral of dt/ds over the track).
        """
        P = self.passes(until)
        ivals = []
        for b in np.unique(P["bin"]):
            for e in np.unique(P["epoch"][P["bin"] == b]):
                ivals.append(np.diff(np.sort(P["t"][(P["bin"] == b) & (P["epoch"] == e)])))
        ivals = np.concatenate(ivals) if ivals else np.zeros(0)
        ivals = ivals[(ivals > self.new_pass_gap_s) & (ivals < max_lap_time)]
        t_pace = self.lap_time_from_pace(until)
        if not np.isfinite(t_pace) or len(ivals) == 0:
            return ivals
        k = np.maximum(np.round(ivals / t_pace), 1.0)
        laps = ivals / k
        return laps[np.abs(laps / t_pace - 1.0) < 0.25]

    def lap_time_from_pace(self, until: Optional[float] = None, return_std: bool = False):
        """Lap time = integral of the mean pace over the track (unobserved bins interpolated).

        Std uses the same correlated-error model as :meth:`predict`.
        """
        st = self.bin_statistics(until)
        if not np.isfinite(st["mean_pace"]).any():
            return (np.nan, np.nan) if return_std else np.nan
        pace, v = self.pace_profile(st)
        T = float(np.sum(pace * self.bin_len))
        if not return_std:
            return T
        return T, float(np.sqrt(np.sum(v * self.bin_len) * self.pace_window_m))

    def reliability(self, until: Optional[float] = None) -> dict[str, float]:
        """Scalar summary of how repeatable the opponent drives (lower std = more reliable)."""
        st = self.bin_statistics(until)
        multi = st["n_passes"] >= 2
        laps = self.lap_time_samples(until)
        t_pace, t_pace_std = self.lap_time_from_pace(until, return_std=True)
        med = lambda a: float(np.nanmedian(a)) if np.isfinite(a).any() else np.nan
        rel_pace = st["std_pace"] / st["mean_pace"]
        return {
            "bins_observed_frac": float(np.mean(st["n_passes"] > 0)),
            "bins_multi_pass_frac": float(np.mean(multi)),
            "median_std_d": med(st["std_d"]),
            "median_std_v": med(st["std_v"]),
            "median_rel_std_pace": med(rel_pace),
            # primary: from the pace profile (works across env resets)
            "lap_time_pace": t_pace,
            "lap_time_pace_std": t_pace_std,
            # secondary: directly measured between passes of the same bin within one epoch
            "lap_time_measured_mean": float(laps.mean()) if len(laps) else np.nan,
            "lap_time_measured_std": float(laps.std(ddof=1)) if len(laps) > 1 else np.nan,
        }

    # ------------------------------------------------------------------ #
    # Prediction
    # ------------------------------------------------------------------ #
    def pace_profile(self, st: dict, prior_rel_std: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
        """(mean pace, pace variance) for every bin.

        Observed bins: table values. Unobserved bins: the raceline speed profile scaled by the
        opponent's observed speed ratio (captures braking before corners), with a large prior
        variance. Without a raceline speed profile: periodic interpolation.
        """
        known = np.isfinite(st["mean_pace"])
        var_obs = st["std_pace"] ** 2
        var_default = np.nanmedian(var_obs) if np.isfinite(var_obs).any() else np.nan
        if self.wp_vx is not None and known.any():
            prior = 1.0 / np.maximum(self.wp_vx, 0.3)
            prior = prior * float(np.median(st["mean_pace"][known] / prior[known]))
            pace = np.where(known, st["mean_pace"], prior)
            prior_var = (prior_rel_std * prior) ** 2
            fallback = np.full(self.n_bins, var_default) if np.isfinite(var_default) else prior_var
            var = np.where(known, np.where(np.isfinite(var_obs), var_obs, fallback), prior_var)
            return pace, var
        pace = self._periodic_fill(st["mean_pace"], np.nan)
        var = self._periodic_fill(var_obs, var_default if np.isfinite(var_default)
                                  else (prior_rel_std * np.nanmedian(pace)) ** 2)
        return pace, var

    def _periodic_fill(self, values: np.ndarray, default: float) -> np.ndarray:
        ok = np.isfinite(values)
        if not ok.any():
            return np.full(self.n_bins, default)
        if ok.sum() == 1:
            return np.full(self.n_bins, values[ok][0])
        return np.interp(self.wp_s, self.wp_s[ok], values[ok], period=self.track_length)

    def _speed_grid(self, ds: float = 0.1):
        """(ds, |kappa|, speed ceiling) on a uniform s grid. Ceiling: fastest speed at which the
        corners ahead can still be taken (grip circle: cornering + braking <= accel_limit)."""
        key = (self.accel_limit, self.drive_limit, self.speed_limit)
        if self._speed_grid_cache is None or self._speed_grid_cache[0] != key:
            n = max(int(round(self.track_length / ds)), 1)
            ds = self.track_length / n
            a = self.accel_limit
            kappa = np.abs(np.interp(np.arange(n) * ds, self.wp_s, self.kappa, period=self.track_length))
            v = np.minimum(np.sqrt(a / np.maximum(kappa, 1e-6)), self.speed_limit)
            for i in range(2 * n - 1, -1, -1):  # backwards, two laps (periodic)
                i, v_next = i % n, v[(i + 1) % n]
                brake = min(np.sqrt(max(a ** 2 - (kappa[i] * v_next ** 2) ** 2, 0.0)), self.drive_limit)
                v[i] = min(v[i], np.sqrt(v_next ** 2 + 2.0 * brake * ds))
            self._speed_grid_cache = (key, (ds, kappa.tolist(), v.tolist()))
        return self._speed_grid_cache[1]

    def _travel_range(self, u, s0, v0, v_err, h: float = 0.02):
        """(least, most) distance the opponent can cover along the track in ``u`` seconds without
        reversing (it may stop), and without arriving too fast at a corner. Cornering uses up
        grip, which is then missing for braking / accelerating."""
        ds, kappa, ceiling = self._speed_grid()
        n, a = len(kappa), self.accel_limit
        steps = int(np.ceil(float(np.max(u)) / h)) + 1
        times = np.arange(steps + 1) * h
        out = []
        for sign in (-1, 1):
            if sign < 0:
                v = max(v0 - v_err, 0.0)
            else:  # a measured speed above the ceiling is kept, the error margin is not
                v = min(v0 + v_err, max(ceiling[int(s0 / ds) % n], v0))
            x, xs = 0.0, [0.0]
            for _ in range(steps):
                grip = min(max(a ** 2 - (kappa[int((s0 + x) / ds) % n] * v * v) ** 2, 0.0) ** 0.5, self.drive_limit)
                if sign < 0:
                    v_new = max(v - grip * h, 0.0)
                else:
                    v_new = v + grip * h
                    v_new = min(v_new, max(ceiling[int((s0 + x + v_new * h) / ds) % n], v - self.drive_limit * h))
                x += 0.5 * (v + v_new) * h
                v = v_new
                xs.append(x)
            out.append(np.interp(u, times, xs))
        return out[0], out[1]

    def _track_velocity(self, b: int, velocity) -> tuple[float, float]:
        """(forward >= 0, lateral +left) speed of a global velocity in bin ``b``."""
        t, vel = self.wp_tangent[b], np.asarray(velocity, dtype=np.float64)
        return max(float(t @ vel), 0.0), float(t[0] * vel[1] - t[1] * vel[0])

    def _borders(self, s):
        """Lateral range (lo, hi) of the car centre at ``s`` with the whole car on the track."""
        half = 0.5 * self.car_width
        if not np.isfinite(self.d_left).all():  # track width unknown (older file)
            return np.full(len(s), -np.inf), np.full(len(s), np.inf)
        hi = np.interp(s, self.wp_s, self.d_left, period=self.track_length) - half
        lo = half - np.interp(s, self.wp_s, self.d_right, period=self.track_length)
        mid = 0.5 * (lo + hi)
        return np.minimum(lo, mid), np.maximum(hi, mid)

    def _physical_reach(self, u, s0, d0, v0, v_err, vd0, travelled, s):
        """What the opponent can do ``u`` seconds (increasing from ~0) after being at (s0, d0) with
        speed ``v0`` and lateral speed ``vd0`` (both +- ``v_err``), without crashing.

        Returns (largest along-track deviation from ``travelled``, lateral range lo, hi).
        Lateral, at the predicted progress ``s``: grip minus what the curvature needs, within the
        borders. A narrow spot also limits the range before and after it: it can only be
        approached / left with the lateral acceleration limit (a * dt^2 / 2).
        """
        a = self.accel_limit
        least, most = self._travel_range(u, s0 % self.track_length, v0, v_err)
        reach_s = np.maximum(np.maximum(most - travelled, travelled - least), 0.0)
        # d'' = a_lat - kappa v^2 along the predicted motion
        if len(u) > 1:
            du = np.diff(u)
            speed = np.append(np.diff(travelled) / np.maximum(du, 1e-9), 0.0)
            speed[-1] = speed[-2]
            speed = np.where(np.append(du, 0.0) > 1e-9, speed, 0.0)
            turn = np.clip(np.interp(s, self.wp_s, self.kappa, period=self.track_length) * speed ** 2, -a, a)
            turn_v = np.concatenate([[0.0], np.cumsum(turn[:-1] * du)])
            turn_d = np.concatenate([[0.0], np.cumsum((turn_v[:-1] + 0.5 * turn[:-1] * du) * du)])
        else:
            turn_d = np.zeros(len(u))
        centre = d0 + vd0 * u - turn_d
        grow = v_err * u + 0.5 * a * u ** 2
        b_lo, b_hi = self._borders(s)
        gap = 0.5 * a * (u[:, None] - u[None, :]) ** 2
        b_lo = np.max(b_lo[None, :] - gap, axis=1)
        b_hi = np.min(b_hi[None, :] + gap, axis=1)
        lo = np.clip(centre - grow, b_lo, b_hi)
        hi = np.clip(centre + grow, b_lo, b_hi)
        return reach_s, lo, hi

    def predict(
        self,
        xy: np.ndarray,
        horizon_s: float = 2.0,
        dt: float = 0.04,
        until: Optional[float] = None,
        lateral_decay_s: float = 0.5,
        velocity: Optional[np.ndarray] = None,
        sigma_margin: float = 3.0,
    ) -> Optional[dict[str, np.ndarray]]:
        """Predict the opponent's trajectory from its current position ``xy``.

        Returns dict with ``t`` (K,), ``s``, ``d``, ``xy`` (K,2), ``sigma_s``,
        ``sigma_d`` (1-sigma along-track / lateral), or None if the table has no
        timing information yet.

        Bins with >= 2 laps use the spread between the replayed laps (see lap_spread), times
        ``inflation``, never more than the physical limits. Through all others the
        uncertainty is what the opponent can physically do without crashing (a bound, not 1 sigma;
        see _physical_reach), starting when the opponent
        enters them. Back in measured bins the lateral spread is the measured one again; the
        along-track offset gained so far remains. ``velocity``: observed global velocity (start
        condition of the worst case; default: table pace along the track).
        ``region_lo`` / ``region_hi``: lateral range the opponent may be in (incl. LiDAR error),
        on the track wherever the worst case applies.
        ``bound_s`` / ``occ_lo`` / ``occ_hi``: where the opponent must be expected (without LiDAR
        error): sigma_margin * sigma where measured, 1x the physical limits elsewhere.
        ``sigma_d_measured``: driver spread, 0 where the physical limits apply.
        """
        st = self.bin_statistics(until)
        if not np.isfinite(st["mean_pace"]).any():
            return None
        pace, _ = self.pace_profile(st)
        sp = self.lap_spread(until)
        measured = (sp["n_d"] >= 2) & (sp["n_dt"] >= 2) & np.isfinite(st["mean_pace"])
        if not np.isfinite(sp["var_s"][0]):
            measured[:] = False  # no two laps to compare the timing of yet
        mean_d = self._periodic_fill(st["mean_d"], 0.0)
        var_d = np.where(measured, self._combined_variance(sp["n_d"], sp["ss_d"], sp["var_d"], sp["nu_d"]), np.nan)
        var_d = self._periodic_fill(var_d, 0.0)
        b0, s0, d0 = self.project(np.asarray(xy, dtype=np.float64))
        L = self.track_length
        # walk bins forward from s0 (two laps is plenty for a few seconds)
        order = (b0 + np.arange(2 * self.n_bins)) % self.n_bins
        ds = self.bin_len[order].copy()
        ds[0] -= s0 - self.wp_s[b0]
        s_rel = np.concatenate([[0.0], np.cumsum(ds)])
        tau = np.concatenate([[0.0], np.cumsum(pace[order] * ds)])
        t = np.arange(int(round(horizon_s / dt)) + 1) * dt
        # Faster / slower than on its earlier laps: that difference fades out over speed_memory_s.
        # t_lap: progress in time along the earlier laps
        ratio = self._speed_ratio(sp, tau, s_rel, b0, s0, pace, until) if measured[b0] else 1.0
        memory = max(self.speed_memory_s, 1e-6)
        t_lap = t + (ratio - 1.0) * memory * (1.0 - np.exp(-t / memory))
        sr = np.interp(t_lap, tau, s_rel)
        if velocity is not None:
            v0, vd0 = self._track_velocity(b0, velocity)
            v_err = self.velocity_error
        else:
            v0, vd0, v_err = 1.0 / pace[b0], 0.0, 0.0
        # The opponent may be much slower / faster than on its earlier laps (e.g. standing start):
        # stay within what it can reach from its current speed; the disagreement adds uncertainty.
        least, most = self._travel_range(t, s0, v0, v_err)
        clipped = np.clip(sr, least, most)
        disagreement, sr = np.abs(sr - clipped), clipped
        s = (s0 + sr) % L
        drv_s = self._replay_sigma(sp, b0, sr, measured)
        md = np.interp(s, self.wp_s, mean_d, period=L)
        md0 = float(np.interp(s0, self.wp_s, mean_d, period=L))
        w = np.exp(-t / max(lateral_decay_s, 1e-6))
        d = md + (d0 - md0) * w
        # driver-only spread (from the table; -> 0 for a perfectly repeatable opponent) ...
        # lateral: the current deviation from the mean is known and fades with w -> sqrt(1 - w^2)
        drv_d = np.sqrt(np.interp(s, self.wp_s, var_d, period=L) * (1.0 - w ** 2))
        drv_s, drv_d = drv_s * self.inflation + disagreement, drv_d * self.inflation
        # never wider than what the opponent can physically do from here
        cap_s, cap_lo, cap_hi = self._physical_reach(t, s0, d0, v0, v_err, vd0, sr, s)
        drv_s = np.minimum(drv_s, cap_s)
        drv_d = np.minimum(drv_d, np.maximum(np.maximum(cap_hi - d, d - cap_lo), 0.0))
        bound_s = np.minimum(sigma_margin * drv_s, cap_s)
        occ_lo = np.maximum(d - sigma_margin * drv_d, np.minimum(cap_lo, d))
        occ_hi = np.minimum(d + sigma_margin * drv_d, np.maximum(cap_hi, d))
        sigma_d_measured = drv_d.copy()
        path = self.sd_to_xy(s, d)
        # lateral range the opponent may be in (for display); physical stretches: what it can reach
        m = self.measurement_std_m
        region_lo, region_hi = d - np.hypot(drv_d, m), d + np.hypot(drv_d, m)
        drv_s, drv_d = drv_s.copy(), drv_d.copy()
        # ... or the physical worst case, for every stretch of bins without a measured spread
        unmeasured = ~measured[order]
        edges = np.flatnonzero(np.diff(np.concatenate([[False], unmeasured, [False]]).astype(int)))
        for k0, k1 in edges.reshape(-1, 2):  # bins order[k0:k1], entered at tau[k0], left at tau[k1]
            if tau[k0] > t_lap[-1]:
                break
            after = t_lap >= tau[k0]
            # evaluation times; after the stretch the along-track offset stays as it was at its end
            u_abs = np.minimum(t_lap[after], tau[k1])
            s_abs = np.interp(u_abs, tau, s_rel)
            s_u = (s0 + s_abs) % L
            s_in, d_in, v_err = (s0 + s_rel[k0]) % L, d0, 0.0
            base_d, v0, vd0 = 0.0, 1.0 / pace[order[k0]], 0.0
            if k0 == 0 and velocity is not None:
                v0, vd0 = self._track_velocity(b0, velocity)
                v_err = self.velocity_error
            elif k0 > 0:
                w_in = np.exp(-tau[k0] / max(lateral_decay_s, 1e-6))
                d_in = float(np.interp(s_in, self.wp_s, mean_d, period=L)) + (d0 - md0) * w_in
                base_d = self.inflation * float(np.sqrt(np.interp(s_in, self.wp_s, var_d, period=L) * (1.0 - w_in ** 2)))
            reach_s, lo, hi = self._physical_reach(
                u_abs - tau[k0], s_in, d_in, v0, v_err, vd0, s_abs - s_rel[k0], s_u)
            drv_s[after] += reach_s
            bound_s[after] += reach_s
            idx = np.flatnonzero(after)[t_lap[after] < tau[k1]]
            lo, hi = lo[:len(idx)], hi[:len(idx)]
            b_lo, b_hi = self._borders(s[idx])
            drv_d[idx] = base_d + np.maximum(np.maximum(hi - d[idx], d[idx] - lo), 0.0)
            region_lo[idx] = np.clip(lo - base_d - m, b_lo, b_hi)
            region_hi[idx] = np.clip(hi + base_d + m, b_lo, b_hi)
            occ_lo[idx] = np.clip(lo - base_d, b_lo, b_hi)
            occ_hi[idx] = np.clip(hi + base_d, b_lo, b_hi)
            sigma_d_measured[idx] = 0.0
        # ... plus LiDAR measurement error = total prediction uncertainty
        m2 = self.measurement_std_m ** 2
        return {"t": t, "s": s, "d": d, "xy": path,
                "sigma_s": np.sqrt(drv_s ** 2 + m2), "sigma_d": np.sqrt(drv_d ** 2 + m2),
                "sigma_s_driver": drv_s, "sigma_d_driver": drv_d,
                "region_lo": region_lo, "region_hi": region_hi,
                "bound_s": bound_s, "occ_lo": occ_lo, "occ_hi": occ_hi,
                "sigma_d_measured": sigma_d_measured,
                "all_measured": bool(measured[order[:int(np.searchsorted(s_rel, sr[-1])) + 1]].all())}

    def _speed_ratio(self, sp: dict, tau: np.ndarray, s_rel: np.ndarray, b0: int, s0: float,
                     pace: np.ndarray, until: Optional[float], window_s: float = 0.8) -> float:
        """The opponent's speed right now / on its earlier laps (1 = the same).

        Measured from its last sightings, and only trusted as far as the opponent's laps differ
        more than the measurement noise: ~1 for a repeatable opponent.
        """
        known = np.flatnonzero(np.isfinite(sp["var_s"]))
        if self.speed_memory_s <= 0.0 or not len(known) or len(self._log) < 5:
            return 1.0
        rows = []
        end = self.time if until is None else until
        for row in reversed(self._log):
            if row[_C["time"]] > end + 1e-6:
                continue
            if row[_C["time"]] < end - window_s or (rows and row[_C["seg"]] != rows[0][_C["seg"]]):
                break
            rows.append(row)
        if len(rows) < 8:
            return 1.0
        rows = np.asarray(rows[::-1], dtype=np.float64)
        t = rows[:, _C["time"]]
        dist = np.unwrap(rows[:, _C["s"]], period=self.track_length)
        dist -= dist[-1]
        # time the earlier laps took to get to each of these positions (relative to now)
        n_back = min(int(np.ceil(-dist.min() / max(self.bin_len.min(), 1e-3))) + 2, self.n_bins)
        back = (b0 - np.arange(n_back)) % self.n_bins
        length = self.bin_len[back].copy()
        length[0] = max(s0 - self.wp_s[b0], 0.0)
        x = -np.concatenate([[0.0], np.cumsum(length)])[::-1]
        y = -np.concatenate([[0.0], np.cumsum(length * pace[back])])[::-1]
        lap_time = np.interp(dist, x, y)
        tc = t - t.mean()
        ratio = float(tc @ (lap_time - lap_time.mean())) / max(float(tc @ tc), 1e-9)
        travelled = max(-float(dist.min()), 0.2)
        speed = travelled / max(float(t[-1] - t[0]), 1e-3)
        noise = self.measurement_std_m / (np.sqrt(max(float(tc @ tc), 1e-9)) * speed)  # std of the fitted ratio
        # real lap-to-lap differences in speed over ~2 m, without the measurement noise
        j = min(max(int(round(2.0 * self.n_bins / self.track_length)) - 1, 0), known[-1])
        n, ss = sp["n_s"][j, b0], sp["ss_s"][j, b0]
        var = (self.pool_weight * sp["var_s"][j] + ss) / (self.pool_weight + max(n - 1.0, 0.0))
        length_j = (j + 1) * self.track_length / self.n_bins
        driver = max(var - 2.0 * (0.5 * self.measurement_std_m) ** 2, 0.0) / length_j ** 2
        trust = driver / (driver + noise ** 2 + 1e-9)
        return float(1.0 + trust * (np.clip(ratio, 0.3, 2.0) - 1.0))

    def _replay_sigma(self, sp: dict, b0: int, dist: np.ndarray, measured: np.ndarray) -> np.ndarray:
        """Along-track sigma [m] after ``dist`` metres from bin b0: spread of the replayed laps."""
        J = len(sp["var_s"])
        known = np.flatnonzero(np.isfinite(sp["var_s"]))
        if not len(known) or not measured.any():
            return np.zeros(len(dist))
        ds = self.track_length / self.n_bins
        length = (np.arange(J) + 1) * ds
        # longer than any repeated stretch: deviation grows in proportion to the distance
        last = known[-1]
        var_track, nu = sp["var_s"].copy(), sp["nu_s"].copy()
        var_track[last + 1:] = var_track[last] * (length[last + 1:] / length[last]) ** 2
        nu[last + 1:] = nu[last]
        # Laps replayable over the whole stretch. If LiDAR gaps leave fewer than 2, but every bin on
        # the way has 2 laps: track-wide spread with the smallest number of laps on the way.
        n_replay, ss = sp["n_s"][:, b0], sp["ss_s"][:, b0]
        n_bins_on_way = np.minimum.accumulate(sp["n_dt"][(b0 + np.arange(J)) % self.n_bins])
        local = n_replay >= 2
        n = np.where(local, n_replay, n_bins_on_way)
        n = np.maximum(n, 2.0)
        ss = np.where(local, ss, (n - 1.0) * var_track)
        sigma = np.sqrt(self._combined_variance(n, ss, var_track, nu))
        sigma = np.maximum.accumulate(sigma)  # uncertainty does not shrink with distance
        out = np.interp(dist, np.concatenate([[0.0], length]), np.concatenate([[0.0], sigma]))
        return np.where(dist > length[-1], sigma[-1] * dist / length[-1], out)

    def pass_duration(self, pred: dict, gap: float, speed: float, clearance: float,
                      speed_factor: float = 0.9, accel: float = 3.0) -> Optional[float]:
        """Time [s] until a car ``gap`` m behind the opponent (now at ``speed``) is ``clearance`` m
        ahead of where the opponent may be, or None if that takes longer than the prediction.

        The car follows ``speed_factor`` * raceline speed, limited by ``accel`` when speeding up.
        """
        if self.wp_vx is None:
            return None
        t, L = pred["t"] - pred["t"][0], self.track_length
        opponent = np.concatenate([[0.0], np.cumsum(_wrap(np.diff(pred["s"]), L))])
        needed = gap + opponent + pred.get("sigma_s_driver", pred["bound_s"]) + clearance
        s, v, x = float(pred["s"][0]) - gap, float(speed), 0.0
        for i in range(1, len(t)):
            dt = float(t[i] - t[i - 1])
            target = speed_factor * float(np.interp((s + x) % L, self.wp_s, self.wp_vx, period=L))
            v = min(target, v + accel * dt)
            x += v * dt
            if x >= needed[i]:
                return float(t[i])
        return None

    def passing_space(self, pred: dict, duration: Optional[float] = None) -> float:
        """Room [m] for the centre of a passing car beside where the opponent may be, at the
        tightest point of the prediction (including the along-track uncertainty), up to
        ``duration`` s (default: the whole prediction).

        The same side must stay open all the way: where the wider side changes (corner after a
        straight), a car beside the opponent would have to cross in front of it."""
        offsets = np.linspace(-1.0, 1.0, 9)[:, None] * pred["bound_s"][None, :]
        b_lo, b_hi = self._borders(((pred["s"][None, :] + offsets) % self.track_length).ravel())
        b_lo = b_lo.reshape(offsets.shape).max(axis=0)
        b_hi = b_hi.reshape(offsets.shape).min(axis=0)
        left, right = b_hi - pred["occ_hi"], pred["occ_lo"] - b_lo
        if duration is not None:
            during = pred["t"] - pred["t"][0] <= duration + 1e-6
            left, right = left[during], right[during]
        return float(max(left.min(), right.min()))

    def predict_for_planner(
        self, xy: np.ndarray, velocity: np.ndarray, n_steps: int, dt: float,
        elapsed_s: float = 0.0, total_sigma: bool = False, sigma_margin: float = 3.0,
    ) -> tuple[np.ndarray, dict]:
        """Opponent trajectory for the MPC: ``(n_steps+1, 5)`` [x, y, heading, sigma_s, sigma_d]
        (1-sigma along-track / lateral spread of the *driver*, i.e. without LiDAR measurement
        error -> 0 for a perfectly repeatable opponent), plus the prediction (see :meth:`predict`).

        Falls back to following the track at constant speed while the table has no timing data.
        ``elapsed_s``: age of the observation ``xy`` (opponent temporarily not visible) -> the
        prediction is propagated through the table and starts at "now".
        """
        xy = np.asarray(xy, dtype=np.float64)
        k = int(round(max(elapsed_s, 0.0) / dt))
        pred = self.predict(xy, horizon_s=(n_steps + k) * dt, dt=dt, velocity=velocity,
                            sigma_margin=sigma_margin)
        if pred is not None and k:
            pred = {key: (v[k:] if isinstance(v, np.ndarray) else v) for key, v in pred.items()}
        if pred is None:
            # No timing data yet: follow the track at the current speed and lateral offset,
            # uncertainty = physical worst case.
            t = np.arange(n_steps + k + 1) * dt
            b0, s0, d0 = self.project(xy)
            v0, vd0 = self._track_velocity(b0, velocity)
            s = (s0 + v0 * t) % self.track_length
            b_lo, b_hi = self._borders(s)
            d = np.clip(d0, b_lo, b_hi)
            d[0] = d0
            sigma_s, lo, hi = self._physical_reach(t, s0, d0, v0, self.velocity_error, vd0, v0 * t, s)
            sigma_d = np.maximum(np.maximum(hi - d, d - lo), 0.0)
            m = self.measurement_std_m
            pred = {"t": t, "s": s, "d": d, "xy": self.sd_to_xy(s, d),
                    "region_lo": np.clip(lo - m, b_lo, b_hi), "region_hi": np.clip(hi + m, b_lo, b_hi),
                    "bound_s": sigma_s, "occ_lo": lo, "occ_hi": hi, "sigma_d_measured": np.zeros(len(t))}
            if total_sigma:
                sigma_s, sigma_d = np.hypot(sigma_s, m), np.hypot(sigma_d, m)
            pred = {key: v[k:] for key, v in pred.items()}
            pred["all_measured"] = False
            path, sigma_s, sigma_d = pred["xy"], sigma_s[k:], sigma_d[k:]
        else:
            path = pred["xy"]
            key = "" if total_sigma else "_driver"  # total = driver spread + LiDAR measurement error
            sigma_s, sigma_d = pred["sigma_s" + key], pred["sigma_d" + key]
        step = np.diff(path, axis=0)
        if np.linalg.norm(step, axis=1).max() < 1e-4:  # standing still: use raceline heading
            b, _, _ = self.project(xy)
            heading = np.full(len(path), np.arctan2(self.wp_tangent[b, 1], self.wp_tangent[b, 0]))
        else:
            heading = np.arctan2(step[:, 1], step[:, 0])
            heading = np.append(heading, heading[-1])
        return np.column_stack([path, heading, sigma_s, sigma_d]), pred

    def sd_to_xy(self, s: np.ndarray, d: np.ndarray) -> np.ndarray:
        L = self.track_length
        x = np.interp(s, self.wp_s, self.wp_xy[:, 0], period=L)
        y = np.interp(s, self.wp_s, self.wp_xy[:, 1], period=L)
        tx = np.interp(s, self.wp_s, self.wp_tangent[:, 0], period=L)
        ty = np.interp(s, self.wp_s, self.wp_tangent[:, 1], period=L)
        n = np.maximum(np.hypot(tx, ty), 1e-9)
        return np.stack([x - ty / n * d, y + tx / n * d], axis=1)

    # ------------------------------------------------------------------ #
    # Offline evaluation against ground truth
    # ------------------------------------------------------------------ #
    def evaluate(self, horizon_s: float = 2.0, dt: float = 0.04, every_s: float = 0.5,
                 min_time: float = 0.0) -> Optional[dict[str, np.ndarray]]:
        """For detections spaced ``every_s`` apart, predict with the table as it was at
        that moment (only past data) and compare with the simulated opponent's future.

        Also evaluates a constant-velocity baseline from the tracker velocity.
        """
        if not self._gt_log:
            return None
        gt = np.asarray(self._gt_log)
        gt_t = gt[:, 0]
        gt_xy = gt[:, 1:].reshape(len(gt), -1, 3)[:, :, :2]  # (T, n_opp, 2)
        log = self.log
        L = self.track_length
        res = {k: [] for k in ("t0", "laps", "e_s", "e_d", "e_xy", "e_cv", "sig_s", "sig_d")}
        last = -np.inf
        for row in log:
            t0 = row[_C["time"]]
            if t0 < min_time or t0 - last < every_s:
                continue
            j0 = int(np.searchsorted(gt_t, t0))
            j1 = int(np.searchsorted(gt_t, t0 + horizon_s + 1e-9))
            if j1 >= len(gt_t) or j1 - j0 < 2:
                continue
            xy0 = row[[_C["x"], _C["y"]]]
            k = int(np.argmin(np.linalg.norm(gt_xy[j0] - xy0, axis=1)))
            fut = gt_xy[j0:j1 + 1, k]
            if np.max(np.linalg.norm(np.diff(fut, axis=0), axis=1)) > 0.8:  # env reset / teleport
                continue
            pred = self.predict(xy0, horizon_s, dt, until=t0, velocity=row[[_C["vx"], _C["vy"]]])
            if pred is None:
                continue
            last = t0
            tg = gt_t[j0:j1 + 1] - t0
            gx = np.interp(pred["t"], tg, fut[:, 0])
            gy = np.interp(pred["t"], tg, fut[:, 1])
            proj = [self.project(np.array([a, b])) for a, b in zip(gx, gy)]
            gs = np.array([p[1] for p in proj]); gd = np.array([p[2] for p in proj])
            cv = xy0[None, :] + pred["t"][:, None] * row[[_C["vx"], _C["vy"]]][None, :]
            res["t0"].append(t0)
            res["laps"].append(int(self.bin_statistics(t0)["n_pace"].max()))
            res["e_s"].append(_wrap(pred["s"] - gs, L))
            res["e_d"].append(pred["d"] - gd)
            res["e_xy"].append(np.hypot(pred["xy"][:, 0] - gx, pred["xy"][:, 1] - gy))
            res["e_cv"].append(np.hypot(cv[:, 0] - gx, cv[:, 1] - gy))
            res["sig_s"].append(pred["sigma_s"]); res["sig_d"].append(pred["sigma_d"])
        if not res["t0"]:
            return None
        out = {k: np.asarray(v) for k, v in res.items()}
        out["t"] = np.arange(int(round(horizon_s / dt)) + 1) * dt
        return out

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    _PARAMS = ("min_track_hits", "new_pass_gap_s", "max_lateral_offset",
               "segment_gap_s", "segment_max_jump_m", "pace_window_m", "measurement_std_m",
               "accel_limit", "speed_limit", "velocity_error", "car_width", "drive_limit")

    def save(self, path: str) -> None:
        gt = np.asarray(self._gt_log, dtype=np.float64) if self._gt_log else np.zeros((0, 4))
        np.savez(
            path,
            log=np.asarray(self._log, dtype=np.float64).reshape(-1, len(LOG_COLUMNS)), log_columns=np.array(LOG_COLUMNS), gt_log=gt,
            wp_xy=self.wp_xy, wp_s=self.wp_s, d_left=self.d_left, d_right=self.d_right,
            **({} if self.wp_vx is None else {"wp_vx": self.wp_vx}),
            params=np.array([getattr(self, p) for p in self._PARAMS], dtype=np.float64),
            **{f"stat_{k}": v for k, v in self.bin_statistics().items()},
            lap_times=self.lap_time_samples(),
            **{f"rel_{k}": v for k, v in self.reliability().items()},
        )

    @classmethod
    def load(cls, path: str) -> "OpponentLookupTable":
        z = np.load(path)
        self = cls.__new__(cls)
        self._init_geometry(z["wp_s"], z["wp_xy"], *(z[k] if k in z.files else None for k in ("wp_vx", "d_left", "d_right")))
        self.stats_refresh_samples = 1
        self.accel_limit, self.speed_limit, self.velocity_error = 5.9, 10.0, 0.8  # older files
        self.car_width = 0.25
        self.drive_limit = None
        self.similarity_length_m, self.pool_weight, self.replay_length_m = 10.0, 2.0, 16.0
        self.speed_memory_s = 3.0
        for p, v in zip(cls._PARAMS, z["params"]):
            setattr(self, p, int(v) if p == "min_track_hits" else float(v))
        if self.drive_limit is None:  # older files
            self.drive_limit = self.accel_limit
        self.reset()
        assert list(z["log_columns"]) == list(LOG_COLUMNS), "log format changed"
        self._log = [tuple(r) for r in z["log"]]
        self._gt_log = [tuple(r) for r in z["gt_log"]]
        self.time = float(z["log"][-1, 0]) if len(z["log"]) else 0.0
        return self
