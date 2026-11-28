"""Curvilinear (Frenet) transform and GP features/targets for the opponent predictor (Zhu et al., arXiv 2204.12533, Sec. III-A/B).

This part of the code was vibe-coded, so take it with a grain of salt.

Notation (opp = opponent, ego = our car), relative to the map's raceline:
    C(z) = [s, e_y, e_phi, v_x, v_y, omega]   curvilinear state [m, m, rad, m/s, m/s, rad/s]
    x = [ds, de_y, e_y_opp, e_phi_opp, v_x_opp, omega_opp, e_phi_ego, v_x_ego,
         kappa(s_opp + delta), ..., kappa(s_opp + V*delta) (, d_left_opp, d_right_opp)]
        ds = s_ego - s_opp (wrapped to [-L/2, L/2)), de_y = e_y_ego - e_y_opp
    y = C(z_opp(k+m)) - C(z_opp(k))           one-step difference, m = stride in control steps

The paper uses the centerline; any smooth closed reference works if training and prediction use the same one.
"""
import json
import os

import numpy as np
import pandas as pd

from utilities.state_utilities import (
    ANGULAR_VEL_Z_IDX,
    LINEAR_VEL_X_IDX,
    LINEAR_VEL_Y_IDX,
    POSE_THETA_IDX,
    POSE_X_IDX,
    POSE_Y_IDX,
)

CURVILINEAR_NAMES = ["s", "e_y", "e_phi", "v_x", "v_y", "omega"]


def wrap_angle(a):
    return (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi


def wrap_progress(ds, length):
    """Wrap a progress difference into [-L/2, L/2) (handles the start/finish line)."""
    return (np.asarray(ds) + 0.5 * length) % length - 0.5 * length


class Raceline:
    """Closed reference line with projection (global -> Frenet) and the inverse."""

    def __init__(self, map_name, reverse=False, maps_root=os.path.join("utilities", "maps")):
        suffix = "_wp_reverse.csv" if reverse else "_wp.csv"
        path = os.path.join(maps_root, map_name, map_name + suffix)
        df = pd.read_csv(path, comment="#")
        required = ["x_m", "y_m", "kappa_radpm", "d_right_iqp", "d_left_iqp"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"{path}: missing columns {missing} (regenerate the waypoints)")

        self.map_name = map_name
        xy = df[["x_m", "y_m"]].to_numpy(np.float64)
        # The raceline files repeat the first point at the end to close the loop; drop
        # that and any other zero-length step so every segment has a direction.
        step = np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1)
        keep = step > 1e-9
        self.xy = xy[keep]                                                  # (M, 2) vertices
        self.kappa = df["kappa_radpm"].to_numpy(np.float64)[keep]
        self.d_left = df["d_left_iqp"].to_numpy(np.float64)[keep]
        self.d_right = df["d_right_iqp"].to_numpy(np.float64)[keep]

        # Closed polyline: segment i goes from vertex i to vertex i+1 (mod M).
        self.seg = np.roll(self.xy, -1, axis=0) - self.xy                  # (M, 2)
        self.seg_len = np.linalg.norm(self.seg, axis=1)
        self.seg_unit = self.seg / self.seg_len[:, None]
        self.s_vertex = np.concatenate([[0.0], np.cumsum(self.seg_len)[:-1]])  # arc length at each vertex
        self.length = float(np.sum(self.seg_len))

        # Smooth frame: unit tangents at the vertices (mean of the adjacent segment
        # directions), blended linearly along each segment. Projecting with this
        # continuous tangent/normal field makes s, e_y and e_phi continuous in the car
        # position (a plain polyline projection stalls/jumps by a few cm at every
        # vertex, which shows up as noise in the one-step targets).
        prev_unit = np.roll(self.seg_unit, 1, axis=0)
        tangent = self.seg_unit + prev_unit
        self.vertex_tangent = tangent / np.linalg.norm(tangent, axis=1, keepdims=True)

        # Periodic interpolation grid (vertex 0 repeated at s = L).
        self._s_grid = np.append(self.s_vertex, self.length)

    # ---------------------------------------------------------------- lookups
    def _periodic(self, values, s):
        return np.interp(np.mod(s, self.length), self._s_grid, np.append(values, values[0]))

    def curvature_at(self, s):
        return self._periodic(self.kappa, s)

    def width_at(self, s):
        """(d_left, d_right) from the reference line to the track borders at progress s."""
        return self._periodic(self.d_left, s), self._periodic(self.d_right, s)

    def _segment_and_t(self, s):
        s = np.mod(np.asarray(s, dtype=np.float64), self.length)
        i = np.clip(np.searchsorted(self.s_vertex, s, side="right") - 1, 0, len(self.xy) - 1)
        return i, (s - self.s_vertex[i]) / self.seg_len[i]

    def _frame(self, i, t):
        """Point on the line, unit tangent and unit left normal at (segment i, fraction t)."""
        t = np.asarray(t, dtype=np.float64)
        point = self.xy[i] + t[..., None] * self.seg[i]
        tangent = (1.0 - t)[..., None] * self.vertex_tangent[i] + t[..., None] * self.vertex_tangent[(i + 1) % len(self.xy)]
        tangent /= np.linalg.norm(tangent, axis=-1, keepdims=True)
        normal = np.stack([-tangent[..., 1], tangent[..., 0]], axis=-1)
        return point, tangent, normal

    def heading_at(self, s):
        i, t = self._segment_and_t(s)
        _, tangent, _ = self._frame(i, t)
        return np.arctan2(tangent[..., 1], tangent[..., 0])

    # ---------------------------------------------------------------- transforms
    def _solve_t(self, q, i):
        """t in segment i such that q - P(t) is orthogonal to the blended tangent T(t).

        f(t) = (q - P0 - t*seg) . (T0 + t*(T1 - T0)) = a + b t + c t^2.
        Returns t (nan if no root in [0, 1])."""
        r = q - self.xy[i]
        T0 = self.vertex_tangent[i]
        dT = self.vertex_tangent[(i + 1) % len(self.xy)] - T0
        seg = self.seg[i]
        a = np.sum(r * T0, axis=-1)
        b = np.sum(r * dT, axis=-1) - np.sum(seg * T0, axis=-1)
        c = -np.sum(seg * dT, axis=-1)
        t_lin = -a / np.where(np.abs(b) > 1e-15, b, 1e-15)
        disc = np.maximum(b * b - 4.0 * a * c, 0.0)
        sq = np.sqrt(disc)
        safe_c = np.where(np.abs(c) > 1e-12, c, 1.0)
        r1, r2 = (-b + sq) / (2.0 * safe_c), (-b - sq) / (2.0 * safe_c)
        # the physically relevant root is the one closest to the straight-segment solution
        t_quad = np.where(np.abs(r1 - t_lin) < np.abs(r2 - t_lin), r1, r2)
        t = np.where(np.abs(c) > 1e-12, t_quad, t_lin)
        eps = 1e-9
        return np.where((t >= -eps) & (t <= 1.0 + eps), np.clip(t, 0.0, 1.0), np.nan)

    def project(self, xy, heading, chunk=1024):
        """Global positions (N, 2) and headings (N,) -> s, e_y (left +), e_phi."""
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        M = len(self.xy)
        s = np.empty(len(xy))
        e_y = np.empty(len(xy))
        for a in range(0, len(xy), chunk):
            q = xy[a:a + chunk]
            n = len(q)
            # 1) nearest segment of the polyline (coarse)
            d = q[:, None, :] - self.xy[None, :, :]                                  # (n, M, 2)
            t = np.clip(np.einsum("nmk,mk->nm", d, self.seg) / self.seg_len ** 2, 0.0, 1.0)
            foot = self.xy[None] + t[..., None] * self.seg[None]
            j = np.argmin(np.sum((q[:, None, :] - foot) ** 2, axis=-1), axis=1)
            t_coarse = t[np.arange(n), j]
            # 2) smooth projection on that segment or a neighbour (the root can sit next door)
            best_t, best_i, best_d = t_coarse.copy(), j.copy(), np.full(n, np.inf)
            for offset in (0, -1, 1):
                i = (j + offset) % M
                ti = self._solve_t(q, i)
                ok = ~np.isnan(ti)
                p, _, _ = self._frame(i, np.where(ok, ti, 0.0))
                dist = np.where(ok, np.sum((q - p) ** 2, axis=-1), np.inf)
                better = dist < best_d
                best_t[better], best_i[better], best_d[better] = ti[better], i[better], dist[better]
            p, _, normal = self._frame(best_i, best_t)
            s[a:a + chunk] = self.s_vertex[best_i] + best_t * self.seg_len[best_i]
            e_y[a:a + chunk] = np.sum((q - p) * normal, axis=-1)
        s = np.mod(s, self.length)
        e_phi = wrap_angle(np.asarray(heading, dtype=np.float64).reshape(-1) - self.heading_at(s))
        return s, e_y, e_phi

    def to_global(self, s, e_y, e_phi=None):
        """Exact inverse of project(): (s, e_y[, e_phi]) -> x, y[, phi]."""
        i, t = self._segment_and_t(s)
        point, tangent, normal = self._frame(i, t)
        p = point + np.asarray(e_y, dtype=np.float64)[..., None] * normal
        if e_phi is None:
            return p[..., 0], p[..., 1]
        heading = np.arctan2(tangent[..., 1], tangent[..., 0])
        return p[..., 0], p[..., 1], wrap_angle(heading + e_phi)

    def curvilinear_states(self, states):
        """Car states (..., n_state) in the simulator layout -> C(z) (..., 6)."""
        states = np.asarray(states, dtype=np.float64)
        flat = states.reshape(-1, states.shape[-1])
        s, e_y, e_phi = self.project(flat[:, [POSE_X_IDX, POSE_Y_IDX]], flat[:, POSE_THETA_IDX])
        out = np.stack([s, e_y, e_phi,
                        flat[:, LINEAR_VEL_X_IDX], flat[:, LINEAR_VEL_Y_IDX], flat[:, ANGULAR_VEL_Z_IDX]], axis=-1)
        return out.reshape(states.shape[:-1] + (6,))


def feature_names(V, include_width=False):
    names = ["ds", "de_y", "e_y_opp", "e_phi_opp", "v_x_opp", "omega_opp", "e_phi_ego", "v_x_ego"]
    names += [f"kappa_{i}" for i in range(1, V + 1)]
    if include_width:
        names += ["d_left_opp", "d_right_opp"]
    return names


def target_names():
    return ["d_" + n for n in CURVILINEAR_NAMES]


def make_features(c_ego, c_opp, raceline, V, delta, include_width=False):
    """Features x from curvilinear ego/opponent states (..., 6) -> (..., n_features)."""
    s_ego, ey_ego, ephi_ego, vx_ego = c_ego[..., 0], c_ego[..., 1], c_ego[..., 2], c_ego[..., 3]
    s_opp, ey_opp, ephi_opp, vx_opp, om_opp = (c_opp[..., 0], c_opp[..., 1], c_opp[..., 2],
                                              c_opp[..., 3], c_opp[..., 5])
    cols = [
        wrap_progress(s_ego - s_opp, raceline.length),
        ey_ego - ey_opp,
        ey_opp, ephi_opp, vx_opp, om_opp,
        ephi_ego, vx_ego,
    ]
    cols += [raceline.curvature_at(s_opp + i * delta) for i in range(1, V + 1)]
    if include_width:
        d_left, d_right = raceline.width_at(s_opp)
        cols += [d_left, d_right]
    return np.stack(cols, axis=-1)


def make_targets(c_now, c_next, raceline):
    """y = C(z_{k+m}) - C(z_k), with progress and heading differences wrapped."""
    y = c_next - c_now
    y[..., 0] = wrap_progress(y[..., 0], raceline.length)
    y[..., 2] = wrap_angle(y[..., 2])
    return y


def apply_step(c_now, y, raceline):
    """Inverse of make_targets (Eq. 12 without C^-1): C(z_{k+1}) = C(z_k) + y, progress wrapped to [0, L)."""
    c_next = c_now + y
    c_next[..., 0] = np.mod(c_next[..., 0], raceline.length)
    c_next[..., 2] = wrap_angle(c_next[..., 2])
    return c_next


def load_trajectory(path):
    """Trajectory file from run/collect_gp_data.py -> dict of arrays plus parsed "meta" (episode_info is dropped)."""
    data = np.load(path, allow_pickle=False)
    traj = {k: data[k] for k in data.files if k not in ("meta", "episode_info")}
    traj["meta"] = json.loads(str(data["meta"]))
    return traj


def pairs_from_trajectory(traj, raceline, stride=1, V=5, delta=1.0, skip_start=3, include_width=False):
    """All valid (x, y) pairs of one trajectory file, for every opponent.

    A pair (k, k+stride) is kept if both steps are consecutive in one episode, step k >= skip_start
    (skips the standing start and zero-filled delay buffer), and neither the ego nor this opponent
    collides anywhere in [k, k+stride].

    Returns:
        Dict of arrays X, Y, episode, k, opponent (one row per pair), or None if there is no valid pair.
    """
    states = traj["states"]                                  # (T, n_agents, n_state)
    episode, step, collision = traj["episode"], traj["step"], traj["collision"]
    T, n_agents = states.shape[:2]
    if T <= stride or n_agents < 2:
        return None

    C = raceline.curvilinear_states(states)                  # (T, n_agents, 6)
    k = np.arange(T - stride)
    valid = (episode[k] == episode[k + stride]) & (step[k + stride] - step[k] == stride) & (step[k] >= skip_start)

    # collision anywhere in [k, k+stride] via cumulative sums
    csum = np.vstack([np.zeros((1, n_agents)), np.cumsum(collision.astype(np.int64), axis=0)])
    hits = csum[k + stride + 1] - csum[k]                    # (len(k), n_agents)

    out = {"X": [], "Y": [], "episode": [], "k": [], "opponent": []}
    for j in range(1, n_agents):
        keep = valid & (hits[:, 0] == 0) & (hits[:, j] == 0)
        kk = k[keep]
        if len(kk) == 0:
            continue
        out["X"].append(make_features(C[kk, 0], C[kk, j], raceline, V, delta, include_width))
        out["Y"].append(make_targets(C[kk, j], C[kk + stride, j], raceline))
        out["episode"].append(episode[kk])
        out["k"].append(kk)
        out["opponent"].append(np.full(len(kk), j))
    if not out["X"]:
        return None
    return {key: np.concatenate(val) for key, val in out.items()}
