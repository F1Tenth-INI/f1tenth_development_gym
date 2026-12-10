from __future__ import annotations

from typing import Dict, Any

import numpy as np

from utilities.state_utilities import *  # indices like LINEAR_VEL_X_IDX, WP_KAPPA_IDX, etc.
from utilities.waypoint_utils import WP_KAPPA_IDX, WP_S_IDX, WP_VX_IDX

# Virtual-opponent features are gated to a local engagement radius. Ungated, they
# describe an opponent that is ~14 m away on average and leak its lap phase into
# every driving decision on the track.
VO_ENGAGE_RANGE_M = 8.0  # Example-36-oval* all trained at 8.0; 4.0 hides the opponent too late to set up a pass
VO_DLAT_CLIP_M = 4.0
VO_CLOSING_SPEED_CLIP_MS = 10.0
VO_FEATURES_PER_SLOT = 6
_VO_RANGE_EPS_M = 1e-3

# Tail layout after the VO block. Keep in sync with build_observation concatenate().
INCLUDE_LIDAR_FEATURES = True
OBS_IMU_FEATURES = 2
LIDAR_OBS_HISTORY_LEN = 3
_cached_features_after_vo: int | None = None


def n_obs_features_after_vo() -> int:
    """Count of features concatenated after the privileged VO block (lidar + imu)."""
    global _cached_features_after_vo
    if _cached_features_after_vo is not None:
        return _cached_features_after_vo
    after = OBS_IMU_FEATURES
    if INCLUDE_LIDAR_FEATURES:
        from utilities.lidar_utils import LidarHelper

        after += LIDAR_OBS_HISTORY_LEN * int(LidarHelper().processed_number_of_scans)
    _cached_features_after_vo = after
    return after


def _track_length_m(waypoints: np.ndarray) -> float:
    s = np.asarray(waypoints[:, WP_S_IDX], dtype=np.float64)
    if s.size < 2:
        return 0.0
    span = float(s[-1] - s[0])
    if span <= 0.0:
        return 0.0
    return span + float(s[-1] - s[-2])


def _signed_along_track_gap_m(
    waypoints: np.ndarray, ego_wp: int, opponent_wp: int, track_length_m: float
) -> float:
    """Raceline arclength from ego to opponent; positive = opponent ahead."""
    n = int(len(waypoints))
    if n == 0 or track_length_m <= 0.0:
        return 0.0
    s_ego = float(waypoints[int(ego_wp) % n, WP_S_IDX])
    s_opponent = float(waypoints[int(opponent_wp) % n, WP_S_IDX])
    gap = (s_opponent - s_ego) % track_length_m
    if gap > 0.5 * track_length_m:
        gap -= track_length_m
    return float(gap)


def _range_mask(range_m: np.ndarray | float) -> np.ndarray:
    """Linear fade to exactly 0 at VO_ENGAGE_RANGE_M (inverted Cartesian range)."""
    return np.clip(1.0 - np.asarray(range_m, dtype=np.float32) / VO_ENGAGE_RANGE_M, 0.0, 1.0)


def _radial_closing_speed_ms(
    forward_m: float,
    left_m: float,
    heading_rel: float,
    opp_vx_body: float,
    ego_vx: float,
    ego_vy: float,
) -> float:
    """Positive when ego and opponent are approaching (minus range-rate)."""
    range_m = float(np.hypot(forward_m, left_m))
    if range_m < _VO_RANGE_EPS_M:
        return 0.0
    opp_fwd_ego = opp_vx_body * float(np.cos(heading_rel))
    opp_left_ego = opp_vx_body * float(np.sin(heading_rel))
    v_rel_fwd = opp_fwd_ego - ego_vx
    v_rel_left = opp_left_ego - ego_vy
    return -float(forward_m * v_rel_fwd + left_m * v_rel_left) / range_m


def _virtual_opponent_features(
    vo_states: np.ndarray, super_obs: Dict[str, np.ndarray]
) -> np.ndarray:
    """Per slot: [mask, ahead/behind, lateral, closing, cos dpsi, sin dpsi].

    mask is inverted Cartesian range. ahead/behind is sign(along-track gap)*mask
    so contact does not collapse to the empty-slot value. Every entry is
    multiplied by the same mask: beyond the engagement radius == no opponent.
    """
    n_slots = int(vo_states.shape[0])
    features = np.zeros((n_slots, VO_FEATURES_PER_SLOT), dtype=np.float32)

    waypoints = np.asarray(
        super_obs.get("waypoints", np.zeros((0, WP_S_IDX + 1))), dtype=np.float32
    )
    opponent_wps = np.asarray(
        super_obs.get("virtual_opponent_waypoint_indices", []), dtype=np.int64
    ).reshape(-1)
    ego_wp = int(super_obs.get("ego_waypoint_index", -1))
    car_state = np.asarray(super_obs["car_state"], dtype=np.float32)
    ego_vx = float(car_state[LINEAR_VEL_X_IDX])
    ego_vy = float(car_state[LINEAR_VEL_Y_IDX])
    track_length_m = _track_length_m(waypoints)

    for slot in range(n_slots):
        if float(vo_states[slot, 0]) < 0.5:
            continue

        forward_m = float(vo_states[slot, 1])
        left_m = float(vo_states[slot, 2])
        mask = float(_range_mask(np.hypot(forward_m, left_m)))
        if mask <= 0.0:
            continue

        heading_rel = float(vo_states[slot, 3])
        closing_ms = _radial_closing_speed_ms(
            forward_m,
            left_m,
            heading_rel,
            float(vo_states[slot, 4]),
            ego_vx,
            ego_vy,
        )

        # Ego-frame "forward" only agrees with along-track order on straights.
        ds_m = forward_m
        if (
            slot < opponent_wps.size
            and opponent_wps[slot] >= 0
            and ego_wp >= 0
            and track_length_m > 0.0
        ):
            ds_m = _signed_along_track_gap_m(
                waypoints, ego_wp, int(opponent_wps[slot]), track_length_m
            )

        features[slot] = (
            mask,
            mask * float(np.sign(ds_m)),
            mask * np.clip(left_m, -VO_DLAT_CLIP_M, VO_DLAT_CLIP_M) / VO_DLAT_CLIP_M,
            mask
            * np.clip(closing_ms, -VO_CLOSING_SPEED_CLIP_MS, VO_CLOSING_SPEED_CLIP_MS)
            / VO_CLOSING_SPEED_CLIP_MS,
            mask * np.cos(heading_rel),
            mask * np.sin(heading_rel),
        )

    return features.reshape(-1)


def _virtual_opponent_history_features(vo_history: np.ndarray) -> np.ndarray:
    """Same gate on the (H, N, 5) history; ego-frame offsets, no along-track gap."""
    hist = np.asarray(vo_history, dtype=np.float32)
    if hist.ndim != 3 or hist.size == 0 or hist.shape[2] < 5:
        return np.zeros(0, dtype=np.float32)

    mask = np.where(
        hist[:, :, 0] >= 0.5, _range_mask(np.hypot(hist[:, :, 1], hist[:, :, 2])), 0.0
    ).astype(np.float32)
    stacked = np.stack(
        [
            mask,
            mask * np.sign(hist[:, :, 1]),
            mask * np.clip(hist[:, :, 2], -VO_DLAT_CLIP_M, VO_DLAT_CLIP_M) / VO_DLAT_CLIP_M,
            mask * np.cos(hist[:, :, 3]),
            mask * np.sin(hist[:, :, 3]),
        ],
        axis=-1,
    )
    return stacked.reshape(-1).astype(np.float32)


def build_observation(super_obs: Dict[str, np.ndarray], planner: Any = None) -> np.ndarray:
    """
    Default observation builder *template*.

    This file is the source that `learner_server.py` copies into each model's:
      `TrainingLite/rl_racing/models/<model_name>/client/observation_builder.py`
    """

    next_waypoints = super_obs["next_waypoints"].astype(np.float32)
    state_history_len = 1
    state_history = super_obs["state_history"].astype(np.float32)
    state_indices = [
        LINEAR_VEL_X_IDX,
        LINEAR_VEL_Y_IDX,
        ANGULAR_VEL_Z_IDX,
        STEERING_ANGLE_IDX,
    ]
    state_slice = state_history[-state_history_len:, state_indices]
    if state_slice.shape[0] < state_history_len:
        pad = np.zeros(
            (state_history_len - state_slice.shape[0], len(state_indices)),
            dtype=np.float32,
        )
        state_slice = np.concatenate([pad, state_slice], axis=0)
    state_features = state_slice.reshape(-1).astype(np.float32)
    last_actions = super_obs["last_actions"].astype(np.float32)

    curvatures = super_obs["next_waypoints"][:, WP_KAPPA_IDX].astype(np.float32)
     # Fit κ(s) ≈ c_n s^n + ... + c_1 s + c_0 over look-ahead, feed coeffs instead of raw κ.
    curvature_poly_degree = 3
    kappa = next_waypoints[:, WP_KAPPA_IDX].astype(np.float64)
    n_kappa = int(kappa.shape[0])
    if n_kappa >= curvature_poly_degree + 1:
        s_norm = np.linspace(0.0, 1.0, n_kappa, dtype=np.float64)
        curvature_coeffs = np.polyfit(s_norm, kappa, curvature_poly_degree).astype(np.float32)
    else:
        curvature_coeffs = np.zeros(curvature_poly_degree + 1, dtype=np.float32)
        
    # Raceline corridor: waypoint positions offset by WP_D_LEFT / WP_D_RIGHT.
    # Not lidar — an opponent on track does not move these points.
    border_points = super_obs["border_points"].astype(np.float32)
    border_points_left, border_points_right = border_points
    border_points_left = border_points_left[::3]
    border_points_right = border_points_right[::3]
    border_points = np.concatenate(
        [border_points_left.flatten(), border_points_right.flatten()]
    )

    _, d, e, _ = super_obs["frenet_coordinates"].astype(np.float32)
    d = np.atleast_1d(d).astype(np.float32)
    e = np.atleast_1d(e).astype(np.float32)

    target_speeds = next_waypoints[:, WP_VX_IDX].astype(np.float32)
    target_speeds = target_speeds[::5]

    pp_action = super_obs["pp_action"].astype(np.float32)

    lidar_history_len = LIDAR_OBS_HISTORY_LEN
    lidar_history_stride = 5  # 1 = consecutive frames; m>1 = latest, m steps ago, 2m ago, ...
    # stride = 4, len = 5 → scans at 16, 12, 8, 4, 0 steps back from lates
    
    lidar_history = super_obs["lidar_history"].astype(np.float32)
    n_rows, n_beams = lidar_history.shape
    lidar_frames = []
    for i in range(lidar_history_len):
        steps_back = (lidar_history_len - 1 - i) * lidar_history_stride
        idx = n_rows - 1 - steps_back
        if idx >= 0:
            lidar_frames.append(lidar_history[idx])
        else:
            lidar_frames.append(np.zeros(n_beams, dtype=np.float32))
    lidar_features = np.stack(lidar_frames, axis=0).reshape(-1).astype(np.float32)

    motor_angular_velocity = np.asarray(
        super_obs["motor_sensors"]["motor_angular_velocity"], dtype=np.float32
    ).reshape(-1)
    imu_x = np.asarray(super_obs["imu"]["imu_a_x"], dtype=np.float32).reshape(-1)
    imu_y = np.asarray(super_obs["imu"]["imu_a_y"], dtype=np.float32).reshape(-1)


    # Privileged opponent state (virtual replay or physics cars), raw layout per opponent:
    # present, forward, left, heading_rel, vx_body [m/s].
    # Padded to NUMBER_OF_OPPONENTS (at least one zero slot when none spawned).
    vo_states = np.asarray(
        super_obs.get("virtual_opponent_states", np.zeros((1, 5), dtype=np.float32)),
        dtype=np.float32,
    )
    if vo_states.ndim == 1:
        vo_states = vo_states.reshape(1, -1)
    vo_features = _virtual_opponent_features(vo_states, super_obs)

    vo_history_features = _virtual_opponent_history_features(
        super_obs.get("virtual_opponent_history", np.zeros((0, 1, 5), dtype=np.float32))
    )


    lap_fraction = float(super_obs["lap_fraction"])
    along_track_progress = float(super_obs["along_track_progress"])
    lap_finished = float(super_obs["lap_finished"])
    lap_time_s = float(super_obs["lap_time"])

    obs = np.concatenate(
        [
            np.tile(np.array([0.1, 1.0, 0.3, 2.5], dtype=np.float32), state_history_len) * state_features,
            1.0 * curvatures,
            # 1.0 * curvature_coeffs,
            0.1* border_points,
            1.0 * last_actions,
            1.0 * np.concatenate([d, e]),
            0.1 * target_speeds,
            [1.0, 0.1] * pp_action,
            # 1.0 * vo_features,
            # 1.0 * vo_history_features,
            # *( [0.1 * lidar_features] if INCLUDE_LIDAR_FEATURES else [] ),
            # 1/10000 * motor_angular_velocity,
            # 0.2 * imu_x,
            # 0.2 * imu_y,
            # [1.0 * lap_fraction],
            # [1.0 * along_track_progress],
            # [1.0 * lap_finished],
            # [0.01 * lap_time_s],
        ]
    ).astype(np.float32)

    return obs
