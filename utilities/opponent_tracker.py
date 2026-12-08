"""Detect and track opponents (real or virtual) from the ego lidar scan.

Both physically-simulated opponents and the lightweight "virtual opponents"
(see ``utilities/virtual_opponents.py``) appear identically in the ego lidar
scan, so this module works purely from the lidar return (every beam, no
decimation).

Pipeline (one call to :meth:`OpponentTracker.update`):

1. **Self-hit / artifact gate.** Returns closer than ``min_range`` and beams
   beyond ``max_beam_angle`` are dropped: on the physical car the outermost
   beams (about +-128..135 deg) hit the car's own chassis at about 0.1 m, and
   without this gate they form a permanent phantom opponent on top of the ego.
   A shadow filter removes "veiling" points (mixed returns along a beam at a
   range discontinuity), which otherwise appear as small objects next to the
   ego at the edge of the chassis occlusion.
2. **Coarse search.** Keep hits that do not belong to the static scene: inside
   the track corridor (waypoint borders minus ``wall_margin``) and, if a static
   map is loaded, at least ``map_margin`` away from any non-free map cell.
   Cluster these by angular / spatial adjacency into *seeds*.
3. **Fine evaluation.** Around every seed, gather *all* valid hits within
   ``fine_radius`` that pass a much looser static-scene filter
   (``fine_wall_margin``, ``fine_map_margin``) and are connected (by beam
   adjacency) to the seed. This recovers opponent points that the coarse wall
   margin cut away (opponent close to a wall) and joins clusters that belong to
   the same car (split by dropouts or a partly occluded body). Seeds closer
   than ``merge_distance`` are merged.
4. **Box fit.** Fit a rectangle to each candidate (search-based L-shape fit,
   closeness criterion) to get the body axis, then place a box with the known
   opponent size behind the visible faces. This yields the body *centre*
   (the raw centroid is biased towards the ego) and the *heading*.
5. **Tracking.** Constant-velocity Kalman filter per track, nearest-neighbour
   association on the predicted position, speed cap and suppression of
   duplicate tracks on the same body. A lost track coasts along the track
   direction, at most ``max_missed`` steps and never longer than it was seen
   (short-lived clutter disappears quickly). The heading's 90/180 deg
   ambiguity is resolved with the track's velocity, its previous heading, or
   the raceline direction.
6. **Existence confidence.** Each track carries a log-odds score: detections
   raise it, misses lower it, and net movement over the last second raises it
   further (static clutter does not move; a standing opponent is still
   reported, only a few frames later). A track is reported once it has
   ``confirm_hits`` hits and ``confidence >= min_confidence``.

The result is a list of confirmed :class:`OpponentTrack` objects carrying the
opponent's position relative to the ego car (longitudinal / lateral / range /
bearing), its global position, velocity and heading.
"""

from __future__ import annotations

import os
from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from numba import njit

# Per-step feature vector for the single closest opponent (ego frame):
# [present, forward, left, range, bearing, speed, rel_vel_forward, rel_vel_left]
NEAREST_OPPONENT_FEATURE_SIZE = 8

from utilities.lidar_utils import (
    get_points_from_ranges,
    transform_points_from_car_to_global,
    get_lidar_offset_x,
)
from utilities.state_utilities import (
    LINEAR_VEL_X_IDX,
    LINEAR_VEL_Y_IDX,
    POSE_THETA_COS_IDX,
    POSE_THETA_SIN_IDX,
    POSE_X_IDX,
    POSE_Y_IDX,
)
from utilities.waypoint_utils import (
    WP_D_LEFT_IDX,
    WP_D_RIGHT_IDX,
    WP_PSI_IDX,
    WP_X_IDX,
    WP_Y_IDX,
)


def _wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


@dataclass
class OpponentDetection:
    """A single-frame opponent detection (a fitted box around lidar points)."""

    position_global: np.ndarray  # (2,) estimated body centre in map coordinates [x, y]
    position_relative: np.ndarray  # (2,) in ego frame [forward, left]
    distance: float  # range from ego origin to centre [m]
    bearing: float  # angle to centre in ego frame [rad], 0 = straight ahead
    size: float  # cluster extent (bounding-box diagonal) [m]
    num_points: int  # number of lidar points in the cluster
    centroid_global: Optional[np.ndarray] = None  # (2,) raw point centroid
    # Box hypotheses: (yaw, centre_xy) with the body length along yaw. Four
    # entries (axis, +90, +180, +270 deg); the tracker picks one.
    yaw_candidates: Optional[np.ndarray] = None  # (4,)
    centre_candidates: Optional[np.ndarray] = None  # (4, 2)
    yaw: float = float("nan")  # chosen heading [rad], NaN if not resolved
    prior_yaw: float = float("nan")  # raceline heading near the detection


@dataclass
class OpponentTrack:
    """A tracked opponent, persisting across frames with a velocity estimate."""

    track_id: int
    position_global: np.ndarray  # (2,) filtered map position (body centre)
    velocity_global: np.ndarray  # (2,) estimated map-frame velocity [m/s]
    position_relative: np.ndarray  # (2,) in ego frame [forward, left]
    distance: float
    bearing: float
    size: float
    num_points: int
    hits: int = 1  # number of frames this track has been associated
    missed: int = 0  # consecutive frames without an associated detection
    last_global: np.ndarray = field(default=None, repr=False)
    yaw: float = float("nan")  # global heading [rad]; NaN until first box fit
    covariance: np.ndarray = field(default=None, repr=False)  # (4, 4) KF covariance
    confirmed: bool = False
    # Existence evidence in log-odds (see OpponentTracker._existence_*).
    log_odds: float = 0.0
    # (time [s], position) of associated detections, for the motion cue.
    observed: deque = field(default_factory=lambda: deque(maxlen=64), repr=False)
    # Net movement over the last motion_window: 0 (static) .. 1 (clearly moving).
    motion: float = 0.0
    # Moving opponent vs. standing object (static obstacle), with hysteresis:
    # becomes True at motion >= 0.5, False again only once motion drops to 0.
    is_moving: bool = False

    @property
    def speed(self) -> float:
        return float(np.linalg.norm(self.velocity_global))

    @property
    def confidence(self) -> float:
        """Probability in [0, 1] that this track is a real opponent."""
        return float(1.0 / (1.0 + np.exp(-self.log_odds)))


def _to_car_frame(points_global: np.ndarray, car_state: np.ndarray) -> np.ndarray:
    """Transform (N, 2) map points into the ego frame [forward, left]."""
    c = float(car_state[POSE_THETA_COS_IDX])
    s = float(car_state[POSE_THETA_SIN_IDX])
    dx = points_global[:, 0] - float(car_state[POSE_X_IDX])
    dy = points_global[:, 1] - float(car_state[POSE_Y_IDX])
    forward = dx * c + dy * s
    left = -dx * s + dy * c
    return np.column_stack((forward, left))


class StaticMapDistance:
    """Distance [m] from any map point to the nearest non-free map cell.

    Built from an occupancy image (ROS map_server convention). A cell counts as
    free only if its pixel value is >= ``free_pixel_threshold`` (white); occupied
    and unknown cells are both treated as static scene.
    """

    def __init__(self, free_mask: np.ndarray, resolution: float, origin_xy):
        from scipy import ndimage

        # free_mask: (H, W) bool, row 0 = lowest y (already flipped)
        self.resolution = float(resolution)
        self.origin = np.asarray(origin_xy[:2], dtype=np.float64)
        self.height, self.width = free_mask.shape
        self.dist = (
            ndimage.distance_transform_edt(free_mask).astype(np.float32) * self.resolution
        )

    @classmethod
    def from_occupancy_grid(cls, data: np.ndarray, resolution: float, origin_xy):
        """From a ROS OccupancyGrid data array (H, W): 0 = free, -1/100 = not free."""
        return cls(np.asarray(data) == 0, resolution, origin_xy)

    @classmethod
    def from_yaml(cls, yaml_path: str, free_pixel_threshold: int = 250):
        import yaml
        from PIL import Image

        from utilities.map_scale import scale_map_metadata

        with open(yaml_path, "r") as f:
            meta = scale_map_metadata(yaml.safe_load(f))
        image_name = meta.get("image") or (os.path.splitext(os.path.basename(yaml_path))[0] + ".png")
        image_path = os.path.join(os.path.dirname(yaml_path), image_name)
        img = np.array(Image.open(image_path).convert("L").transpose(Image.FLIP_TOP_BOTTOM))
        if int(meta.get("negate", 0)):
            img = 255 - img
        return cls(img >= int(free_pixel_threshold), meta["resolution"], meta["origin"])

    def distance(self, points: np.ndarray) -> np.ndarray:
        """(N,) distance to static scene; 0 outside the map."""
        ix = np.floor((points[:, 0] - self.origin[0]) / self.resolution).astype(np.int64)
        iy = np.floor((points[:, 1] - self.origin[1]) / self.resolution).astype(np.int64)
        ok = (ix >= 0) & (ix < self.width) & (iy >= 0) & (iy < self.height)
        out = np.zeros(points.shape[0], dtype=np.float32)
        out[ok] = self.dist[iy[ok], ix[ok]]
        return out


class OpponentTracker:
    """Find lidar returns that do not belong to the track, fit boxes, track them."""

    def __init__(
        self,
        *,
        dt: float = 0.02,
        wall_margin: float = 0.30,
        max_range: float = 8.0,
        min_range: float = 0.40,
        cluster_gap: float = 0.40,
        cluster_angular_gap_deg: float = 3.0,
        min_points: int = 2,
        min_size: float = 0.0,
        max_size: float = 1.5,
        gating_distance: float = 1.0,
        max_missed: int = 5,
        velocity_smoothing: float = 0.5,  # kept for backwards compatibility (unused)
        history_len: int = 5,
        # --- coarse/fine search ---
        static_map: Optional[StaticMapDistance] = None,
        map_margin: float = 0.25,
        fine_wall_margin: float = 0.05,
        fine_map_margin: float = 0.08,
        fine_radius: Optional[float] = None,
        merge_distance: Optional[float] = None,
        max_beam_angle_deg: float = 125.0,
        shadow_angle_deg: float = 8.0,
        # --- opponent body ---
        opponent_length: float = 0.58,
        opponent_width: float = 0.31,
        lidar_offset_x: Optional[float] = None,
        # --- tracking ---
        confirm_hits: int = 3,
        max_speed: float = 10.0,
        accel_noise: float = 6.0,
        measurement_noise: float = 0.08,
        # --- existence confidence (log-odds evidence per frame) ---
        min_confidence: float = 0.6,
        prior_log_odds: float = -1.0,
        hit_log_odds: float = 0.35,
        motion_log_odds: float = 0.45,
        miss_log_odds: float = -0.4,
        motion_window: float = 1.0,
        motion_min_displacement: float = 0.15,
        motion_full_displacement: float = 0.5,
    ):
        self.dt = float(dt)
        self.wall_margin = float(wall_margin)
        self.max_range = float(max_range)
        self.min_range = float(min_range)
        self.cluster_gap = float(cluster_gap)
        self.cluster_angular_gap_rad = float(np.deg2rad(cluster_angular_gap_deg))
        self.min_points = int(min_points)
        self.min_size = float(min_size)
        self.max_size = float(max_size)
        self.gating_distance = float(gating_distance)
        self.max_missed = int(max_missed)
        self.history_len = max(1, int(history_len))

        self.static_map = static_map
        self.map_margin = float(map_margin)
        self.fine_wall_margin = float(fine_wall_margin)
        self.fine_map_margin = float(fine_map_margin)
        self.opponent_length = float(opponent_length)
        self.opponent_width = float(opponent_width)
        half_diag = 0.5 * float(np.hypot(self.opponent_length, self.opponent_width))
        self.fine_radius = float(fine_radius) if fine_radius is not None else max(half_diag, 0.33) + 0.15
        self.merge_distance = (
            float(merge_distance) if merge_distance is not None else 0.5
        )
        self.max_beam_angle = float(np.deg2rad(max_beam_angle_deg))
        self.shadow_angle = float(np.deg2rad(shadow_angle_deg))
        self.lidar_offset_x = (
            float(lidar_offset_x) if lidar_offset_x is not None else float(get_lidar_offset_x())
        )

        self.confirm_hits = max(1, int(confirm_hits))
        self.max_speed = float(max_speed)
        self.accel_noise = float(accel_noise)
        self.measurement_noise = float(measurement_noise)
        self._waypoints: Optional[np.ndarray] = None

        # Existence confidence. Every associated detection adds hit_log_odds,
        # plus up to motion_log_odds when the track has moved over the last
        # motion_window seconds (static clutter does not move, opponents mostly
        # do; a standing opponent is still confirmed, only a bit later). Every
        # missed frame adds miss_log_odds. A track is reported once it has
        # confirm_hits hits and confidence >= min_confidence.
        self.min_confidence = float(min_confidence)
        self.prior_log_odds = float(prior_log_odds)
        self.hit_log_odds = float(hit_log_odds)
        self.motion_log_odds = float(motion_log_odds)
        self.miss_log_odds = float(miss_log_odds)
        self.motion_window = float(motion_window)
        self.motion_min_displacement = float(motion_min_displacement)
        self.motion_full_displacement = float(motion_full_displacement)
        self._time = 0.0
        self.box_yaw_std = float(np.deg2rad(15.0))  # heading noise of the box fit
        self.velocity_std = 0.3  # m/s, velocity noise used to weigh the motion heading
        self.yaw_from_velocity_min_speed = 0.5  # m/s

        self._all_tracks: List[OpponentTrack] = []
        self.tracks: List[OpponentTrack] = []
        self.detections: List[OpponentDetection] = []
        self._next_track_id = 0
        # Rolling history of the closest-opponent feature vector (one entry per
        # update()/control step), oldest -> newest.
        self._nearest_history: deque[np.ndarray] = deque(maxlen=self.history_len)

        _warmup_jit()

    @classmethod
    def from_settings(cls) -> "OpponentTracker":
        from utilities.Settings import Settings

        length, width = _opponent_dimensions_from_settings()
        static_map = None
        if bool(getattr(Settings, "OPPONENT_TRACKER_USE_STATIC_MAP", True)):
            yaml_path = getattr(Settings, "MAP_CONFIG_FILE", None)
            if yaml_path and os.path.isfile(yaml_path):
                try:
                    static_map = StaticMapDistance.from_yaml(yaml_path)
                except Exception as exc:  # pragma: no cover - map optional
                    print(f"[OpponentTracker] static map not loaded ({exc}); corridor only.")

        return cls(
            dt=float(getattr(Settings, "TIMESTEP_CONTROL", 0.02)),
            wall_margin=float(getattr(Settings, "OPPONENT_TRACKER_WALL_MARGIN", 0.30)),
            max_range=float(getattr(Settings, "OPPONENT_TRACKER_MAX_RANGE", 8.0)),
            min_range=float(getattr(Settings, "OPPONENT_TRACKER_MIN_RANGE", 0.40)),
            cluster_gap=float(getattr(Settings, "OPPONENT_TRACKER_CLUSTER_GAP", 0.40)),
            cluster_angular_gap_deg=float(
                getattr(Settings, "OPPONENT_TRACKER_CLUSTER_ANGULAR_GAP_DEG", 3.0)
            ),
            min_points=int(getattr(Settings, "OPPONENT_TRACKER_MIN_POINTS", 2)),
            min_size=float(getattr(Settings, "OPPONENT_TRACKER_MIN_SIZE", 0.0)),
            max_size=float(getattr(Settings, "OPPONENT_TRACKER_MAX_SIZE", 1.5)),
            gating_distance=float(
                getattr(Settings, "OPPONENT_TRACKER_GATING_DISTANCE", 1.0)
            ),
            max_missed=int(getattr(Settings, "OPPONENT_TRACKER_MAX_MISSED", 5)),
            history_len=int(getattr(Settings, "OPPONENT_TRACKER_HISTORY_LEN", 5)),
            static_map=static_map,
            map_margin=float(getattr(Settings, "OPPONENT_TRACKER_MAP_MARGIN", 0.25)),
            max_beam_angle_deg=float(
                getattr(Settings, "OPPONENT_TRACKER_MAX_BEAM_ANGLE_DEG", 125.0)
            ),
            shadow_angle_deg=float(getattr(Settings, "OPPONENT_TRACKER_SHADOW_ANGLE_DEG", 8.0)),
            fine_map_margin=float(getattr(Settings, "OPPONENT_TRACKER_FINE_MAP_MARGIN", 0.08)),
            fine_wall_margin=float(getattr(Settings, "OPPONENT_TRACKER_FINE_WALL_MARGIN", 0.05)),
            opponent_length=length,
            opponent_width=width,
            confirm_hits=int(getattr(Settings, "OPPONENT_TRACKER_CONFIRM_HITS", 3)),
            max_speed=float(getattr(Settings, "OPPONENT_TRACKER_MAX_SPEED", 10.0)),
            min_confidence=float(getattr(Settings, "OPPONENT_TRACKER_MIN_CONFIDENCE", 0.6)),
        )

    def set_static_map(self, static_map: Optional[StaticMapDistance]) -> None:
        self.static_map = static_map

    def reset(self) -> None:
        self._all_tracks = []
        self.tracks = []
        self.detections = []
        self._time = 0.0
        self._next_track_id = 0
        self._nearest_history.clear()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def update(
        self,
        car_state: Optional[np.ndarray],
        lidar_ranges: Optional[np.ndarray],
        lidar_angles_rad: Optional[np.ndarray],
        waypoints: Optional[np.ndarray],
    ) -> List[OpponentTrack]:
        """Run one detection + tracking step.

        Args:
            car_state: ego state vector (uses POSE_* indices).
            lidar_ranges: (N,) raw lidar ranges for every beam.
            lidar_angles_rad: (N,) beam angles aligned with the ranges.
            waypoints: (M, 10) local corridor waypoints around the ego (from
                ``WaypointUtils.get_corridor_waypoints``; used for wall removal
                and as heading prior). May be empty if a static map is loaded.

        Returns:
            The current list of confirmed opponent tracks.
        """
        self._waypoints = waypoints if waypoints is not None and len(waypoints) > 0 else None
        self._time += self.dt
        self.detections = self._detect(
            car_state, lidar_ranges, lidar_angles_rad, waypoints
        )
        self._track(car_state)
        self._nearest_history.append(self._nearest_feature_vector(car_state))
        return self.tracks

    def _ego_velocity(self, car_state: Optional[np.ndarray]) -> tuple[float, float]:
        """Ego velocity in the ego frame [forward, left].

        ``linear_vel_x/y`` in the state vector are already body-frame values.
        """
        if car_state is None:
            return 0.0, 0.0
        return float(car_state[LINEAR_VEL_X_IDX]), float(car_state[LINEAR_VEL_Y_IDX])

    def _track_relative_velocity(
        self, track: OpponentTrack, car_state: Optional[np.ndarray]
    ) -> tuple[float, float]:
        """Opponent velocity relative to ego, in the ego frame [forward, left]."""
        opp_vx = float(track.velocity_global[0])
        opp_vy = float(track.velocity_global[1])
        if car_state is None:
            return opp_vx, opp_vy
        c = float(car_state[POSE_THETA_COS_IDX])
        s = float(car_state[POSE_THETA_SIN_IDX])
        ego_v_forward, ego_v_left = self._ego_velocity(car_state)
        rel_v_forward = (opp_vx * c + opp_vy * s) - ego_v_forward
        rel_v_left = (-opp_vx * s + opp_vy * c) - ego_v_left
        return rel_v_forward, rel_v_left

    def _nearest_feature_vector(
        self, car_state: Optional[np.ndarray]
    ) -> np.ndarray:
        """Feature vector for the single closest opponent (or absent default).

        Layout: [present, forward, left, range, bearing, speed,
        rel_vel_forward, rel_vel_left]. ``present`` is 0.0 when no opponent is
        tracked (all other entries are 0.0 in that case).
        """
        if not self.tracks:
            return np.zeros(NEAREST_OPPONENT_FEATURE_SIZE, dtype=np.float32)
        track = min(self.tracks, key=lambda t: t.distance)
        rel_v_forward, rel_v_left = self._track_relative_velocity(track, car_state)
        return np.array(
            [
                1.0,
                float(track.position_relative[0]),
                float(track.position_relative[1]),
                float(track.distance),
                float(track.bearing),
                float(track.speed),
                rel_v_forward,
                rel_v_left,
            ],
            dtype=np.float32,
        )

    def _nearest_history_array(self) -> np.ndarray:
        """(history_len, 8) history of the closest opponent, oldest -> newest."""
        history = np.zeros(
            (self.history_len, NEAREST_OPPONENT_FEATURE_SIZE), dtype=np.float32
        )
        if self._nearest_history:
            stacked = np.asarray(list(self._nearest_history), dtype=np.float32)
            n = min(stacked.shape[0], self.history_len)
            history[-n:] = stacked[-n:]
        return history

    def get_detections(self) -> List[OpponentDetection]:
        return self.detections

    def get_tracks(self) -> List[OpponentTrack]:
        return self.tracks

    def get_render_points(self) -> np.ndarray:
        """Global (x, y) positions for web/pygame rendering; empty when no tracks."""
        if not self.tracks:
            return np.empty((0, 2), dtype=np.float32)
        return np.asarray(
            [t.position_global for t in self.tracks], dtype=np.float32
        ).reshape(-1, 2)

    def nearest_track(self) -> Optional[OpponentTrack]:
        if not self.tracks:
            return None
        return min(self.tracks, key=lambda t: t.distance)

    def get_relative_positions(self) -> np.ndarray:
        """Return (K, 2) relative [forward, left] positions of all tracks."""
        if not self.tracks:
            return np.zeros((0, 2), dtype=np.float32)
        return np.asarray(
            [t.position_relative for t in self.tracks], dtype=np.float32
        )

    @staticmethod
    def empty_controller_observation(history_len: int = 5) -> dict[str, np.ndarray]:
        """Default opponent fields when the tracker is disabled or has no tracks."""
        return {
            "detected_opponents": np.zeros((0, 7), dtype=np.float32),
            "detected_opponent_positions": np.zeros((0, 2), dtype=np.float32),
            "detected_opponent_yaw": np.zeros((0,), dtype=np.float32),
            "detected_opponent_confidence": np.zeros((0,), dtype=np.float32),
            "detected_opponent_is_moving": np.zeros((0,), dtype=bool),
            "num_detected_opponents": np.array([0], dtype=np.int32),
            "nearest_detected_opponent": np.zeros(7, dtype=np.float32),
            "nearest_detected_opponent_distance": np.array([np.inf], dtype=np.float32),
            "nearest_detected_opponent_history": np.zeros(
                (max(1, int(history_len)), NEAREST_OPPONENT_FEATURE_SIZE), dtype=np.float32
            ),
        }

    def to_controller_observation(
        self, car_state: Optional[np.ndarray] = None
    ) -> dict[str, np.ndarray]:
        """Export tracked opponents for planner / RL controller observations.

        ``detected_opponents`` rows are:
        [forward, left, range, bearing, speed, rel_vel_forward, rel_vel_left]
        all in the ego frame except ``speed`` (scalar magnitude in map frame).
        ``detected_opponent_yaw`` is the opponent heading relative to the ego
        heading [rad] (NaN while unknown). ``detected_opponent_confidence`` is the
        probability [0, 1] that the track is a real opponent.
        ``detected_opponent_is_moving`` is False for a standing object (moved
        less than ``motion_min_displacement`` over the last ``motion_window``
        seconds); treat those as static obstacles. A new track starts as not
        moving and switches once it has moved ~0.3 m.
        """
        if not self.tracks:
            obs = self.empty_controller_observation(self.history_len)
            obs["nearest_detected_opponent_history"] = self._nearest_history_array()
            return obs

        ego_yaw = 0.0
        if car_state is not None:
            ego_yaw = float(
                np.arctan2(car_state[POSE_THETA_SIN_IDX], car_state[POSE_THETA_COS_IDX])
            )
        rows = []
        positions = []
        yaws = []
        for track in self.tracks:
            rel_v_forward, rel_v_left = self._track_relative_velocity(track, car_state)
            rows.append(
                [
                    float(track.position_relative[0]),
                    float(track.position_relative[1]),
                    float(track.distance),
                    float(track.bearing),
                    float(track.speed),
                    rel_v_forward,
                    rel_v_left,
                ]
            )
            positions.append(track.position_global.astype(np.float32))
            yaws.append(_wrap(track.yaw - ego_yaw) if np.isfinite(track.yaw) else np.nan)

        detected = np.asarray(rows, dtype=np.float32).reshape(-1, 7)
        nearest_idx = int(np.argmin(detected[:, 2]))
        return {
            "detected_opponents": detected,
            "detected_opponent_positions": np.asarray(positions, dtype=np.float32).reshape(
                -1, 2
            ),
            "detected_opponent_yaw": np.asarray(yaws, dtype=np.float32),
            "detected_opponent_confidence": np.asarray(
                [t.confidence for t in self.tracks], dtype=np.float32
            ),
            "detected_opponent_is_moving": np.asarray(
                [t.is_moving for t in self.tracks], dtype=bool
            ),
            "num_detected_opponents": np.array([detected.shape[0]], dtype=np.int32),
            "nearest_detected_opponent": detected[nearest_idx].copy(),
            "nearest_detected_opponent_distance": np.array(
                [float(detected[nearest_idx, 2])], dtype=np.float32
            ),
            "nearest_detected_opponent_history": self._nearest_history_array(),
        }

    # ------------------------------------------------------------------ #
    # Detection
    # ------------------------------------------------------------------ #
    def _detect(
        self,
        car_state: Optional[np.ndarray],
        lidar_ranges: Optional[np.ndarray],
        lidar_angles_rad: Optional[np.ndarray],
        waypoints: Optional[np.ndarray],
    ) -> List[OpponentDetection]:
        if car_state is None or lidar_ranges is None or lidar_angles_rad is None:
            return []
        has_wp = waypoints is not None and len(waypoints) > 0
        if not has_wp and self.static_map is None:
            return []

        ranges = np.asarray(lidar_ranges, dtype=np.float64)
        angles = np.asarray(lidar_angles_rad, dtype=np.float64)
        if ranges.shape[0] != angles.shape[0] or ranges.shape[0] == 0:
            return []

        # 1) valid, in-range returns (drops self-hits on the own chassis)
        valid = (
            np.isfinite(ranges)
            & (ranges > self.min_range)
            & (ranges < self.max_range)
            & (np.abs(angles) <= self.max_beam_angle)
        )
        if self.shadow_angle > 0.0:
            valid &= ~_shadow_mask_jit(
                np.ascontiguousarray(np.where(np.isfinite(ranges), ranges, 0.0)),
                np.ascontiguousarray(angles),
                float(self.shadow_angle),
            )
        valid_idx = np.where(valid)[0]
        if valid_idx.size == 0:
            return []
        rel_points = get_points_from_ranges(ranges[valid_idx], angles[valid_idx])
        points = np.asarray(
            transform_points_from_car_to_global(car_state, rel_points),
            dtype=np.float64,
        )
        pt_angles = angles[valid_idx]

        # Static-scene measures for every valid point (computed once).
        if has_wp:
            lateral, d_left, d_right, nearest_wp = self._corridor_lateral(points, waypoints)
            wall_clear = np.minimum(d_left - lateral, d_right + lateral)
        else:
            wall_clear = np.full(points.shape[0], np.inf)
            nearest_wp = None
        map_clear = (
            self.static_map.distance(points)
            if self.static_map is not None
            else np.full(points.shape[0], np.inf)
        )

        # 2) coarse search: clearly not static scene
        coarse = (wall_clear > self.wall_margin) & (map_clear >= self.map_margin)
        if not np.any(coarse):
            return []
        c_idx = np.where(coarse)[0]
        seeds = self._cluster(points[c_idx], pt_angles[c_idx])
        seed_centres = [s.mean(axis=0) for s in seeds]
        if not seed_centres:
            return []

        # 3) fine evaluation around seeds with a loose static-scene filter
        fine_ok = (wall_clear > self.fine_wall_margin) & (map_clear >= self.fine_map_margin)
        fine_ok |= coarse
        f_idx = np.where(fine_ok)[0]
        if f_idx.size == 0:
            return []
        f_points = points[f_idx]
        # Fine clusters (beam adjacency); only those touching a coarse point count.
        f_ids = _cluster_ids_jit(
            np.ascontiguousarray(f_points),
            np.ascontiguousarray(pt_angles[f_idx]),
            float(self.cluster_angular_gap_rad),
            float(self.cluster_gap),
        )
        seed_of_coarse = np.full(points.shape[0], -1, dtype=np.int64)
        seed_sizes = [s.shape[0] for s in seeds]
        seed_of_coarse[c_idx] = np.repeat(np.arange(len(seeds)), seed_sizes)
        f_seed = seed_of_coarse[f_idx]

        groups = _merge_seeds(np.asarray(seed_centres), self.merge_distance)
        sensor = self._sensor_position(car_state)

        detections: List[OpponentDetection] = []
        for group in groups:
            in_group = np.isin(f_seed, group)
            touched = np.unique(f_ids[in_group])
            members = np.isin(f_ids, touched)
            near = np.zeros(f_points.shape[0], dtype=bool)
            for g in group:
                near |= np.hypot(
                    f_points[:, 0] - seed_centres[g][0], f_points[:, 1] - seed_centres[g][1]
                ) < self.fine_radius
            cluster_points = f_points[members & near]
            if cluster_points.shape[0] < self.min_points:
                continue
            size = _cluster_extent(cluster_points)
            if size < self.min_size or size > self.max_size:
                continue
            det = self._make_detection(cluster_points, size, sensor, car_state)
            if nearest_wp is not None:
                # raceline heading at the waypoint nearest to the cluster centre
                j = int(np.argmin(np.hypot(
                    waypoints[:, WP_X_IDX] - det.position_global[0],
                    waypoints[:, WP_Y_IDX] - det.position_global[1],
                )))
                det.prior_yaw = float(waypoints[j, WP_PSI_IDX])
            detections.append(det)
        return detections

    def _sensor_position(self, car_state: np.ndarray) -> np.ndarray:
        c = float(car_state[POSE_THETA_COS_IDX])
        s = float(car_state[POSE_THETA_SIN_IDX])
        return np.array(
            [
                float(car_state[POSE_X_IDX]) + self.lidar_offset_x * c,
                float(car_state[POSE_Y_IDX]) + self.lidar_offset_x * s,
            ]
        )

    def _make_detection(
        self, pts: np.ndarray, size: float, sensor: np.ndarray, car_state: np.ndarray
    ) -> OpponentDetection:
        centroid = pts.mean(axis=0)
        theta = _fit_rectangle_axis(pts)
        yaws = np.empty(4)
        centres = np.empty((4, 2))
        for k in range(4):
            yaw = theta + k * 0.5 * np.pi
            yaws[k] = _wrap(yaw)
            if k < 2:
                centres[k] = _box_centre(
                    pts, yaw, self.opponent_length, self.opponent_width, sensor
                )
            else:
                centres[k] = centres[k - 2]  # same box, opposite direction
        # Default centre before the tracker resolves the heading: the axis
        # assignment whose observed extents fit the body best.
        k0 = _best_axis_assignment(pts, theta, self.opponent_length, self.opponent_width)
        centre = centres[k0]
        rel = _to_car_frame(centre[None, :], car_state)[0]
        return OpponentDetection(
            position_global=centre.astype(np.float32),
            position_relative=rel.astype(np.float32),
            distance=float(np.hypot(rel[0], rel[1])),
            bearing=float(np.arctan2(rel[1], rel[0])),
            size=float(size),
            num_points=int(pts.shape[0]),
            centroid_global=centroid.astype(np.float32),
            yaw_candidates=yaws,
            centre_candidates=centres,
        )

    def _corridor_lateral(self, points: np.ndarray, waypoints: np.ndarray):
        wp_xy = np.ascontiguousarray(waypoints[:, [WP_X_IDX, WP_Y_IDX]].astype(np.float64))
        wp_psi = np.ascontiguousarray(waypoints[:, WP_PSI_IDX].astype(np.float64))
        lateral, best = _corridor_lateral_jit(np.ascontiguousarray(points), wp_xy, wp_psi)
        d_left = waypoints[best, WP_D_LEFT_IDX].astype(np.float64)
        d_right = waypoints[best, WP_D_RIGHT_IDX].astype(np.float64)
        return lateral, d_left, d_right, best

    def _inside_track_corridor(self, points: np.ndarray, waypoints: np.ndarray) -> np.ndarray:
        """Boolean mask: True where a point lies inside the corridor minus wall_margin."""
        if waypoints.shape[0] == 0:
            return np.zeros(points.shape[0], dtype=bool)
        lateral, d_left, d_right, _ = self._corridor_lateral(points, waypoints)
        return (lateral < d_left - self.wall_margin) & (lateral > -(d_right - self.wall_margin))

    def _cluster(
        self,
        kept_points: np.ndarray,
        kept_angles: np.ndarray,
    ) -> List[np.ndarray]:
        """Split angle-ordered points into clusters by angular and spatial gaps."""
        if kept_points.shape[0] == 0:
            return []
        ids = _cluster_ids_jit(
            np.ascontiguousarray(kept_points),
            np.ascontiguousarray(kept_angles),
            float(self.cluster_angular_gap_rad),
            float(self.cluster_gap),
        )
        boundaries = np.where(np.diff(ids) != 0)[0] + 1
        return np.split(kept_points, boundaries)

    # ------------------------------------------------------------------ #
    # Tracking (constant-velocity Kalman filter)
    # ------------------------------------------------------------------ #
    def _predict(self, track: OpponentTrack) -> None:
        dt = self.dt
        F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        q = self.accel_noise ** 2
        G = np.array([[0.5 * dt * dt, 0], [0, 0.5 * dt * dt], [dt, 0], [0, dt]])
        x = np.concatenate([track.position_global, track.velocity_global])
        x = F @ x
        track.covariance = F @ track.covariance @ F.T + q * (G @ G.T)
        track.last_global = track.position_global.copy()
        track.position_global = x[:2]
        track.velocity_global = _cap_speed(x[2:], self.max_speed)

    def _track(self, car_state: np.ndarray) -> None:
        detections = self.detections
        tracks = self._all_tracks
        for t in tracks:
            self._predict(t)

        unmatched_tracks = set(range(len(tracks)))
        unmatched_dets = set(range(len(detections)))
        if tracks and detections:
            pairs = []
            for ti, t in enumerate(tracks):
                for di, d in enumerate(detections):
                    # distance to the closest box hypothesis of the detection
                    dist = float(np.min(np.hypot(
                        d.centre_candidates[:2, 0] - t.position_global[0],
                        d.centre_candidates[:2, 1] - t.position_global[1],
                    )))
                    # prefer confirmed tracks when distances tie
                    pairs.append((dist - (0.05 if t.confirmed else 0.0), dist, ti, di))
            pairs.sort(key=lambda x: x[0])
            for _, dist, ti, di in pairs:
                if ti not in unmatched_tracks or di not in unmatched_dets:
                    continue
                if dist > self.gating_distance:
                    continue
                self._update_track(tracks[ti], detections[di])
                unmatched_tracks.discard(ti)
                unmatched_dets.discard(di)

        for di in sorted(unmatched_dets):
            self._spawn_track(detections[di])

        coasting = [tracks[ti] for ti in sorted(unmatched_tracks)]
        for track in coasting:
            track.missed += 1
            track.log_odds = max(track.log_odds + self.miss_log_odds, -4.0)
            # coasting: damp the velocity so a lost track does not fly away
            track.velocity_global = track.velocity_global * 0.9
        self._align_with_track(coasting)

        survivors = []
        for t in self._all_tracks:
            if not t.confirmed and t.missed > 0:
                continue
            if t.missed > self._coast_budget(t):
                continue
            survivors.append(t)
        self._all_tracks = _suppress_duplicates(survivors, self.merge_distance)
        for t in self._all_tracks:
            if car_state is not None:
                self._refresh_relative(t, car_state)
        self.tracks = [t for t in self._all_tracks if t.confirmed]

    def _align_with_track(self, tracks: List[OpponentTrack]) -> None:
        """Turn coasting velocities along the local track direction.

        A constant-velocity prediction runs straight into the wall in a curve
        (where the opponent is most often occluded); opponents follow the track.
        """
        if not tracks or self._waypoints is None:
            return
        pos = np.array([t.position_global for t in tracks], dtype=np.float64)
        _, _, _, best = self._corridor_lateral(pos, self._waypoints)
        psi = self._waypoints[best, WP_PSI_IDX].astype(np.float64)
        for t, a in zip(tracks, psi):
            v = t.velocity_global
            along = float(v[0] * np.cos(a) + v[1] * np.sin(a))
            t.velocity_global = along * np.array([np.cos(a), np.sin(a)])

    def _coast_budget(self, track: OpponentTrack) -> int:
        """Frames a confirmed track may coast without a detection.

        A track that was seen only briefly (typically a phantom) coasts only for
        a few frames; a well-established track gets the full ``max_missed``.
        """
        return int(min(self.max_missed, max(1, track.hits - self.confirm_hits + 1)))

    def _choose_box(self, track: Optional[OpponentTrack], det: OpponentDetection) -> int:
        """Index of the yaw/centre hypothesis that fits the track best."""
        prior = None
        if track is not None and track.speed > 0.8:
            prior = float(np.arctan2(track.velocity_global[1], track.velocity_global[0]))
        elif track is not None and np.isfinite(track.yaw):
            prior = track.yaw
        elif np.isfinite(det.prior_yaw):
            prior = det.prior_yaw
        if prior is None:
            k = _best_axis_assignment_from_det(det)
            return k
        diffs = np.abs(_wrap(det.yaw_candidates - prior))
        return int(np.argmin(diffs))

    def _spawn_track(self, det: OpponentDetection) -> None:
        k = self._choose_box(None, det)
        centre = det.centre_candidates[k].astype(np.float64).copy()
        r = self.measurement_noise
        P = np.diag([r * r, r * r, 4.0, 4.0])
        track = OpponentTrack(
            track_id=self._next_track_id,
            position_global=centre,
            velocity_global=np.zeros(2, dtype=np.float64),
            position_relative=det.position_relative.copy(),
            distance=det.distance,
            bearing=det.bearing,
            size=det.size,
            num_points=det.num_points,
            hits=1,
            missed=0,
            last_global=centre.copy(),
            yaw=float(det.yaw_candidates[k]),
            covariance=P,
            confirmed=False,
            log_odds=self.prior_log_odds,
        )
        track.observed.append((self._time, centre.copy()))
        self._add_hit_evidence(track)
        det.yaw = track.yaw
        det.position_global = centre.astype(np.float32)
        self._next_track_id += 1
        self._all_tracks.append(track)

    def _update_track(self, track: OpponentTrack, det: OpponentDetection) -> None:
        k = self._choose_box(track, det)
        z = det.centre_candidates[k].astype(np.float64)
        det.yaw = float(det.yaw_candidates[k])
        det.position_global = z.astype(np.float32)

        # Measurement noise grows when only a few points support the box.
        r = self.measurement_noise * (1.0 + 2.0 / max(det.num_points, 1))
        H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
        R = np.eye(2) * r * r
        x = np.concatenate([track.position_global, track.velocity_global])
        P = track.covariance
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        x = x + K @ (z - H @ x)
        track.covariance = (np.eye(4) - K @ H) @ P
        track.position_global = x[:2]
        track.velocity_global = _cap_speed(x[2:], self.max_speed)

        # Heading: fuse the box heading with the direction of motion. The box
        # axis is noisy (~12 deg) because the lidar also hits the opponent's
        # top surface; the velocity direction is better once the car moves
        # (its noise shrinks with speed). Cars do not drive sideways, so the
        # velocity direction is a good heading proxy.
        yaw_meas = det.yaw
        speed = track.speed
        if speed > self.yaw_from_velocity_min_speed:
            v_head = float(np.arctan2(track.velocity_global[1], track.velocity_global[0]))
            w_box = 1.0 / self.box_yaw_std ** 2
            w_vel = 1.0 / np.arctan2(self.velocity_std, speed) ** 2
            yaw_meas = _wrap(det.yaw + (w_vel / (w_box + w_vel)) * _wrap(v_head - det.yaw))
        if np.isfinite(track.yaw):
            track.yaw = _wrap(track.yaw + 0.5 * _wrap(yaw_meas - track.yaw))
        else:
            track.yaw = yaw_meas
        track.size = det.size
        track.num_points = det.num_points
        track.hits += 1
        track.missed = 0
        track.observed.append((self._time, track.position_global.copy()))
        self._add_hit_evidence(track)

    def _motion_factor(self, track: OpponentTrack) -> float:
        """0 (static) .. 1 (clearly moving): net displacement over motion_window."""
        t_now, p_now = track.observed[-1]
        p_old = p_now
        for t_i, p_i in track.observed:
            if t_now - t_i <= self.motion_window:
                p_old = p_i
                break
        disp = float(np.hypot(*(p_now - p_old)))
        span = self.motion_full_displacement - self.motion_min_displacement
        return float(np.clip((disp - self.motion_min_displacement) / max(span, 1e-6), 0.0, 1.0))

    def _add_hit_evidence(self, track: OpponentTrack) -> None:
        track.motion = self._motion_factor(track)
        if track.motion >= 0.5:
            track.is_moving = True
        elif track.motion <= 0.0:
            track.is_moving = False
        track.log_odds = min(
            track.log_odds + self.hit_log_odds + self.motion_log_odds * track.motion,
            5.0,
        )
        if track.hits >= self.confirm_hits and track.confidence >= self.min_confidence:
            track.confirmed = True

    def _refresh_relative(self, track: OpponentTrack, car_state: np.ndarray) -> None:
        rel = _to_car_frame(np.asarray(track.position_global)[None, :], car_state)[0]
        track.position_relative = rel.astype(np.float32)
        track.distance = float(np.hypot(rel[0], rel[1]))
        track.bearing = float(np.arctan2(rel[1], rel[0]))


# ---------------------------------------------------------------------- #
# Helpers
# ---------------------------------------------------------------------- #
def _opponent_dimensions_from_settings() -> tuple[float, float]:
    """(length, width) of the opponent body used for box fitting."""
    from utilities.Settings import Settings

    size = getattr(Settings, "OPPONENT_TRACKER_OPPONENT_SIZE", None)
    if size is not None and len(size) >= 2:
        return float(size[1]), float(size[0])  # [width, length] like VIRTUAL_OPPONENT_SIZE
    if int(getattr(Settings, "NUMBER_OF_VIRTUAL_OPPONENTS", 0)) > 0:
        from utilities.virtual_opponents import get_virtual_opponent_dimensions

        return get_virtual_opponent_dimensions()
    try:
        from utilities.car_files.vehicle_parameters import VehicleParameters

        fname = getattr(Settings, "OPPONENT_CAR_PARAMETER_FILE", None) or Settings.ENV_CAR_PARAMETER_FILE
        params = VehicleParameters(fname).to_dict()
        return float(params["length"]), float(params["width"])
    except Exception:
        return 0.58, 0.31


def _cap_speed(v: np.ndarray, vmax: float) -> np.ndarray:
    n = float(np.hypot(v[0], v[1]))
    if n > vmax > 0.0:
        return v * (vmax / n)
    return v


def _merge_seeds(centres: np.ndarray, merge_distance: float) -> List[List[int]]:
    """Group seed indices whose centres are within merge_distance (union-find)."""
    n = centres.shape[0]
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if np.hypot(*(centres[i] - centres[j])) < merge_distance:
                parent[find(i)] = find(j)
    groups: dict[int, List[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _suppress_duplicates(tracks: List[OpponentTrack], merge_distance: float) -> List[OpponentTrack]:
    """Drop the weaker of two tracks that sit on the same body."""
    if len(tracks) < 2:
        return tracks
    order = sorted(
        range(len(tracks)),
        key=lambda i: (not tracks[i].confirmed, tracks[i].missed, -tracks[i].hits),
    )
    kept: List[OpponentTrack] = []
    for i in order:
        t = tracks[i]
        if any(
            np.hypot(*(t.position_global - k.position_global)) < merge_distance for k in kept
        ):
            continue
        kept.append(t)
    return kept


def _cluster_extent(cluster_points: np.ndarray) -> float:
    """Bounding-box diagonal of a cluster (a cheap size proxy)."""
    if cluster_points.shape[0] <= 1:
        return 0.0
    mins = cluster_points.min(axis=0)
    maxs = cluster_points.max(axis=0)
    return float(np.hypot(maxs[0] - mins[0], maxs[1] - mins[1]))


_COARSE_ANGLES = np.deg2rad(np.arange(0.0, 90.0, 3.0))


def _closeness_scores(pts: np.ndarray, thetas: np.ndarray) -> np.ndarray:
    """L-shape closeness criterion (Zhang et al. 2017) for each candidate axis."""
    c, s = np.cos(thetas), np.sin(thetas)
    c1 = pts[:, 0:1] * c + pts[:, 1:2] * s  # (N, A)
    c2 = -pts[:, 0:1] * s + pts[:, 1:2] * c
    d1 = np.minimum(c1.max(axis=0) - c1, c1 - c1.min(axis=0))
    d2 = np.minimum(c2.max(axis=0) - c2, c2 - c2.min(axis=0))
    d = np.maximum(np.minimum(d1, d2), 0.01)
    return np.sum(1.0 / d, axis=0)


def _fit_rectangle_axis(pts: np.ndarray) -> float:
    """Body axis in [0, pi/2) from a coarse-to-fine search over box orientations."""
    if pts.shape[0] < 3:
        if pts.shape[0] == 2:
            d = pts[1] - pts[0]
            return float(np.arctan2(d[1], d[0]) % (0.5 * np.pi))
        return 0.0
    p = pts - pts.mean(axis=0)
    scores = _closeness_scores(p, _COARSE_ANGLES)
    best = _COARSE_ANGLES[int(np.argmax(scores))]
    fine = best + np.deg2rad(np.arange(-3.0, 3.01, 0.5))
    scores = _closeness_scores(p, fine)
    return float(fine[int(np.argmax(scores))] % (0.5 * np.pi))


def _box_centre(pts, yaw, length, width, sensor) -> np.ndarray:
    """Centre of a (length x width) box, length along yaw, behind the visible faces."""
    a = np.array([np.cos(yaw), np.sin(yaw)])
    b = np.array([-a[1], a[0]])
    centre = np.zeros(2)
    for axis, extent in ((a, length), (b, width)):
        proj = pts @ axis
        lo, hi = float(proj.min()), float(proj.max())
        s = float(sensor @ axis)
        observed = hi - lo
        if observed >= 0.9 * extent or lo <= s <= hi:
            mid = 0.5 * (lo + hi)
        elif abs(s - lo) < abs(s - hi):
            mid = lo + 0.5 * extent  # near face at lo, body extends away from sensor
        else:
            mid = hi - 0.5 * extent
        centre += mid * axis
    return centre


def _best_axis_assignment(pts, theta, length, width) -> int:
    """0 if the body length lies along theta, 1 if along theta + 90 deg."""
    a = np.array([np.cos(theta), np.sin(theta)])
    b = np.array([-a[1], a[0]])
    ea = float(np.ptp(pts @ a))
    eb = float(np.ptp(pts @ b))
    # the axis with the longer observed extent is the length axis, unless the
    # longer side is still shorter than the body width (no information)
    if max(ea, eb) < width:
        return 0
    return 0 if ea >= eb else 1


def _best_axis_assignment_from_det(det: OpponentDetection) -> int:
    # Without a prior heading the centre with the smaller shift from the raw
    # centroid is the safer pick.
    if det.centroid_global is None:
        return 0
    d = np.hypot(
        det.centre_candidates[:2, 0] - det.centroid_global[0],
        det.centre_candidates[:2, 1] - det.centroid_global[1],
    )
    return int(np.argmin(d))


@njit(cache=True, fastmath=True)
def _corridor_lateral_jit(points, wp_xy, wp_psi):
    """Signed lateral offset of each point from its nearest waypoint (+ = left)."""
    n = points.shape[0]
    k = wp_xy.shape[0]
    lateral = np.zeros(n)
    best_idx = np.zeros(n, dtype=np.int64)
    for i in range(n):
        px = points[i, 0]
        py = points[i, 1]
        best_d2 = 1.0e18
        best_j = 0
        for j in range(k):
            dx = px - wp_xy[j, 0]
            dy = py - wp_xy[j, 1]
            d2 = dx * dx + dy * dy
            if d2 < best_d2:
                best_d2 = d2
                best_j = j
        psi = wp_psi[best_j]
        dx = px - wp_xy[best_j, 0]
        dy = py - wp_xy[best_j, 1]
        lateral[i] = -dx * np.sin(psi) + dy * np.cos(psi)
        best_idx[i] = best_j
    return lateral, best_idx


@njit(cache=True, fastmath=True)
def _shadow_mask_jit(ranges, angles, min_angle):
    """True for veiling / mixed points (ROS laser_filters ScanShadowsFilter).

    For neighbouring beams i, j the angle between beam i and the segment from
    point i to point j is computed; if it is below ``min_angle`` (or above
    pi - min_angle) the farther of the two points is a shadow.
    """
    n = ranges.shape[0]
    out = np.zeros(n, dtype=np.bool_)
    for i in range(n):
        ri = ranges[i]
        if ri <= 0.0:
            continue
        for dj in (-2, -1, 1, 2):
            j = i + dj
            if j < 0 or j >= n:
                continue
            rj = ranges[j]
            if rj <= 0.0:
                continue
            da = angles[j] - angles[i]
            # angle at point i between the ray (back to the sensor) and point j
            dx = rj * np.cos(da) - ri
            dy = rj * np.sin(da)
            seg = (dx * dx + dy * dy) ** 0.5
            if seg < 1e-6:
                continue
            cos_incl = -dx / seg  # cos of angle between (point i -> sensor) and (i -> j)
            incl = np.arccos(min(1.0, max(-1.0, cos_incl)))
            if incl < min_angle or incl > np.pi - min_angle:
                if ri > rj:
                    out[i] = True
                else:
                    out[j] = True
    return out


@njit(cache=True, fastmath=True)
def _cluster_ids_jit(points, angles, angular_gap, spatial_gap):
    """Assign a cluster id per (angle-ordered) point by adjacency gaps."""
    n = points.shape[0]
    ids = np.zeros(n, dtype=np.int64)
    current = 0
    for i in range(1, n):
        ang_gap = angles[i] - angles[i - 1]
        if ang_gap < 0.0:
            ang_gap = -ang_gap
        dx = points[i, 0] - points[i - 1, 0]
        dy = points[i, 1] - points[i - 1, 1]
        spatial = (dx * dx + dy * dy) ** 0.5
        if ang_gap > angular_gap or spatial > spatial_gap:
            current += 1
        ids[i] = current
    return ids


_JIT_WARMED_UP = False


def _warmup_jit() -> None:
    """Trigger numba compilation once so the first real step isn't stalled."""
    global _JIT_WARMED_UP
    if _JIT_WARMED_UP:
        return
    pts = np.zeros((2, 2), dtype=np.float64)
    col = np.zeros(2, dtype=np.float64)
    _corridor_lateral_jit(pts, pts, col)
    _cluster_ids_jit(pts, col, 0.1, 0.1)
    _shadow_mask_jit(col, col, 0.1)
    _JIT_WARMED_UP = True
