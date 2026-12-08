"""Synthetic tests for utilities/opponent_tracker.py.

A straight corridor (waypoints along +x, 2 m to each side) and a box-shaped
opponent ray-cast into an otherwise empty scan from the lidar position.
"""

import numpy as np
import pytest

from f110_sim.envs.collision_models import get_vertices
from f110_sim.envs.laser_models import lidar_pose_from_car_pose, ray_cast
from utilities.lidar_utils import get_lidar_offset_x
from utilities.opponent_tracker import OpponentTracker
from utilities.state_utilities import (
    POSE_THETA_COS_IDX,
    POSE_THETA_IDX,
    POSE_THETA_SIN_IDX,
    POSE_X_IDX,
    POSE_Y_IDX,
    STATE_VARIABLES,
)
from utilities.waypoint_utils import (
    WP_D_LEFT_IDX,
    WP_D_RIGHT_IDX,
    WP_PSI_IDX,
    WP_S_IDX,
    WP_X_IDX,
    WP_Y_IDX,
)

ANGLES = np.linspace(-np.deg2rad(135), np.deg2rad(135), 1080)
LENGTH, WIDTH = 0.38, 0.25
DT = 0.04


def _waypoints():
    xs = np.arange(-10.0, 30.0, 0.1)
    wp = np.zeros((len(xs), 10))
    wp[:, WP_S_IDX] = xs - xs[0]
    wp[:, WP_X_IDX] = xs
    wp[:, WP_Y_IDX] = 0.0
    wp[:, WP_PSI_IDX] = 0.0
    wp[:, WP_D_LEFT_IDX] = 2.0
    wp[:, WP_D_RIGHT_IDX] = 2.0
    return wp


def _car_state(x=0.0, y=0.0, yaw=0.0):
    s = np.zeros(len(STATE_VARIABLES))
    s[POSE_X_IDX], s[POSE_Y_IDX], s[POSE_THETA_IDX] = x, y, yaw
    s[POSE_THETA_COS_IDX], s[POSE_THETA_SIN_IDX] = np.cos(yaw), np.sin(yaw)
    return s


def _scan(ego_state, opp_pose):
    ego_pose = np.array([ego_state[POSE_X_IDX], ego_state[POSE_Y_IDX], ego_state[POSE_THETA_IDX]])
    scan = np.full(len(ANGLES), 30.0)  # nothing within range except the opponent
    lidar_pose = lidar_pose_from_car_pose(ego_pose, get_lidar_offset_x(), 0.0)
    return ray_cast(lidar_pose, scan, ANGLES, get_vertices(np.asarray(opp_pose, float), LENGTH, WIDTH))


def _tracker(**kw):
    args = dict(dt=DT, min_points=4, min_size=0.15, max_size=0.8, max_missed=12,
                opponent_length=LENGTH, opponent_width=WIDTH, confirm_hits=3)
    args.update(kw)
    return OpponentTracker(**args)


def test_tracks_moving_box_centre_heading_and_speed():
    trk = _tracker()
    wp = _waypoints()
    ego = _car_state()
    speed, yaw = 2.0, 0.15
    for k in range(30):
        opp = np.array([3.0 + speed * np.cos(yaw) * k * DT, 0.2 + speed * np.sin(yaw) * k * DT, yaw])
        trk.update(ego, _scan(ego, opp), ANGLES, wp)
    assert len(trk.tracks) == 1
    t = trk.tracks[0]
    assert np.hypot(*(t.position_global - opp[:2])) < 0.05
    assert abs((t.yaw - yaw + np.pi) % (2 * np.pi) - np.pi) < np.deg2rad(6)
    assert abs(t.speed - speed) < 0.3


def test_track_needs_confirmation():
    trk = _tracker(confirm_hits=3, min_confidence=0.0)
    wp = _waypoints()
    ego = _car_state()
    scan = _scan(ego, [3.0, 0.0, 0.0])
    trk.update(ego, scan, ANGLES, wp)
    trk.update(ego, scan, ANGLES, wp)
    assert trk.tracks == []
    trk.update(ego, scan, ANGLES, wp)
    assert len(trk.tracks) == 1


def test_moving_opponent_is_reported_sooner_and_more_confident_than_static():
    wp = _waypoints()
    ego = _car_state()

    def run(speed, steps):
        trk = _tracker()
        first = None
        for k in range(steps):
            trk.update(ego, _scan(ego, [3.0 + speed * k * DT, 0.0, 0.0]), ANGLES, wp)
            if first is None and trk.tracks:
                first = k
        return first, trk

    first_static, static = run(0.0, 8)
    first_moving, moving = run(3.0, 8)
    assert first_static is not None and first_moving is not None  # a standing car is still reported
    assert first_moving <= first_static
    assert moving.tracks[0].confidence > static.tracks[0].confidence  # both saturate later
    obs = moving.to_controller_observation(ego)
    assert obs["detected_opponent_confidence"].shape == (1,)
    assert 0.9 < obs["detected_opponent_confidence"][0] <= 1.0
    assert obs["detected_opponent_is_moving"].tolist() == [True]
    assert static.to_controller_observation(ego)["detected_opponent_is_moving"].tolist() == [False]


def test_opponent_that_stops_becomes_static():
    trk = _tracker()
    wp = _waypoints()
    ego = _car_state()
    x = 3.0
    for _ in range(20):  # drive at 2 m/s
        x += 2.0 * DT
        trk.update(ego, _scan(ego, [x, 0.0, 0.0]), ANGLES, wp)
    assert trk.tracks[0].is_moving
    for _ in range(40):  # stand still for 1.6 s
        trk.update(ego, _scan(ego, [x, 0.0, 0.0]), ANGLES, wp)
    assert len(trk.tracks) == 1 and not trk.tracks[0].is_moving


def test_short_lived_clutter_coasts_only_briefly():
    """A blob seen for a few frames must not be extrapolated for max_missed steps."""
    trk = _tracker(max_missed=12, min_confidence=0.0)
    wp = _waypoints()
    ego = _car_state()
    empty = np.full(len(ANGLES), 30.0)
    for _ in range(4):
        trk.update(ego, _scan(ego, [3.0, 0.0, 0.0]), ANGLES, wp)
    assert len(trk.tracks) == 1
    for _ in range(3):
        trk.update(ego, empty, ANGLES, wp)
    assert trk.tracks == []


def test_self_hits_on_chassis_are_ignored():
    """Outer beams hitting the own chassis at ~0.1 m must not create a track."""
    trk = _tracker()
    wp = _waypoints()
    ego = _car_state()
    scan = np.full(len(ANGLES), 30.0)
    outer = np.abs(ANGLES) > np.deg2rad(128)
    scan[outer] = 0.09
    for _ in range(10):
        trk.update(ego, scan, ANGLES, wp)
    assert trk.tracks == []


def test_split_body_gives_single_track():
    """A body seen with a gap in the middle (dropouts) is still one opponent."""
    trk = _tracker()
    wp = _waypoints()
    ego = _car_state()
    for _ in range(6):
        scan = _scan(ego, [2.0, 0.0, np.pi / 2])  # broadside, 0.38 m wide face
        hit = np.where(scan < 29.0)[0]
        scan[hit[len(hit) // 2 - 3: len(hit) // 2 + 3]] = 30.0  # dropout in the middle
        trk.update(ego, scan, ANGLES, wp)
    assert len(trk.tracks) == 1


@pytest.mark.parametrize("ego_yaw", [0.0, 0.7, -2.0])
def test_relative_position_matches_ego_frame(ego_yaw):
    trk = _tracker(confirm_hits=1, min_confidence=0.0)
    xs = np.arange(-20.0, 20.0, 0.1)
    wp = np.zeros((len(xs), 10))
    wp[:, WP_X_IDX] = xs * np.cos(ego_yaw)
    wp[:, WP_Y_IDX] = xs * np.sin(ego_yaw)
    wp[:, WP_PSI_IDX] = ego_yaw
    wp[:, WP_D_LEFT_IDX] = wp[:, WP_D_RIGHT_IDX] = 2.0
    ego = _car_state(1.0, -1.0, ego_yaw)
    fwd, left = 3.0, 0.4
    opp = [1.0 + fwd * np.cos(ego_yaw) - left * np.sin(ego_yaw),
           -1.0 + fwd * np.sin(ego_yaw) + left * np.cos(ego_yaw), ego_yaw]
    trk.update(ego, _scan(ego, opp), ANGLES, wp)
    assert len(trk.tracks) == 1
    np.testing.assert_allclose(trk.tracks[0].position_relative, [fwd, left], atol=0.05)
