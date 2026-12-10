"""Tests of the facts the safety argument in ``certifier.py`` rests on (no acados needed).

    JAX_PLATFORMS=cpu python -m pytest Control_Toolkit_ASF/Controllers/MPCAcados/test_certifier.py
"""

import jax
import numpy as np
import pytest

from sim.f110_sim.envs.dynamic_model_pacejka_jax import (
    car_dynamics_pacejka_jax,
    car_dynamics_pacejka_jax_from_settings,
)
from utilities.Settings import Settings
from utilities.car_files.vehicle_parameters import VehicleParameters
from utilities.state_utilities import (
    ANGULAR_VEL_Z_IDX,
    LINEAR_VEL_X_IDX,
    LINEAR_VEL_Y_IDX,
    POSE_THETA_IDX,
    POSE_X_IDX,
    POSE_Y_IDX,
    create_car_state,
)

from . import config as cfg
from .certifier import BRAKE, PLAN, STOP, TUBE, Certifier, Plan, outline_points
from .closed_loop_test import outline_distance
from .find_tube import load_or_build_tube
from .plant import Plant
from .track import RacelineTrack, load_waypoints

VELOCITIES = [LINEAR_VEL_X_IDX, LINEAR_VEL_Y_IDX, ANGULAR_VEL_Z_IDX]
DT = Settings.TIMESTEP_SIM


@pytest.fixture(scope="module")
def setup():
    veh = VehicleParameters(Settings.CONTROLLER_CAR_PARAMETER_FILE)
    track = RacelineTrack(load_waypoints("RCA1"), mu=veh.mu, g=veh.g, lat_acc_factor_ref=cfg.LAT_ACC_FACTOR_REF,
                          kappa_smoothing_window=cfg.KAPPA_SMOOTHING_WINDOW)
    n_sub = int(round(Settings.TIMESTEP_CONTROL / DT))
    tube = load_or_build_tube(track, cfg.TUBE_FRICTION_FACTOR)
    return veh, track, Certifier(veh, track, DT, n_sub, tube), n_sub


def car_at(track, i, **kwargs):
    x, y = track.xy[i]
    return create_car_state({"pose_x": x, "pose_y": y, "pose_theta": track.tangent[i], **kwargs}).astype(np.float64)


def standstill_plan(state):
    M = cfg.CERT_STEPS
    return Plan(np.tile(state, (M, 1)), np.zeros(M), np.zeros((M, 2)), np.zeros((M, 5)), np.full(M, STOP))


def test_rest_is_exactly_invariant(setup):
    veh, track, _, _ = setup
    params = veh.to_np_array()
    for delta in (-0.5, 0.0, 0.3):
        start = np.asarray(car_at(track, 10, steering_angle=delta), dtype=np.float32)
        state = start
        for _ in range(200):
            state = np.asarray(car_dynamics_pacejka_jax_from_settings(
                state, np.array([0.1, 0.0], dtype=np.float32), params, DT))
        assert np.all(state[VELOCITIES] == 0.0)
        np.testing.assert_array_equal(state[[POSE_X_IDX, POSE_Y_IDX, POSE_THETA_IDX]],
                                      start[[POSE_X_IDX, POSE_Y_IDX, POSE_THETA_IDX]])


@pytest.mark.parametrize("command", [0.5, -0.5])
def test_hold_releases(setup, command):
    veh, track, _, _ = setup
    state = np.asarray(car_at(track, 10), dtype=np.float32)
    for _ in range(100):
        state = np.asarray(car_dynamics_pacejka_jax_from_settings(
            state, np.array([0.0, command * 3], dtype=np.float32), veh.to_np_array(), DT))
    assert np.sign(state[LINEAR_VEL_X_IDX]) == np.sign(command) and abs(state[LINEAR_VEL_X_IDX]) > 0.5


def test_planner_dynamics_keep_their_gradient_at_rest(setup):
    veh, track, _, _ = setup
    state, params = np.asarray(car_at(track, 10), dtype=np.float32), veh.to_np_array()
    grad = jax.grad(lambda a: car_dynamics_pacejka_jax(
        state, jax.numpy.array([0.0, a]), params, DT)[LINEAR_VEL_X_IDX])(0.0)
    assert grad > 0.0


def test_clearance_is_a_lower_bound(setup):
    """Against the exact outline distance, for random poses inside the track."""
    veh, track, cert, _ = setup
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(300):
        i = rng.integers(track.n_points)
        state = car_at(track, i)
        n = rng.uniform(-track.d_right[i], track.d_left[i])
        psi = track.tangent[i] + rng.uniform(-0.6, 0.6)
        state[[POSE_X_IDX, POSE_Y_IDX]] = track.to_xy(track.s[i], n)
        state[POSE_THETA_IDX] = psi
        exact = outline_distance(track, veh, state, track.s[i])
        bound = float(cert.clearance(state[None])[0])
        assert bound <= exact + 1e-3
        checked += bound > 0.0
    assert checked > 20  # not vacuous


def test_outline_spacing(setup):
    veh, _, cert, _ = setup
    pts, spacing = outline_points(veh.length, veh.width, cfg.CERT_FOOTPRINT_POINTS)
    hl, hw = veh.length / 2, veh.width / 2
    t = np.linspace(-1, 1, 400)
    outline = np.concatenate([np.stack([hl * t, s * hw * np.ones_like(t)], 1) for s in (-1, 1)]
                             + [np.stack([s * hl * np.ones_like(t), hw * t], 1) for s in (-1, 1)])
    nearest = np.linalg.norm(outline[:, None] - pts[None], axis=2).min(axis=1)
    assert nearest.max() <= 0.5 * spacing + 1e-9


def test_invalid_states_are_unsafe(setup):
    _, track, cert, _ = setup
    nan, far = car_at(track, 0), car_at(track, 0)
    nan[POSE_X_IDX] = np.nan
    far[POSE_X_IDX] = 1.0e4
    assert np.all(cert.clearance(np.stack([nan, far])) == -np.inf)


def test_replay_equals_simulator_and_shifted_plan(setup):
    """The replayed commands applied to the simulator step reproduce the replay; so does the shifted plan."""
    veh, track, cert, n_sub = setup
    state = car_at(track, 100, linear_vel_x=0.45)
    plan = standstill_plan(state)
    replay = cert.replay(state, np.zeros(2), plan, perturbed=True)
    assert replay.stops and replay.safe and np.all(replay.perturbed_stops)
    traj = Plant(veh, DT, n_sub).rollout(state, replay.commands)
    np.testing.assert_allclose(traj, replay.states[1:], atol=2e-5)
    again = cert.replay(replay.states[1], replay.commands[0], plan.shifted(), perturbed=False)
    np.testing.assert_allclose(again.states[:-1], replay.states[1:], atol=2e-5)
    assert again.safe


def test_crash_and_missing_stop_are_rejected(setup):
    _, track, cert, _ = setup
    state = car_at(track, 100, linear_vel_x=6.0)
    M = cfg.CERT_STEPS
    coast = Plan(np.tile(state, (M, 1)), np.full(M, state[POSE_THETA_IDX]), np.tile([0.0, 0.5], (M, 1)),
                 np.zeros((M, 5)), np.full(M, PLAN))
    replay = cert.replay(state, np.zeros(2), coast, perturbed=False)
    assert not replay.safe and not replay.certified


def test_tube_continuation_reaches_rest_inside_the_track(setup):
    """From a raceline state at speed, the terminal controller followed by braking stops the car safely."""
    _, track, cert, _ = setup
    state = car_at(track, 200, linear_vel_x=3.0)
    M = cfg.CERT_STEPS
    mode = np.where(np.arange(M) < cfg.TUBE_FOLLOW_STEPS, TUBE, BRAKE)
    plan = Plan(np.tile(state, (M, 1)), np.zeros(M), np.zeros((M, 2)), np.zeros((M, 5)), mode)
    replay = cert.replay(state, np.zeros(2), plan, perturbed=False)
    assert replay.safe and replay.stops
    assert np.nanmax(replay.tube[:cfg.TUBE_FOLLOW_STEPS]) < 1.0  # stays in the tube while following it
