"""The C++ opponent cost (MPPICpp/cpp/mppi_core/opponent_cost.hpp) against the JAX one (MPPILite/opponent_cost_jax.py).

Straight synthetic raceline along +x, no walls. The opponent cost of a plan is the C++ total cost with the
predictions minus the cost without them; the JAX cost is evaluated on the trajectory the C++ code rolled out.
"""

import numpy as np
import pytest

from Control_Toolkit_ASF.Controllers.MPPICpp.autobuild import load_module
from Control_Toolkit_ASF.Controllers.MPPICpp.mppi_cpp_planner import COST_WEIGHT_NAMES, DEFAULT_COST_WEIGHTS
from Control_Toolkit_ASF.Controllers.MPPILite.opponent_cost_jax import opponent_cost_sequence_jax
from Control_Toolkit_ASF.Controllers.MPPILite.opponent_cost_params import (
    LONGITUDINAL_CONTACT, opponent_params_array, prepare_opponent_predictions_np,
)
from utilities.car_files.vehicle_parameters import VehicleParameters
from utilities.Settings import Settings
from utilities.state_utilities import LINEAR_VEL_X_IDX, POSE_THETA_COS_IDX, POSE_X_IDX, POSE_Y_IDX
from utilities.waypoint_utils import WP_D_LEFT_IDX, WP_D_RIGHT_IDX, WP_S_IDX, WP_VX_IDX, WP_X_IDX, WP_Y_IDX

H = 20
DT = 0.04
module = load_module('cpu')


def _common():
    vp = VehicleParameters(Settings.CONTROLLER_CAR_PARAMETER_FILE)
    wall = np.full((8, 8), 1e3, dtype=np.float32)  # no walls
    meta = np.array([-100.0, -100.0, 1.0, 0.0, 25.0], dtype=np.float32)
    half_l, half_w = 0.5 * vp.length, 0.5 * vp.width
    corners = np.array([[-half_l, half_w], [-half_l, -half_w], [half_l, -half_w], [half_l, half_w]], dtype=np.float32)
    weights = np.array([DEFAULT_COST_WEIGHTS[k] for k in COST_WEIGHT_NAMES], dtype=np.float32)
    return dict(car_params=vp.to_np_array().astype(np.float32), cost_weights=weights, wall_distance=wall,
                wall_meta=meta, corners=corners, high_priority=False), vp


def _waypoints():
    xs = np.arange(-1.0, 15.0, 0.25, dtype=np.float32)[:60]
    wp = np.zeros((len(xs), 10), dtype=np.float32)
    wp[:, WP_S_IDX] = xs - xs[0]
    wp[:, WP_X_IDX] = xs
    wp[:, WP_VX_IDX] = 4.0
    wp[:, WP_D_LEFT_IDX] = wp[:, WP_D_RIGHT_IDX] = 1.5
    return wp


def _state(v=3.0):
    s = np.zeros(10, dtype=np.float32)
    s[LINEAR_VEL_X_IDX] = v
    s[POSE_THETA_COS_IDX] = 1.0
    return s


def _rpgd(**overrides):
    common, vp = _common()
    rpgd = module.RPGD(n_threads=1, batch_size=1, horizon=H, intermediate_steps=1, gradient_steps=0, fixed_steps=0,
                       max_waypoints=64, dt=DT, learning_rate=0.01, grad_clip=5.0,
                       control_min=np.array([vp.s_min, -10.0], dtype=np.float32),
                       control_max=np.array([vp.s_max, 10.0], dtype=np.float32), motor_pid=False, **common)
    rpgd.set_opponent_params(opponent_params_array(**overrides))
    return rpgd


def _predictions(trajectory, columns, ahead=0.5, lateral=0.12):
    """An opponent just ahead of and beside the ego's own trajectory (proximity, crash box and following active),
    in the observation's format: the current position first, then one entry per control step."""
    n = len(trajectory) + 1
    pred = np.zeros((1, n, columns), dtype=np.float32)
    xy = np.vstack([trajectory[:1, [POSE_X_IDX, POSE_Y_IDX]], trajectory[:, [POSE_X_IDX, POSE_Y_IDX]]])
    pred[0, :, 0] = xy[:, 0] + ahead + 0.02 * np.arange(n)  # the gap varies along the horizon
    pred[0, :, 1] = xy[:, 1] + lateral
    pred[0, :, 2] = 0.05
    if columns == 6:
        pred[0, :, 3] = 1.0   # follow
        pred[0, :, 4] = 0.1   # sigma_s
        pred[0, :, 5] = 0.05  # sigma_d
    return pred


def _rpgd_cost(rpgd, state, wp, q, opponents=None):
    costs = np.zeros(1, dtype=np.float32)
    traj = np.zeros((1, H, 10), dtype=np.float32)
    zeros = np.zeros_like(q)
    rpgd.optimize(state, wp, q.copy(), zeros.copy(), zeros.copy(), 0, costs, traj, opponents=opponents)
    return float(costs[0]), traj[0]


@pytest.mark.parametrize("columns", [3, 6])
def test_rpgd_opponent_cost_matches_jax(columns):
    rpgd, state, wp = _rpgd(), _state(), _waypoints()
    q = np.tile(np.array([0.02, 1.0], dtype=np.float32), (1, H, 1))
    base, traj = _rpgd_cost(rpgd, state, wp, q)
    opponents = prepare_opponent_predictions_np(_predictions(traj, columns), H)
    with_opp, traj_opp = _rpgd_cost(rpgd, state, wp, q, opponents)
    np.testing.assert_allclose(traj_opp, traj)  # the predictions do not change the rollout
    expected = float(np.sum(opponent_cost_sequence_jax(traj, opponents)))
    assert expected > 10.0, "the scenario should make the opponent cost matter"
    assert with_opp - base == pytest.approx(expected, rel=2e-4)


def test_no_opponents_costs_nothing():
    rpgd, state, wp = _rpgd(), _state(), _waypoints()
    q = np.tile(np.array([0.0, 1.0], dtype=np.float32), (1, H, 1))
    base, _ = _rpgd_cost(rpgd, state, wp, q)
    empty, _ = _rpgd_cost(rpgd, state, wp, q, prepare_opponent_predictions_np(None, H))
    assert empty == base


def test_rpgd_opponent_gradient_finite_differences():
    """Gradient of the opponent part (proximity and following, outside the crash box) against central differences."""
    rpgd, state, wp = _rpgd(OPPONENT_CRASH_WEIGHT=0.0), _state(), _waypoints()
    q = np.tile(np.array([0.02, 1.0], dtype=np.float32), (H, 1))
    _, traj = _rpgd_cost(rpgd, state, wp, q[None])
    opponents = prepare_opponent_predictions_np(_predictions(traj, 6, ahead=0.8, lateral=0.25), H)

    def opponent_part(plan):
        g_with, g_without = np.zeros_like(plan), np.zeros_like(plan)
        c_with = rpgd.cost_and_grad(state, wp, plan, g_with, opponents=opponents)
        c_without = rpgd.cost_and_grad(state, wp, plan, g_without)
        return c_with - c_without, g_with - g_without

    _, grad = opponent_part(q)
    eps = 2e-3
    for j in [(2, 0), (2, 1), (8, 0), (8, 1), (15, 1)]:
        plus, minus = q.copy(), q.copy()
        plus[j] += eps
        minus[j] -= eps
        numeric = (opponent_part(plus)[0] - opponent_part(minus)[0]) / (2 * eps)
        assert grad[j] == pytest.approx(numeric, rel=0.05, abs=0.05 * np.abs(grad).max()), j


def test_mppi_sample_costs_match_jax():
    common, vp = _common()
    batch, n_render = 16, 16
    mppi = module.Planner(device=1, batch_size=batch, horizon=H, intermediate_steps=1, delay_steps=0,
                          max_waypoints=64, n_render=n_render, dt=DT,
                          noise_std=np.array([0.1, 0.6], dtype=np.float32), noise_knot_spacing=1,
                          control_min=np.array([-vp.s_max, -5.0], dtype=np.float32),
                          control_max=np.array([vp.s_max, 5.0], dtype=np.float32),
                          motor_pid=False, seed=0, max_opponents=2, **common)
    mppi.set_opponent_params(opponent_params_array())
    state, wp = _state(), _waypoints()
    noise = np.random.default_rng(0).standard_normal((batch, H, 2)).astype(np.float32) * np.array([0.1, 0.6], np.float32)
    out = lambda: (np.zeros((H, 2), np.float32), np.zeros((H, 10), np.float32), np.zeros(batch, np.float32),
                   np.zeros((n_render, H, 10), np.float32))

    def run(opponents):
        mppi.reset()
        plan, traj, costs, rollouts = out()
        mppi.plan(state, wp, np.zeros((0, 2), np.float32), noise, plan, traj, costs, rollouts, opponents=opponents)
        return costs, rollouts

    base, rollouts = run(None)
    opponents = prepare_opponent_predictions_np(_predictions(rollouts[0], 6), H)
    with_opp, rollouts_opp = run(opponents)
    np.testing.assert_allclose(rollouts_opp, rollouts)
    expected = np.array([float(np.sum(opponent_cost_sequence_jax(r, opponents))) for r in rollouts])
    np.testing.assert_allclose(with_opp - base, expected, rtol=2e-4, atol=1e-2)

    with pytest.raises(ValueError, match="max_opponents"):
        run(np.repeat(opponents, 3, axis=0))


def test_mppi_keeps_distance_to_blocking_opponent():
    """A slow opponent on the raceline ahead: with its predictions the plan stays out of its crash box."""
    common, vp = _common()
    mppi = module.Planner(device=2, batch_size=512, horizon=H, intermediate_steps=1, delay_steps=0,
                          max_waypoints=64, n_render=0, dt=DT,
                          noise_std=np.array([0.1, 0.6], dtype=np.float32), noise_knot_spacing=4,
                          control_min=np.array([-vp.s_max, -5.0], dtype=np.float32),
                          control_max=np.array([vp.s_max, 5.0], dtype=np.float32),
                          motor_pid=False, seed=0, **common)
    mppi.set_opponent_params(opponent_params_array())
    state, wp = _state(v=4.0), _waypoints()
    opp = np.zeros((1, H + 1, 6), dtype=np.float32)
    opp[0, :, 0] = 1.6 + 1.0 * DT * np.arange(H + 1)  # 1 m/s, 1.6 m ahead, on the raceline
    opp[0, :, 3] = 1.0  # stay behind
    opponents = prepare_opponent_predictions_np(opp, H)

    def min_gap(opponents):
        mppi.reset()
        plan, traj = np.zeros((H, 2), np.float32), np.zeros((H, 10), np.float32)
        for _ in range(15):  # converge the warm start
            mppi.plan(state, wp, np.zeros((0, 2), np.float32), None, plan, traj, np.zeros(512, np.float32),
                      np.zeros((0, H, 10), np.float32), opponents=opponents)
        return float(np.min(opponents[0, :, 0] - traj[:, POSE_X_IDX]))

    assert min_gap(None) < LONGITUDINAL_CONTACT  # without predictions it drives into the opponent
    assert min_gap(opponents) > LONGITUDINAL_CONTACT
