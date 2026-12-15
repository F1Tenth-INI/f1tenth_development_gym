"""Opponent costs for the RPGD planner, added on top of the shared cost (shared_cost_jax.py).
Parameters: opponent_cost_params.py (shared with the C++ planners, MPPICpp/cpp/mppi_core/opponent_cost.hpp).

Opponent predictions have shape (n_opponents, horizon, columns) with columns
    x, y, heading[, follow, sigma_s, sigma_d]
The last three only come from the opponent lookup table.
"""
import jax
import jax.numpy as jnp

from Control_Toolkit_ASF.Controllers.MPPILite.opponent_cost_params import (  # noqa: F401 (re-exported)
    LATERAL_CONTACT, LATERAL_SIGMA_MARGIN, LONGITUDINAL_CONTACT, OPPONENT_CRASH_WEIGHT, OPPONENT_GAP,
    PROXIMITY_RADIUS, PROXIMITY_WEIGHT, TRAILING_GAP, TRAILING_HEADWAY_S, TRAILING_LATERAL_GATE, TRAILING_WEIGHT,
    prepare_opponent_predictions_np,
)
from utilities.state_utilities import LINEAR_VEL_X_IDX, POSE_THETA_IDX, POSE_X_IDX, POSE_Y_IDX


def prepare_opponent_predictions(predictions, horizon):
    """Predictions from the observation as (n_opponents, horizon, columns), or an empty array.

    Drops the first entry (current position) and holds the last one if the prediction is shorter.
    """
    return jnp.array(prepare_opponent_predictions_np(predictions, horizon))


def opponent_cost_jax(state, opponents):
    """Cost of one ego state; ``opponents``: (n_opponents, columns) at the same time step."""
    d = state[jnp.array([POSE_X_IDX, POSE_Y_IDX])] - opponents[:, :2]
    proximity_cost = PROXIMITY_WEIGHT * jnp.sum(jnp.exp(-jnp.sum(d ** 2, axis=-1) / PROXIMITY_RADIUS))

    psi = opponents[:, 2]
    cos, sin = jnp.cos(psi), jnp.sin(psi)
    d_long = cos * d[:, 0] + sin * d[:, 1]  # > 0: ego ahead of the opponent
    d_lat = -sin * d[:, 0] + cos * d[:, 1]

    has_lookup_columns = opponents.shape[-1] > 5
    sigma_d = opponents[:, 5] if has_lookup_columns else 0.0
    gap_long = jnp.abs(d_long) - LONGITUDINAL_CONTACT
    gap_lat = jnp.abs(d_lat) - (LATERAL_CONTACT + LATERAL_SIGMA_MARGIN * sigma_d)
    # signed distance to the rectangle (1e-12: no NaN gradients)
    outside = jnp.sqrt(jax.nn.relu(gap_long) ** 2 + jax.nn.relu(gap_lat) ** 2 + 1e-12)
    inside = jnp.minimum(jnp.maximum(gap_long, gap_lat), 0.0)
    crash_cost = OPPONENT_CRASH_WEIGHT * jnp.sum(jax.nn.relu(OPPONENT_GAP - (outside + inside)))

    trailing_cost = 0.0
    if has_lookup_columns:
        same_direction = jax.nn.sigmoid(jnp.cos(state[POSE_THETA_IDX] - psi) / 0.2)
        gap = TRAILING_GAP + TRAILING_HEADWAY_S * jax.nn.relu(state[LINEAR_VEL_X_IDX])
        follow = opponents[:, 3] * jax.nn.sigmoid((TRAILING_LATERAL_GATE - jnp.abs(d_lat)) / 0.1)
        trailing_cost = TRAILING_WEIGHT * jnp.sum(follow * same_direction * jax.nn.relu(d_long + gap) ** 2)

    return proximity_cost + crash_cost + trailing_cost


def opponent_cost_sequence_jax(state_sequence, opponent_predictions):
    """Cost per step; ``opponent_predictions``: (n_opponents, horizon, columns)."""
    return jax.vmap(opponent_cost_jax)(state_sequence, jnp.swapaxes(opponent_predictions, 0, 1))
