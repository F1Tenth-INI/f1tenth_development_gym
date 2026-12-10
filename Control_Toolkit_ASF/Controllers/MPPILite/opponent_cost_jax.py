"""Opponent costs for the RPGD planner, added on top of the shared cost (shared_cost_jax.py).

Opponent predictions have shape (n_opponents, horizon, columns) with columns
    x, y, heading[, follow, sigma_s, sigma_d]
The last three only come from the opponent lookup table.
"""
import jax
import jax.numpy as jnp
import numpy as np

from utilities.Settings import Settings
from utilities.car_files.vehicle_parameters import VehicleParameters, car_parameter_file_for_agent
from utilities.state_utilities import LINEAR_VEL_X_IDX, POSE_THETA_IDX, POSE_X_IDX, POSE_Y_IDX

_ego = VehicleParameters(Settings.CONTROLLER_CAR_PARAMETER_FILE)
_opponent = VehicleParameters(car_parameter_file_for_agent(is_ego=False))
# Both cars are modelled as rectangles driving in the same direction
LONGITUDINAL_CONTACT = (float(_ego.length) + float(_opponent.length)) / 2.0
LATERAL_CONTACT = (float(_ego.width) + float(_opponent.width)) / 2.0

# Proximity: smooth repulsion. Larger radius = larger gaps, but very large values (>= 0.4) make
# evading more expensive than crashing.
PROXIMITY_WEIGHT = 20.0
PROXIMITY_RADIUS = 0.15
# Crash: large but finite, from OPPONENT_GAP around the opponent's rectangle. The rectangle is widened
# by OPPONENT_LATERAL_SIGMA_MARGIN * sigma_d (measured lateral spread of the opponent's driving).
OPPONENT_GAP = 0.1
OPPONENT_CRASH_WEIGHT = 1000.0
LATERAL_SIGMA_MARGIN = float(Settings.OPPONENT_LATERAL_SIGMA_MARGIN)
# Following, scaled by the follow column (0 = free to overtake .. 1 = not enough room given the
# opponent's uncertainty): penalty for getting closer than the gap, or being ahead, in its lane.
TRAILING_GAP = LONGITUDINAL_CONTACT + 0.35  # centre-to-centre [m]
TRAILING_HEADWAY_S = 0.3  # gap grows with ego speed (room to brake when the opponent brakes)
TRAILING_WEIGHT = 300.0
TRAILING_LATERAL_GATE = 0.8  # [m] only cars roughly in the same lane are followed


def prepare_opponent_predictions(predictions, horizon):
    """Predictions from the observation as (n_opponents, horizon, columns), or an empty array.

    Drops the first entry (current position) and holds the last one if the prediction is shorter.
    """
    if predictions is None or np.ndim(predictions) != 3 or np.shape(predictions)[1] < 2:
        return jnp.zeros((0, horizon, 3), dtype=jnp.float32)
    predictions = np.asarray(predictions, dtype=np.float32)[:, 1:horizon + 1]
    missing = horizon - predictions.shape[1]
    if missing > 0:
        predictions = np.concatenate([predictions, np.repeat(predictions[:, -1:], missing, axis=1)], axis=1)
    return jnp.array(predictions)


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
