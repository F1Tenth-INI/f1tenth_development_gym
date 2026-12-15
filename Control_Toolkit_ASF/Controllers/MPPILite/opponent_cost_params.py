"""Parameters of the opponent cost, shared by the JAX planners (opponent_cost_jax.py) and the C++ planners
(MPPICpp/cpp/mppi_core/opponent_cost.hpp). Plain numpy, so the C++ planners do not need JAX.

Opponent predictions have shape (n_opponents, horizon, columns) with columns
    x, y, heading[, follow, sigma_s, sigma_d]
The last three only come from the opponent lookup table.
"""
import numpy as np

from utilities.Settings import Settings
from utilities.car_files.vehicle_parameters import VehicleParameters, car_parameter_file_for_agent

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

# Field order of mppi::OpponentParams in MPPICpp/cpp/mppi_core/opponent_cost.hpp
OPPONENT_PARAM_NAMES = (
    'LONGITUDINAL_CONTACT', 'LATERAL_CONTACT', 'PROXIMITY_WEIGHT', 'PROXIMITY_RADIUS', 'OPPONENT_GAP',
    'OPPONENT_CRASH_WEIGHT', 'LATERAL_SIGMA_MARGIN', 'TRAILING_GAP', 'TRAILING_HEADWAY_S', 'TRAILING_WEIGHT',
    'TRAILING_LATERAL_GATE',
)
MAX_OPPONENT_COLUMNS = 6


def opponent_params_array(**overrides):
    """The parameters above as float32, in the order of mppi::OpponentParams. Keyword arguments replace values."""
    values = {name: float(globals()[name]) for name in OPPONENT_PARAM_NAMES}
    for name, value in overrides.items():
        if name not in values:
            raise KeyError(f'unknown opponent cost parameter {name!r}, one of {OPPONENT_PARAM_NAMES}')
        values[name] = float(value)
    return np.array([values[name] for name in OPPONENT_PARAM_NAMES], dtype=np.float32)


def prepare_opponent_predictions_np(predictions, horizon):
    """Predictions from the observation as float32 (n_opponents, horizon, columns), or an empty (0, horizon, 3).

    Drops the first entry (current position) and holds the last one if the prediction is shorter.
    """
    if predictions is None or np.ndim(predictions) != 3 or np.shape(predictions)[1] < 2:
        return np.zeros((0, horizon, 3), dtype=np.float32)
    predictions = np.asarray(predictions, dtype=np.float32)[:, 1:horizon + 1]
    missing = horizon - predictions.shape[1]
    if missing > 0:
        predictions = np.concatenate([predictions, np.repeat(predictions[:, -1:], missing, axis=1)], axis=1)
    return np.ascontiguousarray(predictions)
