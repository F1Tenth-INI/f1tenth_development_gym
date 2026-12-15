"""Erratic opponents, for testing opponent predictors.

Ornstein-Uhlenbeck noise on an opponent's speed factor (slow drift, lap-to-lap pace changes) and on its
steering (lateral line variation), active only on part of the lap (OPPONENTS_ERRATIC_TRACK_*).
Configured by Settings.OPPONENTS_ERRATIC_*; off unless one of the stds is > 0.
"""
from typing import Optional

import numpy as np

from utilities.Settings import Settings
from utilities.state_utilities import POSE_X_IDX, POSE_Y_IDX
from utilities.waypoint_utils import WP_S_IDX, WP_X_IDX, WP_Y_IDX


class ErraticOpponent:
    def __init__(self, driver, seed: int):
        self.driver = driver
        self.rng = np.random.default_rng(seed)
        self.state = np.zeros(2)  # [relative speed offset, steering offset]
        self.gain = 0.0  # 1 inside the erratic part of the track, 0 outside
        self.base_vel_factor: Optional[float] = None

    @classmethod
    def from_settings(cls, driver, opponent_index: int) -> Optional["ErraticOpponent"]:
        """An ErraticOpponent for ``driver``, or None when erratic opponents are off."""
        if Settings.OPPONENTS_ERRATIC_SPEED_STD <= 0.0 and Settings.OPPONENTS_ERRATIC_STEER_STD <= 0.0:
            return None
        return cls(driver, Settings.OPPONENTS_ERRATIC_SEED + opponent_index)

    def before_control(self) -> None:
        """Advance the noise and set the planner's speed factor. Call before the planner runs."""
        planner = self.driver.planner
        if self.base_vel_factor is None:
            self.base_vel_factor = planner.waypoint_velocity_factor
        dt = Settings.TIMESTEP_CONTROL
        for k, (std, tau) in enumerate((
            (Settings.OPPONENTS_ERRATIC_SPEED_STD, Settings.OPPONENTS_ERRATIC_SPEED_TAU),
            (Settings.OPPONENTS_ERRATIC_STEER_STD, Settings.OPPONENTS_ERRATIC_STEER_TAU),
        )):
            self.state[k] += -self.state[k] * dt / tau + std * np.sqrt(2.0 * dt / tau) * self.rng.standard_normal()
        # The noise keeps evolving everywhere; it only takes effect in the erratic part of the track.
        self.gain = self._track_gain()
        planner.waypoint_velocity_factor = self.base_vel_factor * max(0.2, 1.0 + self.gain * self.state[0])

    def steering(self, angular_control: float) -> float:
        """The planner's steering with the steering offset added."""
        return angular_control + self.gain * self.state[1]

    def _track_gain(self) -> float:
        """1 inside the erratic part of the track, 0 outside, linear fade just inside its ends."""
        start = float(Settings.OPPONENTS_ERRATIC_TRACK_START)
        end = float(Settings.OPPONENTS_ERRATIC_TRACK_END)
        if end - start >= 1.0:
            return 1.0  # whole track
        wp = self.driver.waypoint_utils.waypoints
        xy = np.asarray(self.driver.car_state_noiseless)[[POSE_X_IDX, POSE_Y_IDX]]
        i = int(np.argmin(np.sum((wp[:, [WP_X_IDX, WP_Y_IDX]] - xy) ** 2, axis=1)))
        length = float(wp[-1, WP_S_IDX] + np.hypot(*(wp[0, [WP_X_IDX, WP_Y_IDX]] - wp[-1, [WP_X_IDX, WP_Y_IDX]])))
        section = ((end - start) % 1.0) * length
        into = (float(wp[i, WP_S_IDX]) - start * length) % length  # distance into the erratic part
        if into >= section:
            return 0.0
        fade = max(float(Settings.OPPONENTS_ERRATIC_TRACK_FADE_M), 1e-6)
        return float(np.clip(min(into, section - into) / fade, 0.0, 1.0))
