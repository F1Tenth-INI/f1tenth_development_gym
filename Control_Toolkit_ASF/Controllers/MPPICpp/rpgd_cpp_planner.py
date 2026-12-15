"""RPGD Lite in C++ (`--CONTROLLER rpgd-cpp`): port of MPPILite/rpgd_jax_planner.py without JAX.

The gradient optimization (rpgd_process_observation_jax) runs in C++: each plan's cost (same car model and shared
cost as MPPI) is differentiated by reverse-mode AD (cpp/mppi_core/ad.hpp), followed by gradient clipping, an Adam step
and the control bounds, gradient_steps times. The plans run in parallel on a thread pool (one task per plan).
The population management (elites, time shift, resampling, Adam state shifts, warm start) is the JAX planner's,
in numpy, as here below.

Uses the cpu module, compiled on start if missing or outdated (autobuild.py, or build.sh by hand). Settings: MPPI_CPP_THREADS (None: hardware threads minus 2, at most batch_size), MPPI_CPP_HIGH_PRIORITY.
"""
import numpy as np

from Control_Toolkit_ASF.Controllers import template_planner
from Control_Toolkit_ASF.Controllers.MPPILite.opponent_cost_params import (
    opponent_params_array, prepare_opponent_predictions_np,
)
from Control_Toolkit_ASF.Controllers.MPPICpp.mppi_cpp_planner import load_wall_map
from utilities.car_files.vehicle_parameters import VehicleParameters
from utilities.render_utilities import RenderUtils
from utilities.Settings import Settings
from utilities.state_utilities import LINEAR_VEL_X_IDX, POSE_THETA_IDX, POSE_X_IDX, POSE_Y_IDX
from utilities.waypoint_utils import WaypointUtils

T_CONTROL = 0.04  # as rpgd_jax_planner.T_CONTROL

# rpgd_jax_planner.DEFAULT_COST_WEIGHTS (see there for comments), except the smoothness weights. temperature is MPPI only.
DEFAULT_COST_WEIGHTS = {
    'lateral': 5.0,
    'heading': 0.0,
    'speed': 0.0,
    'speed_factor': 1.0,
    'progress': 3.0,
    'border': 200.0,
    'border_margin': 0.1,
    'wall': 3000.0,
    'wall_margin': 0.3,
    'crash': 1000.0,
    'crash_margin': 0.15,
    'angular_control': 0.1,
    'translational_control': 0.01,
    'angular_smoothness': 1000.0,      # (steering change per step)^2
    'translational_smoothness': 3.0,  # (acceleration change per step)^2
    'terminal_lateral': 25.0,
    'terminal_heading': 5.0,
    'terminal_speed': 1000.0,
    'terminal_speed_factor': 1.0,
    'terminal_heading_bound': 500.0,
    'terminal_max_heading': 0.087,
    'temperature': 1.0,
}
COST_WEIGHT_NAMES = list(DEFAULT_COST_WEIGHTS.keys())  # field order of mppi::CostWeights



def load_cpu_module():
    """The cpu module, compiled first if it is missing or older than the C++ sources (autobuild.py)."""
    from Control_Toolkit_ASF.Controllers.MPPICpp.autobuild import load_module
    try:
        return load_module('cpu')
    except ImportError as e:
        raise ImportError(f'rpgd-cpp: no C++ module ({e})') from e


class RPGDCppPlanner(template_planner):

    def __init__(self, horizon=40, batch_size=8, gradient_steps=20, elite_size=4, control_smoothing_alpha=1.0,
                 quiet=False, n_threads=None, seed=0, fix_sent_controls=True, shift_steps=1):
        """fix_sent_controls: the first delay_steps controls of every plan are the controls already sent (still in
        the control delay) and are not optimized, so the plan starts where the car really is and the smoothness cost
        also penalizes the jump from the last sent control. False: all controls are optimized (as rpgd-lite-jax).
        shift_steps: steps the elite plans are shifted per control step (one control step passed; rpgd-lite-jax: 2)."""
        module = load_cpu_module()
        super().__init__()

        self.simulation_index = 0
        self.car_state = None
        self.waypoints = None
        self.imu_data = None
        self.car_state_history = []
        self.quiet = bool(quiet)

        self.render_utils = RenderUtils()
        self.waypoint_utils = WaypointUtils()

        self.angular_control = 0
        self.translational_control = 0
        self.control_index = 0

        self.dt = T_CONTROL
        self.batch_size = int(batch_size)
        self.horizon = int(horizon)
        self.elite_size = min(int(elite_size), self.batch_size)
        self.gradient_steps = int(gradient_steps)
        self.resampling_freq = 5
        self.shift_steps = int(shift_steps)
        self.fix_sent_controls = bool(fix_sent_controls)
        self.delay_steps = int(Settings.CONTROL_DELAY / self.dt)  # index of the control applied next, as in JAX
        self.sent_controls = np.zeros((self.delay_steps, 2), dtype=np.float32)  # sent, not applied yet (oldest first)
        self.control_smoothing_alpha = float(control_smoothing_alpha)
        self.last_executed_angular = 0.0
        self.last_executed_translational = 0.0
        self.cost_weights = dict(DEFAULT_COST_WEIGHTS)
        self.rng = np.random.default_rng(seed)

        self.optimal_trajectory = np.zeros((self.horizon, 10), dtype=np.float32)
        self.optimal_control_sequence = np.zeros((self.horizon, 2), dtype=np.float32)

        # Population state, as in the JAX planner
        self.elite_plans = None
        self.elite_costs = None
        self.iteration_count = 0
        self.warmstart_done = False
        self.adam_m = None
        self.adam_v = None
        self.adam_step = 0

        vp = VehicleParameters(Settings.CONTROLLER_CAR_PARAMETER_FILE)
        # Control bounds: steering = the car's steering lock (commands are physical), acceleration +-10 (the model clips to mu g)
        self.control_min = np.array([vp.s_min, -10.0], dtype=np.float32)
        self.control_max = np.array([vp.s_max, 10.0], dtype=np.float32)
        # Initial / resampled plans: 1 m/s^2 net of rolling resistance (commands are physical; below c_rr*g the car does not move)
        self.base_accel = float(vp.c_rr * vp.g) + 1.0
        car_params = vp.to_np_array().astype(np.float32)  # like the JAX RPGD planner: no FRICTION_FOR_CONTROLLER
        wall_distance, wall_meta, corners = load_wall_map(vp.length, vp.width)
        n = n_threads if n_threads is not None else getattr(Settings, 'MPPI_CPP_THREADS', None)
        self.rpgd = module.RPGD(
            n_threads=int(n) if n else 0, batch_size=self.batch_size, horizon=self.horizon, intermediate_steps=1,
            gradient_steps=self.gradient_steps,
            fixed_steps=self.delay_steps if self.fix_sent_controls else 0, max_waypoints=max(int(Settings.LOOK_AHEAD_STEPS), 1),
            dt=float(self.dt), learning_rate=0.03, grad_clip=5.0, control_min=self.control_min, control_max=self.control_max,  # lr was 0.01, tuned for the old ~1.6-3x command multipliers
            motor_pid=bool(Settings.MOTOR_PID_IN_CAR_MODEL), car_params=car_params,
            cost_weights=self._weights_array(), wall_distance=wall_distance, wall_meta=wall_meta, corners=corners,
            high_priority=bool(getattr(Settings, 'MPPI_CPP_HIGH_PRIORITY', True)))
        self.rpgd.set_opponent_params(opponent_params_array())
        if not self.quiet:
            print(f'Loading C++ RPGD Lite Planner on {self.rpgd.device_name}')

        self._costs = np.zeros(self.batch_size, dtype=np.float32)
        self._trajectories = np.zeros((self.batch_size, self.horizon, 10), dtype=np.float32)

    def _weights_array(self):
        return np.array([self.cost_weights[k] for k in COST_WEIGHT_NAMES], dtype=np.float32)

    def set_cost_weights(self, **weights):
        self.cost_weights.update(weights)
        self.rpgd.set_cost_weights(self._weights_array())

    def reset(self):
        super().reset()
        self.elite_plans = None
        self.iteration_count = 0
        self.adam_m = self.adam_v = None
        self.adam_step = 0
        self.last_executed_angular = self.last_executed_translational = 0.0
        self.sent_controls = np.zeros((self.delay_steps, 2), dtype=np.float32)

    def set_opponent_params(self, **params):
        """Replace opponent cost parameters (names: opponent_cost_params.OPPONENT_PARAM_NAMES)."""
        self.rpgd.set_opponent_params(opponent_params_array(**params))

    def optimize(self, state, waypoints, Q_batch, opponents=None):
        """Gradient steps on Q_batch (batch, horizon, 2) with the current Adam state (rpgd_process_observation_jax).
        opponents: optional (n_opponents, horizon, 3 or 6) predictions (prepare_opponent_predictions_np).
        Returns the final plans and their costs; updates the Adam state."""
        if opponents is not None and len(opponents) == 0:
            opponents = None
        Q = np.ascontiguousarray(Q_batch, dtype=np.float32).copy()
        self.adam_m = np.ascontiguousarray(self.adam_m, dtype=np.float32)
        self.adam_v = np.ascontiguousarray(self.adam_v, dtype=np.float32)
        self.rpgd.optimize(np.ascontiguousarray(state, dtype=np.float32),
                           np.ascontiguousarray(waypoints, dtype=np.float32),
                           Q, self.adam_m, self.adam_v, int(self.adam_step), self._costs, self._trajectories,
                           opponents=None if opponents is None else np.ascontiguousarray(opponents, dtype=np.float32))
        self.adam_step += self.gradient_steps
        return Q, self._costs.copy()

    def process_observation(self, controller_observation):
        s = np.asarray(self.get_car_state(controller_observation), dtype=np.float32)
        waypoints = np.asarray(controller_observation["next_waypoints"], dtype=np.float32)
        opponents = prepare_opponent_predictions_np(controller_observation.get("opponent_predictions"), self.horizon)

        # Step 1: population of full control sequences
        if self.elite_plans is None or self.iteration_count % self.resampling_freq == 0:
            Q_batch = self._initialize_or_resample_full_sequences(s, waypoints)
            self._reset_adam_states_for_resampling()
        else:
            Q_batch = self._time_shift_and_expand_elite_sequences()
            self._update_adam_states_for_time_shift()
        if self.fix_sent_controls and self.delay_steps > 0:
            Q_batch[:, :self.delay_steps] = self.sent_controls

        # Step 2: gradient optimization (C++)
        Q_batch, total_cost_batch = self.optimize(s, waypoints, Q_batch, opponents=opponents)

        # Step 3: best plan, elites for the next step
        best = int(np.argmin(total_cost_batch))
        Q_sequence = Q_batch[best]
        elite_indices = np.argsort(total_cost_batch, kind='stable')[:self.elite_size]
        self.elite_plans = Q_batch[elite_indices]
        self.elite_costs = total_cost_batch[elite_indices]

        self.rollout_trajectories = self._trajectories.copy()
        self.trajectory_costs = total_cost_batch
        self.optimal_trajectory = self._trajectories[best].copy()
        self.optimal_control_sequence = Q_sequence.copy()
        self.render_utils.update_mpc(
            rollout_trajectory=self.rollout_trajectories,
            optimal_trajectory=np.expand_dims(self.optimal_trajectory, axis=0),
        )

        raw_angular, raw_translational = Q_sequence[self.delay_steps]
        a = self.control_smoothing_alpha
        self.angular_control = a * float(raw_angular) + (1 - a) * self.last_executed_angular
        self.translational_control = a * float(raw_translational) + (1 - a) * self.last_executed_translational
        self.last_executed_angular = self.angular_control
        self.last_executed_translational = self.translational_control
        if self.delay_steps > 0:
            executed = np.array([[self.angular_control, self.translational_control]], dtype=np.float32)
            self.sent_controls = np.concatenate([self.sent_controls[1:], executed], axis=0)

        self.control_index += 1
        self.iteration_count += 1
        return float(self.angular_control), float(self.translational_control)

    # Population management: as in rpgd_jax_planner.RPGDPlanner

    def _sample_full_sequences(self, batch_size, warmstart_sequence=None):
        if warmstart_sequence is not None:
            noise = self.rng.standard_normal((batch_size, self.horizon, 2)) * np.array([0.05, 0.3])
            sequences = warmstart_sequence[None] + noise
        else:
            noise = self.rng.standard_normal((batch_size, self.horizon, 2)) * np.array([0.1, 0.5])
            sequences = np.array([0.0, self.base_accel]) + noise
        return np.clip(sequences, self.control_min, self.control_max).astype(np.float32)

    def _initialize_or_resample_full_sequences(self, current_state, waypoints):
        if self.elite_plans is None:
            warmstart_seq = None
            if not self.warmstart_done:
                warmstart_seq = self._generate_warmstart_control_sequence(current_state, waypoints)
                self.warmstart_done = True
            return self._sample_full_sequences(self.batch_size, warmstart_seq)
        new_sequences = self._sample_full_sequences(self.batch_size - self.elite_size)
        return np.concatenate([self.elite_plans, new_sequences], axis=0)

    def _time_shift_and_expand_elite_sequences(self):
        shift_steps = self.shift_steps
        shifted_elite = np.roll(self.elite_plans, shift=-shift_steps, axis=1)
        noise = self.rng.standard_normal((self.elite_size, shift_steps, 2)) * 0.1
        last_controls = np.repeat(self.elite_plans[:, -1:, :], shift_steps, axis=1)
        shifted_elite[:, -shift_steps:] = np.clip(last_controls + noise, self.control_min, self.control_max)
        new_sequences = self._sample_full_sequences(self.batch_size - self.elite_size)
        return np.concatenate([shifted_elite, new_sequences], axis=0).astype(np.float32)

    def _reset_adam_states_for_resampling(self):
        shape_new = (self.batch_size - self.elite_size, self.horizon, 2)
        if self.elite_plans is not None and self.adam_m is not None:
            # As in the JAX planner: keeps the moments of the first elite_size rows of the last batch
            self.adam_m = np.concatenate([self.adam_m[:self.elite_size], np.zeros(shape_new, np.float32)], axis=0)
            self.adam_v = np.concatenate([self.adam_v[:self.elite_size], np.zeros(shape_new, np.float32)], axis=0)
        elif self.elite_plans is None:
            self.adam_m = np.zeros((self.batch_size, self.horizon, 2), dtype=np.float32)
            self.adam_v = np.zeros((self.batch_size, self.horizon, 2), dtype=np.float32)
            self.adam_step = 0

    def _update_adam_states_for_time_shift(self):
        if self.adam_m is not None:
            shift_steps = 3
            self.adam_m = np.roll(self.adam_m, shift=-shift_steps, axis=1)
            self.adam_v = np.roll(self.adam_v, shift=-shift_steps, axis=1)
            self.adam_m[:, -shift_steps:] = 0.0
            self.adam_v[:, -shift_steps:] = 0.0

    def _generate_warmstart_control_sequence(self, current_state, waypoints):
        controls = np.zeros((self.horizon, 2), dtype=np.float32)
        x, y = float(current_state[POSE_X_IDX]), float(current_state[POSE_Y_IDX])
        heading, speed = float(current_state[POSE_THETA_IDX]), float(current_state[LINEAR_VEL_X_IDX])
        wp = np.asarray(waypoints)
        nearest_idx = int(np.argmin(np.sqrt((wp[:, 1] - x) ** 2 + (wp[:, 2] - y) ** 2)))
        for i in range(self.horizon):
            k = min(nearest_idx + i + 5, len(wp) - 1)
            heading_error = np.arctan2(wp[k, 2] - y, wp[k, 1] - x) - heading
            heading_error = np.arctan2(np.sin(heading_error), np.cos(heading_error))
            steering = np.clip(heading_error * 0.5, -0.3, 0.3)
            acceleration = np.clip((wp[k, 5] - speed) * 2.0, -3.0, 3.0)
            controls[i] = steering, acceleration
            x += speed * np.cos(heading) * self.dt
            y += speed * np.sin(heading) * self.dt
            heading += speed * np.tan(steering) / 2.5 * self.dt
            speed = np.clip(speed + acceleration * self.dt, 0.1, 15.0)
        return controls
