"""MPPI Lite in C++: plain C++ threads on any CPU (macOS, Linux, the car) or SYCL on Intel GPUs.

Same sampling, car model (ODE:pacejka), costs and weighting as mppi_lite_jax_planner.py. Each sample's rollout and
cost run in one CPU thread task or one GPU work-item (see cpp/mppi_core/mppi.hpp).

The C++ module is compiled on start if it is missing or outdated (autobuild.py). By hand, see build.sh:
    pip install nanobind && Control_Toolkit_ASF/Controllers/MPPICpp/build.sh          # CPU backend
    source /opt/intel/oneapi/setvars.sh && .../build.sh sycl                           # Intel GPU backend

Settings (utilities/Settings.py, also on the command line, e.g. --MPPI_CPP_BACKEND sycl):
  MPPI_CPP_BACKEND: 'cpu', 'sycl' or None (sycl if it is built and loads, else cpu)
  MPPI_CPP_THREADS: cpu backend, number of threads. None: hardware threads minus 2 (minus 1 below 8)
  MPPI_CPP_DEVICE:  sycl backend, 'gpu', 'cpu' or None (SYCL's default device, which prefers a GPU)
  MPPI_CPP_AUTO_BUILD: compile the module on start if it is missing or older than the C++ sources (default True)
  MPPI_CPP_HIGH_PRIORITY: cpu backend, raise the planner threads' priority (macOS QoS user-interactive; Linux nice
                    -10 with root / CAP_SYS_NICE). Fewer timing spikes when other processes load the CPU
  MPPI_CPP_RESIDUAL*: learn the error of the car model while driving (cpu backend), see residual_learner.py
"""
import os

import numpy as np
import yaml
from PIL import Image
from scipy import ndimage

from Control_Toolkit_ASF.Controllers import template_planner
from utilities.car_files.vehicle_parameters import VehicleParameters
from utilities.map_scale import scale_map_metadata
from utilities.render_utilities import RenderUtils
from utilities.Settings import Settings
from utilities.waypoint_utils import WaypointUtils


def load_backend(backend):
    """The compiled module of a backend ('cpu' or 'sycl'), None: sycl if available, else cpu.
    Compiles it first if it is missing or older than the C++ sources (see autobuild.py)."""
    from Control_Toolkit_ASF.Controllers.MPPICpp.autobuild import load_module
    errors = {}
    for name in ([backend] if backend else ['sycl', 'cpu']):
        try:
            return name, load_module(name)
        except ImportError as e:  # not buildable here, or (sycl) the oneAPI runtime is not on the library path
            errors[name] = e
    details = '; '.join(f'{k}: {v}' for k, v in errors.items())
    raise ImportError(
        f'mppi-cpp: no C++ backend available ({details}). Build it with Control_Toolkit_ASF/Controllers/MPPICpp/build.sh '
        f'(CPU) or build.sh sycl (Intel GPU, source oneAPI\'s setvars.sh first, also before running).')


# The JAX planner's weights (see mppi_lite_jax_planner.DEFAULT_COST_WEIGHTS for comments), except angular_smoothness
DEFAULT_COST_WEIGHTS = {
    'lateral': 5.0,
    'heading': 2.0,
    'speed': 0.0,
    'speed_factor': 0.0,
    'progress': 3.0,
    'border': 200.0,
    'border_margin': 0.1,
    'wall': 200.0,
    'wall_margin': 0.3,
    'crash': 1000.0,
    'crash_margin': 0.15,
    'angular_control': 0.1,
    'translational_control': 0.01,
    'angular_smoothness': 100.0,  # mppi-lite-jax: 1.0. Works with smooth sampling noise only, see README
    'translational_smoothness': 0.01,
    'terminal_lateral': 25.0,
    'terminal_heading': 5.0,
    'terminal_speed': 1000.0,
    'terminal_speed_factor': 1.0,
    'terminal_heading_bound': 500.0,
    'terminal_max_heading': 0.087,
    'temperature': 3.0,
}
# Field order of mppi::CostWeights in cpp/mppi_core/cost.hpp
COST_WEIGHT_NAMES = list(DEFAULT_COST_WEIGHTS.keys())


def load_wall_map(car_length, car_width):
    """Wall distance grid of the current map, as in shared_cost_jax.load_wall_map.
    Returns (distance (H, W), [origin_x, origin_y, cos, sin, resolution], body corners (4, 2))."""
    yaml_path = Settings.MAP_CONFIG_FILE
    with open(yaml_path, 'r') as f:
        metadata = scale_map_metadata(yaml.safe_load(f))
    image = np.array(Image.open(os.path.join(os.path.dirname(yaml_path), metadata['image'])).transpose(Image.FLIP_TOP_BOTTOM))
    if image.ndim == 3:
        image = image[..., 0]
    resolution = float(metadata['resolution'])
    distance = resolution * ndimage.distance_transform_edt(image.astype(np.float64) > 128.0)
    if Settings.BLANK_MAP:
        distance = np.full_like(distance, 1e3)
    origin = metadata['origin']
    meta = np.array([origin[0], origin[1], np.cos(origin[2]), np.sin(origin[2]), resolution], dtype=np.float32)
    half_l, half_w = 0.5 * car_length, 0.5 * car_width
    corners = np.array([[-half_l, half_w], [-half_l, -half_w], [half_l, -half_w], [half_l, half_w]], dtype=np.float32)
    return np.ascontiguousarray(distance, dtype=np.float32), meta, corners


class MPPICppPlanner(template_planner):

    def __init__(self, backend=None, device=None, n_threads=None, noise_knot_spacing=None):
        """noise_knot_spacing: smooth sampling noise, independent values every that many steps, linearly
        interpolated in between. 1: independent noise at every step (white, as mppi-lite-jax). None: default."""
        backend = backend if backend is not None else getattr(Settings, 'MPPI_CPP_BACKEND', None)
        residual = getattr(Settings, 'MPPI_CPP_RESIDUAL', None)
        if residual not in (None, 'mlp'):
            raise ValueError(f"MPPI_CPP_RESIDUAL must be None or 'mlp', got {residual!r}")
        if residual and backend == 'sycl':
            raise ValueError('MPPI_CPP_RESIDUAL needs the cpu backend (MPPI_CPP_BACKEND)')
        self.backend, module = load_backend('cpu' if residual else backend)
        super().__init__()

        self.simulation_index = 0
        self.car_state = None
        self.waypoints = None
        self.imu_data = None
        self.car_state_history = []

        self.render_utils = RenderUtils()
        self.waypoint_utils = WaypointUtils()

        self.angular_control = 0
        self.translational_control = 0
        self.control_index = 0

        self.dt = Settings.TIMESTEP_CONTROL
        self.batch_size = 512
        self.horizon = 35
        self.intermediate_steps = 2
        self.noise_std = (0.1, 0.6)  # [steering, acceleration] sampling noise
        self.noise_knot_spacing = int(noise_knot_spacing) if noise_knot_spacing is not None else 4
        self.n_render = 20           # rollouts copied back for rendering

        self.delay_steps = int(round(Settings.CONTROL_DELAY / self.dt))
        self.cost_weights = dict(DEFAULT_COST_WEIGHTS)

        vp = VehicleParameters(Settings.CONTROLLER_CAR_PARAMETER_FILE)
        car_params = vp.to_np_array().astype(np.float32)
        if Settings.FRICTION_FOR_CONTROLLER is not None:
            car_params[0] = Settings.FRICTION_FOR_CONTROLLER
        mu = float(car_params[0])
        steering_limit = vp.s_max
        accel_limit = min(vp.a_max, mu * vp.g)
        brake_limit = max(vp.a_min, -mu * vp.g)
        wall_distance, wall_meta, corners = load_wall_map(vp.length, vp.width)

        if self.backend == 'sycl':
            device_arg = device if device is not None else (getattr(Settings, 'MPPI_CPP_DEVICE', None) or '')
        else:
            n = n_threads if n_threads is not None else getattr(Settings, 'MPPI_CPP_THREADS', None)
            device_arg = int(n) if n else 0
        self.mppi = module.Planner(
            device=device_arg, batch_size=self.batch_size, horizon=self.horizon,
            intermediate_steps=self.intermediate_steps, delay_steps=self.delay_steps,
            max_waypoints=max(int(Settings.LOOK_AHEAD_STEPS), 1), n_render=self.n_render, dt=float(self.dt),
            noise_std=np.array(self.noise_std, dtype=np.float32), noise_knot_spacing=self.noise_knot_spacing,
            control_min=np.array([-steering_limit, brake_limit], dtype=np.float32),
            control_max=np.array([steering_limit, accel_limit], dtype=np.float32),
            motor_pid=bool(Settings.MOTOR_PID_IN_CAR_MODEL), seed=0,
            car_params=car_params, cost_weights=self._weights_array(),
            wall_distance=wall_distance, wall_meta=wall_meta, corners=corners,
            high_priority=bool(getattr(Settings, 'MPPI_CPP_HIGH_PRIORITY', True)))
        print(f'Loading C++ MPPI Lite Planner ({self.backend} backend) on {self.mppi.device_name}')

        self.sent_controls = np.zeros((self.delay_steps, 2), dtype=np.float32)
        self._plan = np.zeros((self.horizon, 2), dtype=np.float32)
        self._trajectory = np.zeros((self.horizon, 10), dtype=np.float32)
        self._costs = np.zeros(self.batch_size, dtype=np.float32)
        self._rollouts = np.zeros((self.n_render, self.horizon, 10), dtype=np.float32)

        # Learned residual of the car model (residual_learner.py)
        self.learner = None
        self.speed_limit = None
        self.applied = []  # residual features [r, v_x, v_y, steering angle, controls] of the last 2 control steps
        if residual:
            from Control_Toolkit_ASF.Controllers.MPPICpp.residual_learner import ResidualLearner
            self.learner = ResidualLearner(
                publish=lambda arrays: self.mppi.set_residual(**arrays), model_steps=self.model_steps,
                nominal=[*car_params, self.dt, self.intermediate_steps, self.delay_steps, Settings.MOTOR_PID_IN_CAR_MODEL],
                smoothing=Settings.MPPI_CPP_RESIDUAL_SMOOTHING, memory=Settings.MPPI_CPP_RESIDUAL_MEMORY, save_file=Settings.MPPI_CPP_RESIDUAL_SAVE_FILE,
                load_file=Settings.MPPI_CPP_RESIDUAL_LOAD_FILE, learn=Settings.MPPI_CPP_RESIDUAL_LEARN)

    def _weights_array(self):
        return np.array([self.cost_weights[k] for k in COST_WEIGHT_NAMES], dtype=np.float32)

    def set_cost_weights(self, **weights):
        self.cost_weights.update(weights)
        self.mppi.set_cost_weights(self._weights_array())

    def reset(self):
        super().reset()
        self.mppi.reset()
        self.sent_controls = np.zeros((self.delay_steps, 2), dtype=np.float32)
        self.applied = []
        if self.learner is not None:
            self.learner.reset()

    def model_steps(self, states, controls):
        """One control step of the car model alone, without the residual: states (n, 10), controls (n, 2)"""
        states = np.ascontiguousarray(states, dtype=np.float32)
        out = np.zeros_like(states)
        self.mppi.model_steps(states, np.ascontiguousarray(controls, dtype=np.float32), out)
        return out

    def _prepare_residual(self, state):
        """Before plan(): the two steps before this state, and the speed limit of MPPI_CPP_RESIDUAL_SPEED_RAMP and
        the uncertainty penalty. That one fades in between 2500 and 5000 transitions: with less data nearly everything is
        unfamiliar, standing still is the cheapest plan and the car never collects more."""
        now = np.r_[state[[0, 1, 2, 9]], 0.0, 0.0].astype(np.float32)
        history = ([now, now] + self.applied)[-2:]
        self.mppi.set_history(np.ascontiguousarray(history, dtype=np.float32))
        fade_in = np.clip(len(self.learner.X) / 2500 - 1, 0, 1)
        self.mppi.set_uncertainty_weight(float(fade_in * Settings.MPPI_CPP_RESIDUAL_UNCERTAINTY_WEIGHT))
        if Settings.MPPI_CPP_RESIDUAL_SPEED_RAMP is not None:
            start, step, end = Settings.MPPI_CPP_RESIDUAL_SPEED_RAMP
            limit = start + step * self.learner.fits
            limit = float(limit) if limit < end else 1e9
            if limit != self.speed_limit:
                self.speed_limit = limit
                self.mppi.set_speed_limit(limit)
                print('[residual] speed limit ' + ('off' if limit == 1e9 else f'{limit:.1f} m/s'), flush=True)

    def plan(self, state, waypoints, noise=None):
        """One MPPI step. noise: optional (batch, horizon, 2) instead of the internal RNG (tests)."""
        self.mppi.plan(np.ascontiguousarray(state, dtype=np.float32),
                       np.ascontiguousarray(waypoints, dtype=np.float32),
                       np.ascontiguousarray(self.sent_controls, dtype=np.float32),
                       None if noise is None else np.ascontiguousarray(noise, dtype=np.float32),
                       self._plan, self._trajectory, self._costs, self._rollouts)
        return self._plan.copy()

    def process_observation(self, controller_observation):
        state = self.get_car_state(controller_observation)
        if self.learner is not None:
            self._prepare_residual(state)
        Q_sequence = self.plan(state, controller_observation["next_waypoints"])
        if self.learner is not None:
            # Q_sequence[0] is applied until the next step: with a delay, the oldest control in the delay buffer
            self.applied = [*self.applied, np.r_[state[[0, 1, 2, 9]], Q_sequence[0]]][-2:]
            self.learner.observe(state, Q_sequence[0])

        self.rollout_trajectories = self._rollouts.copy()
        self.trajectory_costs = self._costs.copy()
        self.optimal_trajectory = self._trajectory.copy()
        self.render_utils.update_mpc(
            rollout_trajectory=self.rollout_trajectories,
            optimal_trajectory=np.expand_dims(self.optimal_trajectory, axis=0),
        )

        # Q_sequence[:delay_steps] are the controls already in the delay buffer; this one is applied next
        self.angular_control, self.translational_control = Q_sequence[self.delay_steps]
        if self.delay_steps > 0:
            self.sent_controls = np.concatenate([self.sent_controls[1:], Q_sequence[self.delay_steps][None]], axis=0)
        self.control_index += 1
        return float(self.angular_control), float(self.translational_control)
