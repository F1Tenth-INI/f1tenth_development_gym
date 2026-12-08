"""PyTorch port of the MPPI Lite planner (mppi_lite_jax_planner.py).

Same sampling, car model (ODE:pacejka), costs and weighting as the JAX version, but runs on any
PyTorch device: Intel GPUs (integrated Arc, e.g. Core Ultra 'xpu'), NVIDIA ('cuda'), Apple ('mps') or the CPU.

Settings (utilities/Settings.py, also as --MPPI_TORCH_... on the command line):
  MPPI_TORCH_DEVICE: 'xpu', 'cuda', 'mps' or 'cpu'. None: the first available of xpu, cuda, mps, cpu.
  MPPI_TORCH_COMPILE: torch.compile the car model and the cost. None: on for GPUs, off on the CPU. It fuses the
    ~100 small kernels of every car step into a few, which matters most on a GPU. On XPU it needs the Triton XPU
    backend that ships with the PyTorch XPU wheels; if compiling fails the planner falls back to eager mode.
  MPPI_TORCH_COMPILE_STEPS: horizon steps per compiled call. The horizon loop is unrolled inside a compiled call,
    so more steps mean fewer calls from Python (faster) but a longer compile. Compiling happens when the planner
    is created and is cached on disk for later runs.

Intel GPU install: pip install torch --index-url https://download.pytorch.org/whl/xpu
"""
import os
import sys
from functools import partial

import numpy as np
import torch
import yaml
from PIL import Image
from scipy import ndimage

from Control_Toolkit_ASF.Controllers import template_planner
from utilities.car_files.vehicle_parameters import VehicleParameters
from utilities.map_scale import scale_map_metadata
from utilities.render_utilities import RenderUtils
from utilities.Settings import Settings
from utilities.state_utilities import LINEAR_VEL_X_IDX, POSE_THETA_IDX, POSE_X_IDX, POSE_Y_IDX
from utilities.waypoint_utils import (
    WP_D_LEFT_IDX,
    WP_D_RIGHT_IDX,
    WP_PSI_IDX,
    WP_VX_IDX,
    WP_X_IDX,
    WP_Y_IDX,
    WaypointUtils,
)

# Same weights as the JAX planner, so both behave the same. See mppi_lite_jax_planner.DEFAULT_COST_WEIGHTS for comments.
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
    'angular_smoothness': 1.0,
    'translational_smoothness': 0.01,
    'terminal_lateral': 25.0,
    'terminal_heading': 5.0,
    'terminal_speed': 1000.0,
    'terminal_speed_factor': 1.0,
    'terminal_heading_bound': 500.0,
    'terminal_max_heading': 0.087,
    'temperature': 3.0,
    'filter_tolerance': 20.0,
    'filter_clearance': 0.4,
}

CAR_PARAM_NAMES = ['mu', 'lf', 'lr', 'h_cg', 'm', 'I_z', 'g', 'B_f', 'C_f', 'D_f', 'E_f', 'B_r', 'C_r', 'D_r', 'E_r',
                   'servo_p', 's_min', 's_max', 'sv_min', 'sv_max', 'a_min', 'a_max', 'v_min', 'v_max', 'v_switch',
                   'steering_diff_low', 'c_rr', 'v_dead', 'curve_resistance_factor', 'brake_multiplier',
                   'accel_multiplier', 'steering_multiplier']


def select_device():
    requested = getattr(Settings, 'MPPI_TORCH_DEVICE', None)
    if requested:
        return torch.device(requested)
    if hasattr(torch, 'xpu') and torch.xpu.is_available():
        return torch.device('xpu')
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


# ---------------------------------------------------------------------------------------------------------------------
# Car model: batched port of dynamic_model_pacejka_jax.car_dynamics_pacejka_jax with ode_model='ODE:pacejka'
# (the model the JAX planner uses). All state tensors are (B,), car parameters p are Python floats.
# ---------------------------------------------------------------------------------------------------------------------

def car_dynamics_pacejka_torch(state, control, p, dt, intermediate_steps=1, motor_pid=False):
    """state (B, 10), control (B, 2) -> next state (B, 10)."""
    psi_dot, v_x, v_y, psi = state[:, 0], state[:, 1], state[:, 2], state[:, 3]
    s_x, s_y, delta = state[:, 6], state[:, 7], state[:, 9]
    desired_steering_angle = control[:, 0] * p['steering_multiplier']
    translational_control = control[:, 1]
    dt_sub = dt / intermediate_steps
    max_a_friction = p['mu'] * p['g']
    speed_error_integral = torch.zeros_like(v_x)

    for _ in range(intermediate_steps):
        # Servo (proportional) and steering constraints
        steering_difference = desired_steering_angle - delta
        delta_dot = (steering_difference.abs() > p['steering_diff_low']).to(v_x.dtype) * steering_difference * p['servo_p']
        delta_dot = delta_dot.clamp(p['sv_min'], p['sv_max'])
        at_limit = ((delta <= p['s_min']) & (delta_dot <= 0.0)) | ((delta >= p['s_max']) & (delta_dot >= 0.0))
        delta_dot = (delta_dot * (~at_limit).to(v_x.dtype)).clamp(p['sv_min'], p['sv_max'])

        if motor_pid:
            speed_kp = 10.0 * p['a_max'] / max(p['v_max'], 1e-3)
            speed_ki = 0.5 * speed_kp
            speed_error = translational_control - v_x
            speed_error_integral = (speed_error_integral + speed_error * dt_sub).clamp(-5.0, 5.0)
            v_x_dot = speed_kp * speed_error + speed_ki * speed_error_integral
        else:
            v_x_dot = translational_control

        # Brake / accel multipliers (tanh form)
        tanh_term = torch.tanh(25.0 * v_x_dot)
        sig_neg = 0.5 * (1.0 - tanh_term)
        sig_pos = 0.5 * (1.0 + tanh_term)
        neutral = torch.relu(1.0 - sig_neg - sig_pos)
        v_x_dot = v_x_dot * (sig_neg * p['brake_multiplier'] + sig_pos * p['accel_multiplier'] + neutral)

        # Acceleration constraints
        vel = torch.where(v_x == 0.0, torch.full_like(v_x, 1.0e-4), v_x)
        pos_limit = torch.where(vel > p['v_switch'], p['a_max'] * p['v_switch'] / vel, torch.full_like(vel, p['a_max']))
        blocked = ((v_x < p['v_min']) & (v_x_dot < 0.0)) | ((v_x > p['v_max']) & (v_x_dot > 0.0))
        v_x_dot = torch.where(blocked, torch.zeros_like(v_x_dot), v_x_dot)
        v_x_dot = torch.minimum(v_x_dot.clamp(min=p['a_min']), pos_limit).clamp(-max_a_friction, max_a_friction)

        smooth_sign = v_x / torch.sqrt(v_x * v_x + p['v_dead'] ** 2)
        v_x_dot = (v_x_dot - p['c_rr'] * p['g'] * smooth_sign).clamp(-max_a_friction, max_a_friction)

        # Pacejka lateral forces
        lf, lr, m = p['lf'], p['lr'], p['m']
        v_x_safe = v_x.abs().clamp(min=1.0e-3)
        alpha_f = -torch.atan((v_y + psi_dot * lf) / v_x_safe) + torch.sign(v_x) * delta
        alpha_r = -torch.atan((v_y - psi_dot * lr) / v_x_safe)
        F_zf = m * (-v_x_dot * p['h_cg'] + p['g'] * lr) / (lr + lf)
        F_zr = m * (v_x_dot * p['h_cg'] + p['g'] * lf) / (lr + lf)
        B_f, B_r = p['B_f'], p['B_r']
        F_yf = p['mu'] * F_zf * p['D_f'] * torch.sin(
            p['C_f'] * torch.atan(B_f * alpha_f - p['E_f'] * (B_f * alpha_f - torch.atan(B_f * alpha_f))))
        F_yr = p['mu'] * F_zr * p['D_r'] * torch.sin(
            p['C_r'] * torch.atan(B_r * alpha_r - p['E_r'] * (B_r * alpha_r - torch.atan(B_r * alpha_r))))
        lat_scale = torch.sqrt((1.0 - (v_x_dot / max_a_friction) ** 2).clamp(min=1.0e-4))
        F_yf = F_yf * lat_scale
        F_yr = F_yr * lat_scale

        # Cornering resistance (no gradient, as in the JAX model). hypot, not sqrt(F_yf² + F_yr²): compiled on Intel
        # XPU (Triton), sqrt(0) gives NaN, and both forces are exactly 0 when driving straight
        cornering = -p['curve_resistance_factor'] * torch.hypot(F_yf, F_yr) / m * smooth_sign
        v_x_dot_p = (v_x_dot + cornering.detach()).clamp(-max_a_friction, max_a_friction)

        cos_delta, sin_delta = torch.cos(delta), torch.sin(delta)
        d_s_x = v_x * torch.cos(psi) - v_y * torch.sin(psi)
        d_s_y = v_x * torch.sin(psi) + v_y * torch.cos(psi)
        d_v_x = v_x_dot_p - F_yf * sin_delta / m + v_y * psi_dot
        d_v_y = (F_yr + F_yf * cos_delta) / m - v_x * psi_dot
        d_psi_dot = (-lr * F_yr + lf * F_yf * cos_delta) / p['I_z']

        s_x = s_x + dt_sub * d_s_x
        s_y = s_y + dt_sub * d_s_y
        delta = (delta + dt_sub * delta_dot).clamp(p['s_min'], p['s_max'])
        v_x_new = v_x + dt_sub * d_v_x
        v_y = v_y + dt_sub * d_v_y
        psi = psi + dt_sub * psi_dot
        psi = torch.atan2(torch.sin(psi), torch.cos(psi))
        psi_dot = psi_dot + dt_sub * d_psi_dot
        v_x = v_x_new

    slip_angle = torch.atan(v_y / torch.where(v_x < 1.0e-3, torch.full_like(v_x, 1.0e-3), v_x))
    return torch.stack([psi_dot, v_x, v_y, psi, torch.cos(psi), torch.sin(psi), s_x, s_y, slip_angle, delta], dim=-1)


def car_rollout_chunk_torch(s0, Q, p, dt, intermediate_steps=1, motor_pid=False):
    """s0 (B, 10), Q (B, H, 2) -> trajectory (B, H, 10), the states after each control. Unrolled when compiled."""
    states = []
    s = s0
    for t in range(Q.shape[1]):
        s = car_dynamics_pacejka_torch(s, Q[:, t], p, dt, intermediate_steps, motor_pid)
        states.append(s)
    return torch.stack(states, dim=1)


def car_rollout_torch(s0, Q, p, dt, intermediate_steps=1, motor_pid=False, chunk_fn=None, chunk_steps=1):
    """Rollout in chunks of chunk_steps horizon steps, each one call of chunk_fn (e.g. a compiled
    car_rollout_chunk_torch). Without chunk_fn the whole horizon is one eager call."""
    if chunk_fn is None:
        return car_rollout_chunk_torch(s0, Q, p, dt, intermediate_steps, motor_pid)
    parts = []
    s = s0
    for start in range(0, Q.shape[1], chunk_steps):
        traj = chunk_fn(s, Q[:, start:start + chunk_steps], p, dt, intermediate_steps, motor_pid)
        parts.append(traj)
        s = traj[:, -1]
    return torch.cat(parts, dim=1)


# ---------------------------------------------------------------------------------------------------------------------
# Costs: batched port of shared_cost_jax.py
# ---------------------------------------------------------------------------------------------------------------------

def load_wall_map_torch(car_length, car_width, device):
    """Wall distance grid of the current map (same as shared_cost_jax.load_wall_map)."""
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
    half_l, half_w = 0.5 * car_length, 0.5 * car_width
    return {
        'distance': torch.tensor(distance, dtype=torch.float32, device=device),  # row 0 = lowest y
        'origin': (float(origin[0]), float(origin[1])),
        'rotation': (float(np.cos(origin[2])), float(np.sin(origin[2]))),
        'resolution': resolution,
        # Body corners in the car frame: rl, rr, fr, fl
        'corners': torch.tensor([[-half_l, half_w], [-half_l, -half_w], [half_l, -half_w], [half_l, half_w]],
                                dtype=torch.float32, device=device),
    }


def wall_distance_torch(states, wall_map):
    """states (..., 10) -> distance (...) of the closest body corner to a wall. Outside the map counts as in the wall."""
    theta = states[..., POSE_THETA_IDX, None]
    c, s = torch.cos(theta), torch.sin(theta)
    corners = wall_map['corners']
    x = states[..., POSE_X_IDX, None] + c * corners[:, 0] - s * corners[:, 1] - wall_map['origin'][0]
    y = states[..., POSE_Y_IDX, None] + s * corners[:, 0] + c * corners[:, 1] - wall_map['origin'][1]
    oc, os_ = wall_map['rotation']
    u = (x * oc + y * os_) / wall_map['resolution'] - 0.5
    v = (-x * os_ + y * oc) / wall_map['resolution'] - 0.5
    grid = wall_map['distance']
    height, width = grid.shape
    flat = grid.reshape(-1)
    inside = (u >= -0.5) & (u < width - 0.5) & (v >= -0.5) & (v < height - 0.5)
    col, row = torch.floor(u), torch.floor(v)
    fu, fv = u - col, v - row
    col, row = col.long(), row.long()

    def at(r, cc):
        return flat[r.clamp(0, height - 1) * width + cc.clamp(0, width - 1)]

    distance = ((1 - fv) * ((1 - fu) * at(row, col) + fu * at(row, col + 1))
                + fv * ((1 - fu) * at(row + 1, col) + fu * at(row + 1, col + 1)))
    return torch.where(inside, distance, torch.zeros_like(distance)).amin(dim=-1)


def raceline_errors_torch(states, waypoints):
    """states (..., 10), waypoints (W, 10) -> nearest waypoint (..., 10), lateral offset (...), heading error (...)."""
    dx = states[..., POSE_X_IDX, None] - waypoints[:, WP_X_IDX]
    dy = states[..., POSE_Y_IDX, None] - waypoints[:, WP_Y_IDX]
    wp = waypoints[torch.argmin(dx * dx + dy * dy, dim=-1)]
    psi = wp[..., WP_PSI_IDX]
    dx = states[..., POSE_X_IDX] - wp[..., WP_X_IDX]
    dy = states[..., POSE_Y_IDX] - wp[..., WP_Y_IDX]
    lateral = -torch.sin(psi) * dx + torch.cos(psi) * dy
    diff = states[..., POSE_THETA_IDX] - psi
    heading_error = torch.atan2(torch.sin(diff), torch.cos(diff))
    return wp, lateral, heading_error


def stage_cost_torch(states, controls, waypoints, w, wall_map):
    wp, lateral, heading_error = raceline_errors_torch(states, waypoints)
    edge_distance = torch.minimum(wp[..., WP_D_LEFT_IDX] - lateral, wp[..., WP_D_RIGHT_IDX] + lateral)
    border_cost = w['border'] * torch.relu(w['border_margin'] - edge_distance) ** 2

    wall_distance = wall_distance_torch(states, wall_map)
    wall_cost = w['wall'] * torch.relu(w['wall_margin'] - wall_distance) ** 2
    crash_cost = w['crash'] * (wall_distance < w['crash_margin']).to(states.dtype)

    v = states[..., LINEAR_VEL_X_IDX]
    speed_cost = w['speed'] * (v - w['speed_factor'] * wp[..., WP_VX_IDX]) ** 2
    progress_cost = -w['progress'] * v * torch.cos(heading_error)

    tracking_cost = w['lateral'] * lateral ** 2 + w['heading'] * heading_error ** 2
    control_cost = w['angular_control'] * controls[..., 0].abs() + w['translational_control'] * controls[..., 1].abs()
    return tracking_cost + speed_cost + progress_cost + border_cost + wall_cost + crash_cost + control_cost


def terminal_cost_torch(states, waypoints, w):
    wp, lateral, heading_error = raceline_errors_torch(states, waypoints)
    tracking_cost = w['terminal_lateral'] * lateral ** 2 + w['terminal_heading'] * heading_error ** 2
    heading_bound_cost = w['terminal_heading_bound'] * torch.relu(heading_error.abs() - w['terminal_max_heading']) ** 2
    speed_cost = w['terminal_speed'] * torch.relu(
        states[..., LINEAR_VEL_X_IDX] - w['terminal_speed_factor'] * wp[..., WP_VX_IDX]) ** 2
    return tracking_cost + heading_bound_cost + speed_cost


def cost_batch_sequence_torch(state_batch, Q_batch, waypoints, w, wall_map):
    """state_batch (B, H, 10), Q_batch (B, H, 2) -> cost per step (B, H)."""
    costs = stage_cost_torch(state_batch, Q_batch, waypoints, w, wall_map)
    control_diff = Q_batch[:, 1:] - Q_batch[:, :-1]
    smoothness = (w['angular_smoothness'] * control_diff[..., 0] ** 2
                  + w['translational_smoothness'] * control_diff[..., 1] ** 2)
    terminal = terminal_cost_torch(state_batch[:, -1], waypoints, w)
    return torch.cat([costs[:, :1], costs[:, 1:-1] + smoothness[:, :-1],
                      (costs[:, -1] + smoothness[:, -1] + terminal)[:, None]], dim=1)


# ---------------------------------------------------------------------------------------------------------------------
# MPPI step
# ---------------------------------------------------------------------------------------------------------------------

def mppi_rollouts_torch(state, base_Q, noise, sent_controls, control_limits, waypoints, w, wall_map, p,
                        delay_steps, dt, intermediate_steps, motor_pid,
                        rollout_fn=car_rollout_torch, cost_fn=cost_batch_sequence_torch):
    """Samples around base_Q, rolls them out and returns (weighted plan, its trajectory, rollouts, total costs).
    rollout_fn and cost_fn may use torch.compile'd code (see MPPILiteTorchPlanner)."""
    batch_size = noise.shape[0]
    Q_batch = base_Q[None].expand(batch_size, -1, -1) + noise
    Q_batch = torch.minimum(torch.maximum(Q_batch, control_limits[0]), control_limits[1])
    if delay_steps > 0:
        # The first delay_steps controls are already in the delay buffer
        Q_batch = torch.cat([sent_controls[None].expand(batch_size, -1, -1), Q_batch[:, delay_steps:]], dim=1)

    s_batch = state[None].expand(batch_size, -1)
    traj_batch = rollout_fn(s_batch, Q_batch, p, dt, intermediate_steps, motor_pid)
    total_cost = cost_fn(traj_batch, Q_batch, waypoints, w, wall_map).sum(dim=1)

    weights = torch.softmax(-(total_cost - total_cost.min()) / w['temperature'], dim=0)
    Q_sequence = (Q_batch * weights[:, None, None]).sum(dim=0)
    optimal_trajectory = rollout_fn(state[None], Q_sequence[None], p, dt, intermediate_steps, motor_pid)[0]
    return Q_sequence, optimal_trajectory, traj_batch, total_cost


def savgol_filter_torch(Q_sequence, window):
    """Quadratic Savitzky-Golay smoothing along the horizon, edges padded by repetition."""
    offsets = np.arange(window) - window // 2
    kernel = np.linalg.pinv(np.vander(offsets, 3, increasing=True))[0]
    kernel = torch.tensor(kernel, dtype=Q_sequence.dtype, device=Q_sequence.device)
    half = window // 2
    padded = torch.cat([Q_sequence[:1].expand(half, -1), Q_sequence, Q_sequence[-1:].expand(half, -1)], dim=0)
    # conv1d is a correlation, so the kernel is used as is (jnp.convolve with the flipped kernel)
    return torch.nn.functional.conv1d(padded.T[:, None], kernel[None, None])[:, 0].T


class MPPILiteTorchPlanner(template_planner):

    def __init__(self, device=None):
        self.device = torch.device(device) if device is not None else select_device()
        print(f'Loading PyTorch MPPI Lite Planner on {self.device}')
        if self.device.type == 'xpu':
            print(f'Intel GPU: {torch.xpu.get_device_name(self.device)}')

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
        self.plan_filter_window = 0  # Savitzky-Golay window on the weighted plan, 0: off (see the JAX planner)

        self.delay_steps = int(round(Settings.CONTROL_DELAY / self.dt))
        self.cost_weights = dict(DEFAULT_COST_WEIGHTS)
        self.motor_pid = bool(Settings.MOTOR_PID_IN_CAR_MODEL)

        vp = VehicleParameters(Settings.CONTROLLER_CAR_PARAMETER_FILE)
        car_params_array = vp.to_np_array().astype(np.float32)
        if Settings.FRICTION_FOR_CONTROLLER is not None:
            car_params_array[0] = Settings.FRICTION_FOR_CONTROLLER
        self.car_params = {name: float(value) for name, value in zip(CAR_PARAM_NAMES, car_params_array)}

        mu = self.car_params['mu']
        steering_limit = vp.s_max / vp.steering_multiplier
        accel_limit = min(vp.a_max, mu * vp.g) / vp.accel_multiplier
        brake_limit = max(vp.a_min, -mu * vp.g) / vp.brake_multiplier
        self.control_limits = torch.tensor([[-steering_limit, brake_limit], [steering_limit, accel_limit]],
                                           dtype=torch.float32, device=self.device)
        self.noise_scale = torch.tensor(self.noise_std, dtype=torch.float32, device=self.device)

        self.wall_map = load_wall_map_torch(vp.length, vp.width, self.device)
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(0)

        self.last_Q_sq = torch.zeros((self.horizon, 2), dtype=torch.float32, device=self.device)
        self.sent_controls = torch.zeros((self.delay_steps, 2), dtype=torch.float32, device=self.device)

        compile_setting = getattr(Settings, 'MPPI_TORCH_COMPILE', None)
        use_compile = bool(compile_setting) if compile_setting is not None else self.device.type != 'cpu'
        # The rollout is compiled in chunks of compile_steps horizon steps: each chunk is unrolled, so the whole
        # horizon in one chunk runs fastest but takes minutes to compile
        self.compile_steps = max(1, int(getattr(Settings, 'MPPI_TORCH_COMPILE_STEPS', 7)))
        self._rollout_fn, self._cost_fn = car_rollout_torch, cost_batch_sequence_torch
        if use_compile and self.device.type == 'cpu' and sys.platform == 'darwin':
            # The macOS pip wheel bundles its own libiomp5; inductor links its OpenMP kernels against another OpenMP
            # runtime (Homebrew / conda libomp) and the two deadlock in the first parallel region. Single-threaded
            # kernels need no OpenMP.
            import torch._inductor.config as inductor_config
            inductor_config.cpp.threads = 1
        if use_compile:
            try:
                chunk_fn = torch.compile(car_rollout_chunk_torch, dynamic=False)
                self._rollout_fn = partial(car_rollout_torch, chunk_fn=chunk_fn, chunk_steps=self.compile_steps)
                self._cost_fn = torch.compile(cost_batch_sequence_torch, dynamic=False)
                print(f'torch.compile on, {self.compile_steps} horizon steps per compiled call')
            except Exception as e:  # torch.compile not supported on this platform
                print(f'torch.compile unavailable ({e}), running eagerly')

        print('Warming up (compiling on the first call if torch.compile is on)...')
        self._warmup()
        print(f'PyTorch MPPI Lite ready on {self.device}')

    def _warmup(self):
        dummy_state = torch.zeros(10, dtype=torch.float32, device=self.device)
        dummy_waypoints = torch.zeros((Settings.LOOK_AHEAD_STEPS, 10), dtype=torch.float32, device=self.device)
        try:
            self._run(dummy_state, dummy_waypoints)
        except Exception as e:
            if self._rollout_fn is car_rollout_torch:
                raise
            print(f'torch.compile failed ({type(e).__name__}: {e}), running eagerly')
            self._rollout_fn, self._cost_fn = car_rollout_torch, cost_batch_sequence_torch
            self._run(dummy_state, dummy_waypoints)
        self._synchronize()

    def _synchronize(self):
        if self.device.type == 'xpu':
            torch.xpu.synchronize(self.device)
        elif self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    def reset(self):
        super().reset()
        self.last_Q_sq = torch.zeros((self.horizon, 2), dtype=torch.float32, device=self.device)
        self.sent_controls = torch.zeros((self.delay_steps, 2), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def _run(self, state, waypoints):
        # Warm start: shift the last plan by one step and repeat its last control
        base_Q = torch.cat([self.last_Q_sq[1:], self.last_Q_sq[-1:]], dim=0)
        noise = torch.randn((self.batch_size, self.horizon, 2), generator=self.generator, device=self.device)
        noise = noise * self.noise_scale
        noise[0] = 0.0  # sample 0 re-evaluates the shifted last plan

        Q_sequence, optimal_trajectory, traj_batch, total_cost = mppi_rollouts_torch(
            state, base_Q, noise, self.sent_controls, self.control_limits, waypoints, self.cost_weights,
            self.wall_map, self.car_params, self.delay_steps, self.dt, self.intermediate_steps, self.motor_pid,
            self._rollout_fn, self._cost_fn)

        if self.plan_filter_window > 1:
            Q_sequence, optimal_trajectory = self._filter_plan(state, Q_sequence, optimal_trajectory, waypoints)
        return Q_sequence, optimal_trajectory, traj_batch, total_cost

    def _filter_plan(self, state, Q_sequence, optimal_trajectory, waypoints):
        """Use the smoothed plan only if it costs not much more and both plans stay clear of the walls."""
        w, p = self.cost_weights, self.car_params
        Q_smooth = savgol_filter_torch(Q_sequence, self.plan_filter_window)
        if self.delay_steps > 0:
            Q_smooth[:self.delay_steps] = self.sent_controls
        Q_smooth = torch.minimum(torch.maximum(Q_smooth, self.control_limits[0]), self.control_limits[1])
        plans = torch.stack([Q_smooth, Q_sequence])
        trajs = car_rollout_torch(state[None].expand(2, -1), plans, p, self.dt, self.intermediate_steps, self.motor_pid)
        costs = cost_batch_sequence_torch(trajs, plans, waypoints, w, self.wall_map).sum(dim=1)
        clearance = wall_distance_torch(trajs, self.wall_map).amin(dim=1)
        use_smooth = bool((costs[0] <= costs[1] + w['filter_tolerance']) & (clearance.min() >= w['filter_clearance']))
        return (Q_smooth, trajs[0]) if use_smooth else (Q_sequence, optimal_trajectory)

    def process_observation(self, controller_observation):
        state = torch.as_tensor(self.get_car_state(controller_observation), dtype=torch.float32).to(self.device)
        waypoints = torch.as_tensor(np.asarray(controller_observation["next_waypoints"]), dtype=torch.float32).to(self.device)

        Q_sequence, optimal_trajectory, traj_batch, total_cost = self._run(state, waypoints)

        # Move results back to the CPU for rendering
        self.rollout_trajectories = traj_batch.cpu().numpy()
        self.trajectory_costs = total_cost.cpu().numpy()
        self.optimal_trajectory = optimal_trajectory.cpu().numpy()
        self.render_utils.update_mpc(
            rollout_trajectory=self.rollout_trajectories[:20, :, :],
            optimal_trajectory=np.expand_dims(self.optimal_trajectory, axis=0),
        )

        # Q_sequence[:delay_steps] are the controls already in the delay buffer; this one is applied next
        Q_np = Q_sequence.cpu().numpy()
        self.angular_control, self.translational_control = Q_np[self.delay_steps]
        if self.delay_steps > 0:
            self.sent_controls = torch.cat([self.sent_controls[1:], Q_sequence[self.delay_steps][None]], dim=0)
        self.last_Q_sq = Q_sequence
        self.control_index += 1

        return float(self.angular_control), float(self.translational_control)
