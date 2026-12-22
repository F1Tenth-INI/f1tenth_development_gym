"""mppi-dual-agent: one MPPI (mppi-cpp) over the joint system of two cars, the ego (driver 0) and one opponent
(driver 1).

MPC state = both car states (2 x 10), MPC output = both cars' controls ([ego steer, ego accel, opp steer, opp
accel]). Each joint sample (both cars' controls perturbed, both cars rolled out) has three costs:
    ego cost (ego weights), opponent cost (opponent weights), car-car collision cost (joint weights).
MPPI_DUAL_WEIGHTING = 'per_car' (default): car i's plan is the softmax average of its controls over
    exp(-(cost_i + collision) / temperature). Far apart, each car is exactly mppi-cpp; close together both see the
    collision cost of the joint rollouts (each car plans against the other's sampled plans).
'joint': one softmax over the sum of all three for both cars (the centralized optimum of the sum). With the cars
    apart the other car's cost only adds noise to each car's weights: in the sim the ego then sometimes stalls. The single-car cost, car model and sampling are mppi-cpp's
(cpp/mppi_core/cost.hpp, car_model.hpp); the joint part is cpp/mppi_core/dual.hpp.

Use (sim only, it reads both cars' states from the observation's env_state):
    python run.py --CONTROLLER mppi-dual-agent --NUMBER_OF_OPPONENTS 1 --OPPONENTS_CONTROLLER mppi-dual-agent
Both drivers' planners share one solver (one joint solve per control step); each applies its own car's controls.
With another OPPONENTS_CONTROLLER the opponent drives itself and the ego only uses the joint plan as an
interaction-aware prediction of it.

Settings (utilities/Settings.py, also on the command line):
  MPPI_DUAL_OPPONENT_CAR_PARAMETER_FILE: opponent car model. None: OPPONENT_CAR_PARAMETER_FILE, then
      CONTROLLER_CAR_PARAMETER_FILE. The ego uses CONTROLLER_CAR_PARAMETER_FILE (as mppi-cpp).
  MPPI_DUAL_EGO_COST_WEIGHTS / MPPI_DUAL_OPPONENT_COST_WEIGHTS: dicts overriding mppi-cpp's DEFAULT_COST_WEIGHTS
      per car, e.g. "{'progress': 2.0, 'terminal_speed_factor': 0.7}". Their 'temperature' is not used.
  MPPI_DUAL_JOINT_WEIGHTS: dict overriding DEFAULT_JOINT_WEIGHTS (car-car collision, softmax temperature).
  MPPI_DUAL_WEIGHTING: 'per_car' (default) or 'joint', see above.
  MPPI_CPP_THREADS, MPPI_CPP_AUTO_BUILD, MPPI_CPP_HIGH_PRIORITY as for mppi-cpp. Always the cpu module.
OPPONENTS_VEL_FACTOR is not used: slow the opponent down with its terminal_speed_factor / speed weights.
"""
import numpy as np

from Control_Toolkit_ASF.Controllers import template_planner
from Control_Toolkit_ASF.Controllers.MPPICpp.mppi_cpp_planner import (
    COST_WEIGHT_NAMES, DEFAULT_COST_WEIGHTS, load_backend, load_wall_map)
from utilities.car_files.vehicle_parameters import VehicleParameters
from utilities.render_utilities import RenderUtils
from utilities.Settings import Settings
from utilities.waypoint_utils import WaypointUtils

N_CARS = 2
NX = 10
NU = 2

# Joint weights (mppi::JointWeights in cpp/mppi_core/dual.hpp, same order)
DEFAULT_JOINT_WEIGHTS = {
    'car_proximity': 200.0,     # car_proximity * relu(car_margin - clearance)^2, clearance between the two bodies
    'car_margin': 0.3,          # m
    'car_crash': 1000.0,        # per step with clearance < car_crash_margin
    'car_crash_margin': 0.0,    # m (the body circles already cover the rectangles with a few cm to spare)
    'temperature': 3.0,         # softmax temperature of the joint cost (mppi-cpp: 3.0 for one car)
}
JOINT_WEIGHT_NAMES = list(DEFAULT_JOINT_WEIGHTS.keys())

# mppi::Weighting in cpp/mppi_core/dual.hpp
WEIGHTINGS = {
    'joint': 0,    # one softmax over ego + opponent + collision cost for both cars' controls
    'per_car': 1,  # car i's controls weighted by its own cost + collision cost (default)
}


def opponent_car_parameter_file():
    return (getattr(Settings, 'MPPI_DUAL_OPPONENT_CAR_PARAMETER_FILE', None)
            or getattr(Settings, 'OPPONENT_CAR_PARAMETER_FILE', None)
            or Settings.CONTROLLER_CAR_PARAMETER_FILE)


def _merged(defaults, overrides, what):
    weights = dict(defaults)
    for k, v in (overrides or {}).items():
        if k not in weights:
            raise KeyError(f'mppi-dual-agent: unknown {what} weight {k!r}, known: {list(defaults)}')
        weights[k] = float(v)
    return weights


class DualAgentSolver:
    """The joint MPPI, shared by the ego's and the opponent's planner (one solve per control step)."""

    def __init__(self, n_threads=None, noise_knot_spacing=None, batch_size=1024, weighting=None):
        _, module = load_backend('cpu')
        if not hasattr(module, 'DualPlanner'):
            raise ImportError('mppi-dual-agent: the cpu module has no DualPlanner, rebuild it '
                              '(Control_Toolkit_ASF/Controllers/MPPICpp/build.sh cpu)')

        self.dt = Settings.TIMESTEP_CONTROL
        self.batch_size = int(batch_size)  # mppi-cpp: 512 for one car; the joint space has twice the dimensions
        self.horizon = 35
        self.intermediate_steps = 2
        self.noise_std = [(0.1, 0.6), (0.1, 0.6)]  # per car [steering, acceleration]
        self.noise_knot_spacing = int(noise_knot_spacing) if noise_knot_spacing is not None else 4
        self.n_render = 20
        self.delay_steps = int(round(Settings.CONTROL_DELAY / self.dt))
        self.weighting = weighting or getattr(Settings, 'MPPI_DUAL_WEIGHTING', None) or 'per_car'
        if self.weighting not in WEIGHTINGS:
            raise ValueError(f"MPPI_DUAL_WEIGHTING must be one of {list(WEIGHTINGS)}, got {self.weighting!r}")

        self.cost_weights = [
            _merged(DEFAULT_COST_WEIGHTS, getattr(Settings, 'MPPI_DUAL_EGO_COST_WEIGHTS', None), 'ego cost'),
            _merged(DEFAULT_COST_WEIGHTS, getattr(Settings, 'MPPI_DUAL_OPPONENT_COST_WEIGHTS', None), 'opponent cost'),
        ]
        self.joint_weights = _merged(DEFAULT_JOINT_WEIGHTS, getattr(Settings, 'MPPI_DUAL_JOINT_WEIGHTS', None), 'joint')

        self.car_parameter_files = [Settings.CONTROLLER_CAR_PARAMETER_FILE, opponent_car_parameter_file()]
        self.vehicle_parameters = [VehicleParameters(f) for f in self.car_parameter_files]
        car_params, control_min, control_max, corners = [], [], [], []
        wall_distance = wall_meta = None
        for vp in self.vehicle_parameters:
            p = vp.to_np_array().astype(np.float32)
            if Settings.FRICTION_FOR_CONTROLLER is not None:
                p[0] = Settings.FRICTION_FOR_CONTROLLER
            mu = float(p[0])
            car_params.append(p)
            control_min.append([-vp.s_max, max(vp.a_min, -mu * vp.g)])
            control_max.append([vp.s_max, min(vp.a_max, mu * vp.g)])
            wall_distance, wall_meta, c = load_wall_map(vp.length, vp.width)
            corners.append(c)
        self.lengths = np.array([vp.length for vp in self.vehicle_parameters], dtype=np.float32)
        self.widths = np.array([vp.width for vp in self.vehicle_parameters], dtype=np.float32)

        n = n_threads if n_threads is not None else getattr(Settings, 'MPPI_CPP_THREADS', None)
        f32 = lambda x: np.ascontiguousarray(x, dtype=np.float32)
        self.mppi = module.DualPlanner(
            n_threads=int(n) if n else 0, batch_size=self.batch_size, horizon=self.horizon,
            intermediate_steps=self.intermediate_steps, delay_steps=self.delay_steps,
            max_waypoints=max(int(Settings.LOOK_AHEAD_STEPS), 1), n_render=self.n_render, dt=float(self.dt),
            noise_std=f32(self.noise_std).ravel(), noise_knot_spacing=self.noise_knot_spacing,
            control_min=f32(control_min).ravel(), control_max=f32(control_max).ravel(),
            motor_pid=bool(Settings.MOTOR_PID_IN_CAR_MODEL), seed=0,
            car_params=f32(np.concatenate(car_params)), cost_weights=f32(np.concatenate(
                [self._weights_array(i) for i in range(N_CARS)])),
            joint_weights=self._joint_array(), wall_distance=wall_distance, wall_meta=wall_meta,
            corners=f32(np.stack(corners)), lengths=self.lengths, widths=self.widths,
            weighting=WEIGHTINGS[self.weighting],
            high_priority=bool(getattr(Settings, 'MPPI_CPP_HIGH_PRIORITY', True)))
        print(f'Loading C++ dual-agent MPPI ({self.weighting} weighting) on {self.mppi.device_name}: ego {self.car_parameter_files[0]}, '
              f'opponent {self.car_parameter_files[1]}')

        # Waypoints of a car whose own planner has not been called yet in this step (see joint_waypoints)
        self.fallback_waypoint_utils = [None, None]

        self._plan = np.zeros((self.horizon, N_CARS * NU), dtype=np.float32)
        self._trajectory = np.zeros((self.horizon, N_CARS * NX), dtype=np.float32)
        self._costs = np.zeros(self.batch_size, dtype=np.float32)
        self._plan_cost_parts = np.zeros(3, dtype=np.float32)
        self._rollouts = np.zeros((self.n_render, self.horizon, N_CARS * NX), dtype=np.float32)
        self.reset()

    def _weights_array(self, car):
        return np.array([self.cost_weights[car][k] for k in COST_WEIGHT_NAMES], dtype=np.float32)

    def _joint_array(self):
        return np.array([self.joint_weights[k] for k in JOINT_WEIGHT_NAMES], dtype=np.float32)

    def set_cost_weights(self, car, **weights):
        """car: 0 (ego) or 1 (opponent)."""
        self.cost_weights[car] = _merged(self.cost_weights[car], weights, 'cost')
        self.mppi.set_cost_weights(car, self._weights_array(car))

    def set_joint_weights(self, **weights):
        self.joint_weights = _merged(self.joint_weights, weights, 'joint')
        self.mppi.set_joint_weights(self._joint_array())

    def reset(self):
        self.mppi.reset()
        self.sent_controls = np.zeros((self.delay_steps, N_CARS * NU), dtype=np.float32)
        self.solved_key = None
        self.result = None

    def car_clearance(self, state):
        """Clearance between the two bodies as the cost sees it (m, negative: overlap). state: (2, 10)."""
        return self.mppi.car_clearance(np.ascontiguousarray(state, dtype=np.float32).ravel(),
                                       float(self.lengths[0]), float(self.widths[0]),
                                       float(self.lengths[1]), float(self.widths[1]))

    def fallback_waypoints(self, car, car_state):
        if self.fallback_waypoint_utils[car] is None:
            self.fallback_waypoint_utils[car] = WaypointUtils()
        wu = self.fallback_waypoint_utils[car]
        wu.update_next_waypoints(np.asarray(car_state, dtype=np.float32))
        return np.asarray(wu.next_waypoints, dtype=np.float32)

    def plan(self, state, waypoints, noise=None):
        """One joint MPPI step. state: (2, 10); waypoints: [ego (n, 10), opponent (m, 10)];
        noise: optional (batch, horizon, 4) instead of the internal RNG (tests). Returns the plan (horizon, 4)."""
        self.mppi.plan(np.ascontiguousarray(state, dtype=np.float32).ravel(),
                       np.ascontiguousarray(waypoints[0], dtype=np.float32),
                       np.ascontiguousarray(waypoints[1], dtype=np.float32),
                       np.ascontiguousarray(self.sent_controls, dtype=np.float32),
                       None if noise is None else np.ascontiguousarray(noise, dtype=np.float32),
                       self._plan, self._trajectory, self._costs, self._plan_cost_parts, self._rollouts)
        return self._plan.copy()

    def solve(self, key, state, waypoints):
        """plan() once per control step (key): the second driver of the step gets the same result."""
        if key != self.solved_key:
            plan = self.plan(state, waypoints)
            # plan[delay_steps] is applied next by both cars and enters the delay buffer
            if self.delay_steps > 0:
                self.sent_controls = np.concatenate([self.sent_controls[1:], plan[self.delay_steps][None]], axis=0)
            self.result = {
                'plan': plan.reshape(self.horizon, N_CARS, NU),
                'trajectory': self._trajectory.reshape(self.horizon, N_CARS, NX).copy(),
                'rollouts': self._rollouts.reshape(self.n_render, self.horizon, N_CARS, NX).copy(),
                'costs': self._costs.copy(),
                'plan_cost_parts': dict(zip(('ego', 'opponent', 'collision'), self._plan_cost_parts.tolist())),
            }
            self.solved_key = key
        return self.result


_SOLVER = None
_PLANNERS = {}  # driver index -> the latest planner of that driver


def get_solver():
    """The process-wide joint solver (built once; new simulations reuse it after reset())."""
    global _SOLVER
    if _SOLVER is None:
        _SOLVER = DualAgentSolver()
    return _SOLVER


class MPPIDualAgentPlanner(template_planner):

    def __init__(self):
        super().__init__()
        self.solver = get_solver()
        self.render_utils = RenderUtils()
        self.waypoint_utils = None  # set by CarSystem
        self.driver_index = None
        self.angular_control = 0.0
        self.translational_control = 0.0
        self.control_index = 0
        self.plan_cost_parts = {}
        self.car_clearance = None

    def reset(self):
        super().reset()
        self.solver.reset()  # both drivers reset at the same time; a second reset changes nothing
        _PLANNERS.clear()    # a new simulation makes new planners: forget the old ones' waypoints
        self.control_index = 0

    def joint_waypoints(self, controller_observation, car_states):
        """Own car: the observation's next_waypoints (CarSystem's, as mppi-cpp). Other car: its planner's
        waypoint_utils (CarSystem updates them in on_step_end, before the next control step), else our own."""
        waypoints = [None, None]
        waypoints[self.driver_index] = controller_observation['next_waypoints']
        other = 1 - self.driver_index
        planner = _PLANNERS.get(other)
        wu = getattr(planner, 'waypoint_utils', None) if planner is not None else None
        if wu is not None and getattr(wu, 'car_state', None) is not None:
            waypoints[other] = np.asarray(wu.next_waypoints, dtype=np.float32)
        else:
            waypoints[other] = self.solver.fallback_waypoints(other, car_states[other])
        return waypoints

    def process_observation(self, controller_observation):
        self.driver_index = int(controller_observation.get('driver_index', 0))
        if self.driver_index not in (0, 1):
            raise RuntimeError(f'mppi-dual-agent controls drivers 0 and 1 only, got driver {self.driver_index} '
                               f'(use NUMBER_OF_OPPONENTS = 1)')
        _PLANNERS[self.driver_index] = self

        env_state = controller_observation.get('env_state') or {}
        car_states = env_state.get('car_states')
        if car_states is None or len(car_states) != N_CARS:
            raise RuntimeError('mppi-dual-agent needs exactly 2 physical cars in the simulation '
                               f'(NUMBER_OF_OPPONENTS = 1), got {0 if car_states is None else len(car_states)}')
        state = np.array([np.asarray(s, dtype=np.float32) for s in car_states])
        state[self.driver_index] = self.get_car_state(controller_observation)  # own (possibly noisy) estimate

        env = controller_observation.get('env', {})
        key = (env.get('time', env_state.get('time')), env.get('sim_index', env_state.get('sim_index')))
        result = self.solver.solve(key, state, self.joint_waypoints(controller_observation, state))

        i, D = self.driver_index, self.solver.delay_steps
        self.plan_cost_parts = result['plan_cost_parts']
        self.car_clearance = self.solver.car_clearance(state)
        self.optimal_control_sequence = result['plan'][:, i]
        self.rollout_trajectories = result['rollouts'][:, :, i]
        self.optimal_trajectory = result['trajectory'][:, i]
        self.trajectory_costs = result['costs']
        if self.render_utils is not None:
            self.render_utils.update_mpc(
                rollout_trajectory=self.rollout_trajectories,
                optimal_trajectory=self.optimal_trajectory[None],
                opponent_optimal_trajectory=result['trajectory'][:, 1 - i][None],  # the other car's plan
            )

        # plan[:D] are the controls already in the delay buffer; this one is applied next
        self.angular_control, self.translational_control = (float(x) for x in result['plan'][D, i])
        self.control_index += 1
        return self.angular_control, self.translational_control
