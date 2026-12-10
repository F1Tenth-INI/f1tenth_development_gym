"""Contouring MPC with a braking-manoeuvre safety certificate.

The whole control step is in ``MPCCPlanner.process_observation``.

Two separate parts:

Safety certificate (what a later RL residual would also be filtered by). A plan is safe if, followed
by at least one of the braking manoeuvres in MPCC_MANOEUVRES (steer along the raceline, hold the
heading, or a constant-steering arc, each with its own braking share), every car corner stays at least
more than MPCC_CHECK_MARGIN from the simulator's obstacle pixels at every simulator step (0: exactly the
simulator's collision rule, see ``map_dtm``), and the car ends at standstill.
This is checked on the car model before a command is applied. Only the first input is executed, so it is enough
that some prefix of the plan (MPCC_CERT_PREFIXES, longest first) followed by a braking manoeuvre is
safe; the plan then becomes that prefix plus the manoeuvre. If the new plan is not safe, the previous plan
shifted by one step and extended with the manoeuvre that certified it is driven instead, and if that
fails too, the first braking manoeuvre that is safe from the current state. Nothing else is required:
speed, acceleration, slip and heading are free as long as some braking manoeuvre afterwards keeps the
car off the walls.

Driving (the MPCC's own plan, MPCC_HORIZON stages of TIMESTEP_CONTROL). One convex QP per
linearization:

     min   - q_p s_N                                        progress of the last planned state
         + sum_k q_c n_k^2                                  lateral offset from the raceline
         + q_h mu_N^2                                       heading relative to the raceline at the end
         + sum_k (u_k - u_k-1)' R (u_k - u_k-1)             input rates
         + sum_k P (w_k - w_bar_k)^2                        stay near the linearization point
         + slack penalties
     s.t.  x_0 fixed, linearized dynamics, input bounds, servo rate (simulator clip)
           walls: every corner, at every stage and half a stage earlier, MPCC_WALL_MARGIN from
                  the nearest map obstacle (soft)
           track borders: the car centre MPCC_CENTER_BORDER_SLACK past the CSV borders d_left / d_right
                  (soft; run.py ends an episode when the centre leaves them, as in the acados MPC)
           driving style (soft, the plan only; not part of the safety certificate): speed below the
                  braking-consistent speed profile, slip angles, heading within 90 deg of the
                  raceline, reverse speed, forward acceleration <= MPCC_MAX_ACCEL mu g

Each step:
1. Filter the measurement; predict the state at which the new command takes effect (delay).
2. Linearization point: the previous plan's inputs shifted by one step, rolled out from it.
3. Raceline frame of every planned position.
4. Linearize the car model and the error terms (JAX Jacobians).
5. Solve the QP; relinearize and repeat (MPCC_QP_ITERATIONS).
6. Safety check (above) and apply the first input.

States x = [x, y, psi, v_x, v_y, r, delta], inputs u = [steering command, acceleration command].
The car model is the simulator's (``car_dynamics_pacejka_jax``) with the controller's car
parameters; the walls are the signed distance field of the map image. Hyperparameters are the
``MPCC_*`` group in ``utilities/Settings.py``.
"""

from __future__ import annotations

import math
import time
from collections import deque
from functools import partial

import casadi as ca
import jax
import jax.numpy as jnp
import numpy as np

from Control_Toolkit_ASF.Controllers import template_planner
from Control_Toolkit_ASF.Controllers.MPCAcados.plant import Plant
from Control_Toolkit_ASF.Controllers.MPCAcados.track import RacelineTrack, wrap_angle
from sim.f110_sim.envs.dynamic_model_pacejka_jax import car_dynamics_pacejka_jax
from utilities.Settings import Settings
from utilities.car_files.vehicle_parameters import VehicleParameters
from utilities.state_utilities import (
    ANGULAR_VEL_Z_IDX,
    LINEAR_VEL_X_IDX,
    LINEAR_VEL_Y_IDX,
    NUMBER_OF_STATES,
    POSE_THETA_COS_IDX,
    POSE_THETA_IDX,
    POSE_THETA_SIN_IDX,
    POSE_X_IDX,
    POSE_Y_IDX,
    STEERING_ANGLE_IDX,
)

NX = 7            # state x = [x, y, psi, v_x, v_y, r, delta]
NU = 2            # input u = [steering command, acceleration command]
NW = 8            # wall constraints per stage: each car corner at the stage and half a stage earlier
NB = 2            # track-border constraints per stage: car centre inside the CSV borders, left and right
NS = 8            # driving-style constraints per stage: heading (2), front and rear slip (2 each), speed, reverse
NH = NW + NB + NS  # soft constraints per stage
NE = 3 + NH       # error vector: lateral offset, arc length, heading error, soft constraints
IX_PSI, IX_VX, IX_VY, IX_R, IX_DELTA = 2, 3, 4, 5, 6
IU_STEER, IU_ACCEL = 0, 1
GYM_OF_X = [POSE_X_IDX, POSE_Y_IDX, POSE_THETA_IDX, LINEAR_VEL_X_IDX, LINEAR_VEL_Y_IDX,
            ANGULAR_VEL_Z_IDX, STEERING_ANGLE_IDX]
THICKEN_PIXELS = 3     # map obstacles are this much deeper inside (see map_sdf)
STOP_SPEED = 0.1       # [m/s] the braking manoeuvre counts as stopped below this speed
STATS_PRINT_EVERY = 250


# ---------------------------------------------------------------------------- model (JAX)
def x_to_gym(x):
    g = jnp.zeros(NUMBER_OF_STATES, dtype=x.dtype)
    g = g.at[jnp.array(GYM_OF_X)].set(x)
    g = g.at[POSE_THETA_COS_IDX].set(jnp.cos(x[IX_PSI]))
    return g.at[POSE_THETA_SIN_IDX].set(jnp.sin(x[IX_PSI]))


def step_model(x, u, car_params, dt, n_sub, ode_model):
    """One stage of the simulator's car model. The heading stays continuous (no wrapping)."""
    g1 = car_dynamics_pacejka_jax(x_to_gym(x), u, car_params, dt, n_sub, ode_model=ode_model)
    x1 = g1[jnp.array(GYM_OF_X)]
    return x1.at[IX_PSI].set(x[IX_PSI] + jnp.arctan2(jnp.sin(x1[IX_PSI] - x[IX_PSI]),
                                                     jnp.cos(x1[IX_PSI] - x[IX_PSI])))


@partial(jax.jit, static_argnames=("dt", "n_sub", "ode_model"))
def rollout(x0, U, car_params, dt, n_sub, ode_model):
    """States x_0..x_N of an input sequence."""
    def body(x, u):
        x1 = step_model(x, u, car_params, dt, n_sub, ode_model)
        return x1, x1
    _, X = jax.lax.scan(body, x0, U)
    return jnp.vstack([x0[None], X])


@partial(jax.jit, static_argnames=("dt", "n_sub", "ode_model"))
def linearize_dynamics(X, U, car_params, dt, n_sub, ode_model):
    """F(x_k, u_k), A_k = dF/dx, B_k = dF/du for every stage.

    The Jacobians are taken at a steering command 1e-4 rad higher (the simulator's servo has a
    deadband mask whose derivative is zero when the steering angle equals its target) and, near
    standstill, at a small forward speed (the model's derivatives are NaN or degenerate there).
    """
    f = lambda x, u: step_model(x, u, car_params, dt, n_sub, ode_model)
    F = jax.vmap(f)(X, U)
    vx = X[:, IX_VX]
    Xe = X.at[:, IX_VX].set(jnp.where(jnp.abs(vx) < 0.05, jnp.where(vx < 0.0, -0.05, 0.05), vx))
    A, B = jax.vmap(jax.jacfwd(f, argnums=(0, 1)))(Xe, U.at[:, IU_STEER].add(1e-4))
    return F, A, B


def map_distance(px, py, sdf, meta):
    """Signed distance [m] from (px, py) to the nearest map obstacle (negative inside one).

    Bilinear interpolation of the precomputed grid; outside the map counts as obstacle.
    meta = [origin x, origin y, cos(origin yaw), sin(origin yaw), resolution].
    """
    dx, dy = px - meta[0], py - meta[1]
    col = (dx * meta[2] + dy * meta[3]) / meta[4] - 0.5
    row = (-dx * meta[3] + dy * meta[2]) / meta[4] - 0.5
    return jax.scipy.ndimage.map_coordinates(sdf, [row, col], order=1, mode="constant", cval=-1.0)


def corner_distances(x, dt, sdf, meta, corners):
    """Map distance of every car corner at the stage and half a stage earlier (extrapolated back with
    the stage's own velocity and yaw rate), so a thin wall cannot slip between two stages."""
    cp, sp = jnp.cos(x[IX_PSI]), jnp.sin(x[IX_PSI])
    d = [map_distance(x[0] + cp * cx - sp * cy, x[1] + sp * cx + cp * cy, sdf, meta) for cx, cy in corners]
    h = 0.5 * dt
    psi_h = x[IX_PSI] - h * x[IX_R]
    px = x[0] - h * (cp * x[IX_VX] - sp * x[IX_VY])
    py = x[1] - h * (sp * x[IX_VX] + cp * x[IX_VY])
    ch, sh = jnp.cos(psi_h), jnp.sin(psi_h)
    d += [map_distance(px + ch * cx - sh * cy, py + sh * cx + ch * cy, sdf, meta) for cx, cy in corners]
    return jnp.stack(d)


def errors(x, frame, track, corners, prm):
    """[lateral offset, arc length, heading error, 8 wall residuals, 2 border residuals, 8 style residuals].

    ``frame`` = (s_bar, n_bar, kappa) from projecting the linearization point; the raceline point R,
    tangent t and left normal nu are read at s_bar and stay fixed. With d = p - R: lateral offset
    nu'd, arc length s_bar + t'd / (1 - n_bar kappa) (first-order projection). Wall residuals are
    minus the corners' map distances (<= -margin). Border residuals: n - d_left, -n - d_right at s_bar
    (<= center border slack). Style residuals (<= 0): heading within
    max_heading of the raceline, front/rear slip within limits in either direction of travel
    (|v_y + l_f r - v_x tan delta| <= tan(a_f) |v_x|, |v_y - l_r r| <= tan(a_r) |v_x|, |v_x| smoothed),
    v_x below speed_factor times the speed profile, reverse speed below v_rev.
    """
    dt, lf, lr, tan_f, tan_r, max_heading, speed_factor, v_rev = prm
    s_knots, xs, ys, cs, ss, v_prof, sdf, meta, d_left, d_right = track
    L = s_knots[-1]
    s_bar, n_bar, kappa = frame
    s0 = jnp.mod(s_bar, L)
    c, sn = jnp.interp(s0, s_knots, cs), jnp.interp(s0, s_knots, ss)
    norm = jnp.sqrt(c * c + sn * sn)
    c, sn = c / norm, sn / norm
    dx, dy = x[0] - jnp.interp(s0, s_knots, xs), x[1] - jnp.interp(s0, s_knots, ys)
    n = -sn * dx + c * dy
    s = s_bar + (c * dx + sn * dy) / (1.0 - n_bar * kappa)
    mu = x[IX_PSI] - jnp.arctan2(sn, c)
    mu = jnp.arctan2(jnp.sin(mu), jnp.cos(mu))
    vx, vy, r = x[IX_VX], x[IX_VY], x[IX_R]
    speed_abs = jnp.sqrt(vx * vx + 0.25)
    front = vy + lf * r - vx * jnp.tan(x[IX_DELTA])
    rear = vy - lr * r
    style = jnp.stack([mu - max_heading, -mu - max_heading,
                       front - tan_f * speed_abs, -front - tan_f * speed_abs,
                       rear - tan_r * speed_abs, -rear - tan_r * speed_abs,
                       vx - speed_factor * jnp.interp(jnp.mod(s, L), s_knots, v_prof),
                       -vx - v_rev])
    border = jnp.stack([n - jnp.interp(s0, s_knots, d_left), -n - jnp.interp(s0, s_knots, d_right)])
    return jnp.concatenate([jnp.stack([n, s, mu]), -corner_distances(x, dt, sdf, meta, corners), border, style])


@partial(jax.jit, static_argnames=("corners", "prm"))
def linearize_errors(X, frames, track, corners, prm):
    """Errors and their Jacobians with respect to the state at every stage."""
    f = lambda x, fr: errors(x, fr, track, corners, prm)
    return jax.vmap(f)(X, frames), jax.vmap(jax.jacfwd(f))(X, frames)


MODE_RACELINE, MODE_HOLD_HEADING, MODE_FIXED_STEER, MODE_GAP = 0, 1, 2, 3


def manoeuvre_input(x, idx, psi0, t, pol, prm, man, sdf, meta):
    """Input of a braking manoeuvre man = (mode, brake share, steering share, start brake share, ramp time)
    at time t after its start. The brake share ramps linearly from the start share to the brake share over
    the ramp time ("turn first, then brake": braking takes the tyre grip that turning needs):
    - MODE_RACELINE: steer along the raceline (Stanley-like: curvature feed-forward minus heading and
      lateral-offset feedback),
    - MODE_HOLD_HEADING: steer to keep the heading the car had when the manoeuvre started (drive straight),
    - MODE_FIXED_STEER: constant steering, the steering share of full lock (an arc; negative = right),
    - MODE_GAP: steer towards the side with more room: map distances at two probes ahead of the car
      (the steering share is the probe distance in m), 30 deg left and right of the heading.
    Brake with the brake share of the strongest braking, proportionally near standstill so the car settles
    (a reversing car is stopped). Also returns the raceline index nearest to the car (searched forward)."""
    xs, ys, tang, kap = pol
    l_wb, steer_mult, steer_lo, steer_hi, brake_full, accel_cmd, k_head, k_lat = prm
    mode, steer_share = man[0], man[2]
    brake_share = man[3] + (man[1] - man[3]) * jnp.clip(t / jnp.maximum(man[4], 1e-6), 0.0, 1.0)
    M = xs.shape[0]
    cand = (idx + jnp.arange(-5, 40)) % M
    d2 = (xs[cand] - x[0]) ** 2 + (ys[cand] - x[1]) ** 2
    i = cand[jnp.argmin(d2)]
    th = tang[i]
    mu = jnp.arctan2(jnp.sin(x[IX_PSI] - th), jnp.cos(x[IX_PSI] - th))
    n = -jnp.sin(th) * (x[0] - xs[i]) + jnp.cos(th) * (x[1] - ys[i])
    vx = x[IX_VX]
    d_race = jnp.arctan(l_wb * kap[i]) - k_head * mu - jnp.arctan(k_lat * n / (jnp.abs(vx) + 1.0))
    dpsi = jnp.arctan2(jnp.sin(x[IX_PSI] - psi0), jnp.cos(x[IX_PSI] - psi0))
    d_hold = -1.0 * dpsi - 0.2 * x[IX_R]
    d_fix = steer_share * steer_hi * steer_mult
    probe = jnp.abs(steer_share)
    a_l, a_r = x[IX_PSI] + 0.52, x[IX_PSI] - 0.52
    room_l = map_distance(x[0] + probe * jnp.cos(a_l), x[1] + probe * jnp.sin(a_l), sdf, meta)
    room_r = map_distance(x[0] + probe * jnp.cos(a_r), x[1] + probe * jnp.sin(a_r), sdf, meta)
    d_gap = 2.0 * (room_l - room_r) - 0.2 * x[IX_R]
    delta = jnp.where(mode == MODE_RACELINE, d_race, jnp.where(mode == MODE_HOLD_HEADING, d_hold,
                      jnp.where(mode == MODE_GAP, d_gap, d_fix)))
    steer = jnp.clip(delta / steer_mult, steer_lo, steer_hi)
    accel = jnp.clip(-10.0 * vx, brake_share * brake_full, accel_cmd)
    return jnp.stack([steer, accel]), i


def sim_clearance(x, dtm, meta, corners):
    """Smallest corner clearance to the simulator's obstacle pixels (``map_dtm``): 0 exactly when the
    simulator's collision check fires (a corner in an obstacle pixel), otherwise the distance to the
    nearest obstacle pixel to within the fine grid's resolution. Off the map counts as 0 (the simulator
    counts it as free)."""
    cp, sp = jnp.cos(x[IX_PSI]), jnp.sin(x[IX_PSI])
    out = []
    for cx, cy in corners:
        dx = x[0] + cp * cx - sp * cy - meta[0]
        dy = x[1] + sp * cx + cp * cy - meta[1]
        col = jnp.floor((dx * meta[2] + dy * meta[3]) / meta[4]).astype(jnp.int32)
        row = jnp.floor((-dx * meta[3] + dy * meta[2]) / meta[4]).astype(jnp.int32)
        inside = (row >= 0) & (row < dtm.shape[0]) & (col >= 0) & (col < dtm.shape[1])
        out.append(jnp.where(inside, dtm[jnp.clip(row, 0, dtm.shape[0] - 1), jnp.clip(col, 0, dtm.shape[1] - 1)], 0.0))
    return jnp.min(jnp.stack(out))


def sub_steps(x, u, car_params, dt, n_sub, ode_model):
    """One stage as n_sub simulator steps; returns the end state and every simulator step's state."""
    def body(x, _):
        x1 = step_model(x, u, car_params, dt / n_sub, 1, ode_model)
        return x1, x1
    return jax.lax.scan(body, x, None, length=n_sub)


@partial(jax.jit, static_argnames=("n_tail", "dt", "n_sub", "ode_model", "corners", "prm"))
def certificate(x0, U, idx0, mans, pol, sdf, meta, dtm, dmeta, car_params, n_tail, dt, n_sub, ode_model,
                corners, prm):
    """Safety certificate of a plan (inputs U from x0, possibly none) for every braking manoeuvre in
    ``mans``: the plan followed by the manoeuvre, simulated at the simulator's step and checked with its
    collision rule (``sim_clearance``) at every simulator step. Per manoeuvre: smallest corner distance
    over the plan and the manoeuvre, the speed at the manoeuvre's end, and the manoeuvre's inputs."""
    def plan_body(x, u):
        x1, xs = sub_steps(x, u, car_params, dt, n_sub, ode_model)
        return x1, jnp.min(jax.vmap(lambda z: sim_clearance(z, dtm, dmeta, corners))(xs))
    xe, cp = jax.lax.scan(plan_body, x0, U)
    clear_plan = jnp.min(cp, initial=1e3)
    psi0 = xe[IX_PSI]

    def one(man):
        def body(carry, k):
            x, i = carry
            u, i = manoeuvre_input(x, i, psi0, k * dt, pol, prm, man, sdf, meta)
            x1, xs = sub_steps(x, u, car_params, dt, n_sub, ode_model)
            c = jnp.min(jax.vmap(lambda z: sim_clearance(z, dtm, dmeta, corners))(xs))
            return (x1, i), (x1, u, c)
        _, (T, Ut, C) = jax.lax.scan(body, (xe, idx0), jnp.arange(n_tail, dtype=jnp.float32))
        return jnp.minimum(clear_plan, jnp.min(C)), jnp.hypot(T[-1, IX_VX], T[-1, IX_VY]), Ut

    return jax.vmap(one)(mans)


# --------------------------------------------------------------------------------- planner
class MPCCPlanner(template_planner):
    def __init__(self):
        super().__init__()
        print("Loading MPCCPlanner")
        self.veh = VehicleParameters(Settings.CONTROLLER_CAR_PARAMETER_FILE)
        if Settings.FRICTION_FOR_CONTROLLER is not None:
            self.veh.mu = Settings.FRICTION_FOR_CONTROLLER
        veh = self.veh
        self.car_params = jnp.asarray(veh.to_np_array(), dtype=jnp.float32)
        self.dt = float(Settings.TIMESTEP_CONTROL)
        self.n_sub = int(round(Settings.TIMESTEP_CONTROL / Settings.TIMESTEP_SIM))
        self.delay_steps = int(round(Settings.CONTROL_DELAY / Settings.TIMESTEP_SIM))
        self.ode_model = Settings.ODE_MODEL_OF_CAR_DYNAMICS
        self.N = int(Settings.MPCC_HORIZON)
        hl, hw = 0.5 * veh.length, 0.5 * veh.width
        self.corners = ((hl, hw), (hl, -hw), (-hl, hw), (-hl, -hw))

        # Inputs only where the simulator does not clip them (a clipped input has zero derivative):
        # it scales the acceleration command by the ESC multipliers, adds rolling resistance against
        # the motion and clips the sum at mu g. Hard bounds of the certificate's manoeuvre and of the
        # check use these; the plan's forward acceleration is further limited (driving style).
        mu_g, rr, f = veh.mu * veh.g, veh.c_rr * veh.g, 0.98
        self.u_lb = np.array([f * veh.s_min / veh.steering_multiplier,
                              max(f * veh.a_min, -f * (mu_g - rr)) / veh.brake_multiplier])
        self.u_ub = np.array([f * veh.s_max / veh.steering_multiplier,
                              min(f * veh.a_max, f * mu_g + rr) / veh.accel_multiplier])
        self.u_ub_plan = self.u_ub.copy()
        self.u_ub_plan[IU_ACCEL] = min(self.u_ub[IU_ACCEL],
                                       (Settings.MPCC_MAX_ACCEL * mu_g + rr) / veh.accel_multiplier)
        # Braking manoeuvres (mode, brake share, steering share), tried in this order. Simulated long
        # enough to stop from v_max at the lowest friction expected with 80 % braking.
        mans = [list(m) + [m[1], 0.0][len(m) - 3:] if len(m) < 5 else list(m) for m in Settings.MPCC_MANOEUVRES]
        self.mans = jnp.asarray(np.asarray(mans, dtype=np.float32))
        decel = 0.8 * min(abs(veh.a_min), Settings.MPCC_MIN_FRICTION * veh.g)
        self.n_tail = math.ceil((veh.v_max / decel * 1.3 + 0.5) / self.dt)
        self.tail_prm = (float(veh.lf + veh.lr), float(veh.steering_multiplier), float(self.u_lb[0]),
                         float(self.u_ub[0]), float(self.u_lb[1]), float(0.5 * self.u_ub[1]),
                         float(Settings.MPCC_TAIL_K_HEADING), float(Settings.MPCC_TAIL_K_LATERAL))
        big = 10.0
        self.err_prm = (self.dt, float(veh.lf), float(veh.lr),
                        big if Settings.MPCC_MAX_SLIP_FRONT is None else float(np.tan(Settings.MPCC_MAX_SLIP_FRONT)),
                        big if Settings.MPCC_MAX_SLIP_REAR is None else float(np.tan(Settings.MPCC_MAX_SLIP_REAR)),
                        10.0 * np.pi if Settings.MPCC_MAX_HEADING_ERROR is None else float(Settings.MPCC_MAX_HEADING_ERROR),
                        100.0 if Settings.MPCC_SPEED_LIMIT_FACTOR is None else float(Settings.MPCC_SPEED_LIMIT_FACTOR),
                        100.0 if Settings.MPCC_MAX_REVERSE_SPEED is None else float(Settings.MPCC_MAX_REVERSE_SPEED))

        self.track: RacelineTrack | None = None
        self.track_jax = None
        self.pol_jax = None
        self.plant: Plant | None = None
        self.qp = None
        self.optimal_control_sequence = np.zeros((self.N, NU))
        # per step: which candidate was driven, and whether none passed the safety check ("unsafe")
        self.stats = {"steps": 0, "qp_fail": 0, "new": 0, "creep": 0, "shifted": 0, "emergency": 0, "unsafe": 0, "prefix": 0,
                      "qp_time": 0.0, "step_time": 0.0}
        self.last_info: dict = {}
        self.debug: dict = {}
        self.reset()

    def reset(self):
        super().reset()
        self.delay_buffer = deque([np.zeros(NU)] * self.delay_steps, maxlen=max(self.delay_steps, 1))
        self.x_est: np.ndarray | None = None          # filtered gym state
        self.applied_prev: np.ndarray | None = None   # commands applied since the last estimate
        self.plan_X: np.ndarray | None = None
        self.plan_U: np.ndarray | None = None
        self.next_input: np.ndarray | None = None     # first input of the plan's braking manoeuvre
        self.qp_U: np.ndarray | None = None           # last QP solution (next linearization point)
        self.cert_k, self.cert_tail_inputs = self.N, None  # certified prefix length and its manoeuvre
        self.s_hint: float | None = None
        self.qp_warm: np.ndarray | None = None

    # ===================================================================== control step
    def process_observation(self, controller_observation):
        t_step = time.perf_counter()
        self.build_track(np.asarray(controller_observation["waypoints"]))
        measured = np.asarray(controller_observation["car_state"], dtype=np.float64)

        # 1. Filtered state at which the new command takes effect.
        x0 = self.predict_delayed_state(measured)
        u_prev = self.delay_buffer[-1] if self.delay_steps > 0 else self.optimal_control_sequence[0]

        # 2. Linearization point: the previous plan's inputs shifted by one step, extended with the
        # first input of its braking manoeuvre.
        U_shift = self.shifted_inputs(x0)
        # The QP relinearizes around its own previous solution (not the certified plan, which may end in
        # a braking manoeuvre after a short prefix and would pull every later plan towards braking).
        U_lin = U_shift if self.qp_U is None else np.vstack([self.qp_U[1:], self.qp_U[-1:]])
        U_bar = self.creep_inputs(x0) if self.standing(x0, U_lin) else U_lin
        qp_time, ok = 0.0, True
        for _ in range(max(1, int(Settings.MPCC_QP_ITERATIONS))):
            X_bar = self.model_rollout(x0, U_bar)
            frames = self.raceline_frames(X_bar)                    # 3.
            F, A, B = self.linearize_model(X_bar, U_bar)           # 4.
            E, J = self.linearize_errors(X_bar, frames)
            qp = self.build_qp(x0, X_bar, U_bar, F, A, B, E, J, u_prev)   # 5.
            t_qp = time.perf_counter()
            w, ok = self.solve_qp(qp)
            qp_time += time.perf_counter() - t_qp
            if not ok:
                break
            U_bar = np.clip(self.unpack(w)[1], self.u_lb, self.u_ub_plan)
        self.s_hint = float(frames[min(1, len(frames) - 1), 0])
        self.qp_U = U_bar.copy() if ok else None

        # 6. Safety check: new plan, else shifted previous plan, else the braking manoeuvre from now.
        # A stopped car whose new plan would not get it moving tries the creep plan first (rolling
        # resistance and the damped linearization near standstill can keep the QP from starting).
        order = [(U_bar, "new"), (U_shift, "shifted"), (None, "emergency")]
        if self.standing(x0, U_bar):
            order.insert(0, (self.creep_inputs(x0), "creep"))
        cands = []
        for U_c, name in order:
            if U_c is None:
                U_c = self.emergency_inputs(x0)
            safe, clear, X_c, U_c, nxt, k = self.check_prefixes(x0, U_c)
            cands.append((safe, clear, X_c, U_c, nxt, name, k, self.last_prefix["tail_inputs"]))
            if safe:
                break
        safe, clear, self.plan_X, self.plan_U, self.next_input, source, k, tail = max(cands, key=lambda c: (c[0], c[1]))
        self.cert_k, self.cert_tail_inputs = k, tail
        if not safe:
            self.stats["unsafe"] += 1
        elif k < self.N:
            self.stats["prefix"] += 1
        if not ok:
            self.qp_warm = None

        # Apply the first input.
        command = self.plan_U[0].copy()
        pending = (list(self.delay_buffer) if self.delay_steps > 0 else []) + [command] * self.n_sub
        self.applied_prev = np.asarray(pending[:self.n_sub], dtype=np.float64)
        for _ in range(self.n_sub if self.delay_steps > 0 else 0):
            self.delay_buffer.append(command.copy())
        self.optimal_control_sequence = self.plan_U.copy()
        self.after_step(ok, source, safe, clear, qp_time, time.perf_counter() - t_step)
        self.angular_control, self.translational_control = float(command[0]), float(command[1])
        return self.angular_control, self.translational_control

    # ============================================================================ steps
    def build_track(self, waypoints: np.ndarray) -> None:
        track = RacelineTrack(waypoints, mu=self.veh.mu, g=self.veh.g, lat_acc_factor_ref=0.85,
                              kappa_smoothing_window=3)
        if self.track is not None and track.fingerprint == self.track.fingerprint:
            return
        self.track = track
        self.v_profile = self.speed_profile(track)
        close = lambda a: np.append(a, a[0])
        sdf, meta = self.map_sdf()
        dtm, dmeta = self.map_dtm()
        self.dtm_jax, self.dmeta_jax = jnp.asarray(dtm, jnp.float32), jnp.asarray(dmeta, jnp.float32)
        self.track_jax = tuple(jnp.asarray(a, dtype=jnp.float32) for a in (
            np.append(track.s, track.length), close(track.xy[:, 0]), close(track.xy[:, 1]),
            close(np.cos(track.tangent)), close(np.sin(track.tangent)), close(self.v_profile), sdf, meta,
            close(self.border_ahead(track.d_left)), close(self.border_ahead(track.d_right))))
        self.pol_jax = tuple(jnp.asarray(a, dtype=jnp.float32) for a in (
            track.xy[:, 0], track.xy[:, 1], track.tangent, track.kappa))
        self.plant = Plant(self.veh, Settings.TIMESTEP_SIM, self.n_sub)
        self.qp = None
        print(f"[MPCC] track {track.fingerprint}: {track.length:.1f} m; plan {self.N} x {self.dt:.2f} s, "
              f"braking manoeuvre up to {self.n_tail * self.dt:.1f} s")
        self.reset()

    @staticmethod
    def border_ahead(d: np.ndarray) -> np.ndarray:
        """Border as run.py's leave-track check sees it: it compares the car centre with the border of
        next_waypoints[0], IGNORE_STEPS past the nearest waypoint, which can be up to IGNORE_STEPS + 1
        waypoints ahead of the car's segment. The minimum over that window, so linear interpolation
        between waypoints never exceeds it."""
        k = int(getattr(Settings, "IGNORE_STEPS", 1)) + 2
        return np.min([np.roll(d, -j) for j in range(k)], axis=0)

    def speed_profile(self, track: RacelineTrack) -> np.ndarray:
        """Speed limit per waypoint (driving style): cornering sqrt(f_lat mu g / |kappa|), capped at v_max,
        then a backward braking pass at f_brake min(|a_min|, mu g) so later corners can be braked for."""
        veh = self.veh
        mu_g = veh.mu * veh.g
        v = np.minimum(veh.v_max, np.sqrt(Settings.MPCC_SPEED_PROFILE_LAT * mu_g
                                          / np.maximum(np.abs(track.kappa), 1e-6)))
        a_brake = Settings.MPCC_SPEED_PROFILE_BRAKE * min(abs(veh.a_min), mu_g)
        for _ in range(2):
            for i in range(track.n_points - 1, -1, -1):
                j = (i + 1) % track.n_points
                v[i] = min(v[i], np.sqrt(v[j] ** 2 + 2.0 * a_brake * track.seg_len[i]))
        return v

    @staticmethod
    def map_sdf():
        """Signed distance field of the map image (as the simulator reads it: pixel <= 128 is an
        obstacle). Inside obstacles the depth is measured to the boundary of the obstacles thickened
        by THICKEN_PIXELS, so a thin wall has a deep inside with a strong outward gradient; distances
        in free space stay exact. Lightly smoothed, never upwards (thin walls would open up)."""
        if Settings.BLANK_MAP:
            return np.full((2, 2), 100.0), np.array([-1e4, -1e4, 1.0, 0.0, 1e4])
        import os
        import yaml
        from PIL import Image
        from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter
        from utilities.map_scale import scale_map_metadata
        with open(Settings.MAP_CONFIG_FILE) as f:
            meta = scale_map_metadata(yaml.safe_load(f))
        img_path = meta["image"]
        if not os.path.isabs(img_path):
            img_path = os.path.join(os.path.dirname(Settings.MAP_CONFIG_FILE), img_path)
        img = np.array(Image.open(img_path).convert("L").transpose(Image.FLIP_TOP_BOTTOM), dtype=np.float64)
        free = img > 128.0
        res = float(meta["resolution"])
        thick = binary_dilation(~free, iterations=THICKEN_PIXELS)
        sdf = np.where(free, res * distance_transform_edt(free), -res * distance_transform_edt(thick))
        sdf = np.minimum(sdf, gaussian_filter(sdf, 1.0, mode="nearest"))
        ox, oy, oyaw = (float(v) for v in meta["origin"][:3])
        return sdf, np.array([ox, oy, np.cos(oyaw), np.sin(oyaw), res])

    @staticmethod
    def map_dtm(upsample=4):
        """Clearance grid for the certificate. The simulator collides when a car corner lies in an obstacle
        pixel of the binarized map image (pixel <= 128; rows from the map origin upwards, as
        laser_models.ScanSimulator2D). On a grid ``upsample`` times finer: distance from each sub-pixel to
        the nearest obstacle sub-pixel, minus half a sub-pixel. 0 exactly inside obstacle pixels,
        otherwise the distance to the nearest obstacle pixel within half a sub-pixel."""
        if Settings.BLANK_MAP:
            return np.full((2, 2), 100.0), np.array([-1e4, -1e4, 1.0, 0.0, 1e4])
        import os
        import yaml
        from PIL import Image
        from scipy.ndimage import distance_transform_edt
        from utilities.map_scale import scale_map_metadata
        with open(Settings.MAP_CONFIG_FILE) as f:
            meta = scale_map_metadata(yaml.safe_load(f))
        img_path = meta["image"]
        if not os.path.isabs(img_path):
            img_path = os.path.join(os.path.dirname(Settings.MAP_CONFIG_FILE), img_path)
        img = np.array(Image.open(img_path).transpose(Image.FLIP_TOP_BOTTOM), dtype=np.float64)
        if img.ndim == 3:
            img = img[..., 0]
        res = float(meta["resolution"])
        ox, oy, oyaw = (float(v) for v in meta["origin"][:3])
        free = np.kron(img > 128.0, np.ones((upsample, upsample), dtype=bool))
        fine = res / upsample
        dtm = np.maximum(fine * distance_transform_edt(free) - 0.5 * fine, 0.0)
        return dtm, np.array([ox, oy, np.cos(oyaw), np.sin(oyaw), fine])

    def predict_delayed_state(self, measured: np.ndarray) -> np.ndarray:
        """Filtered state advanced over the control delay with the buffered commands.

        Filter: the last estimate is predicted with the car model and the commands applied since,
        then corrected towards the measurement by MPCC_STATE_FILTER_GAIN. Position or heading
        innovations above 0.5 m / 0.5 rad reset the estimate to the measurement.
        """
        gain = Settings.MPCC_STATE_FILTER_GAIN
        est = measured
        if gain < 1.0 and self.x_est is not None and self.applied_prev is not None:
            pred = self.plant.rollout(self.x_est, self.applied_prev, n_sub=1)[-1].astype(np.float64)
            innov = measured - pred
            innov[POSE_THETA_IDX] = wrap_angle(innov[POSE_THETA_IDX])
            jump = np.hypot(innov[POSE_X_IDX], innov[POSE_Y_IDX]) > 0.5 or abs(innov[POSE_THETA_IDX]) > 0.5
            if np.all(np.isfinite(pred)) and not jump:
                est = pred + gain * innov
                est[POSE_THETA_IDX] = wrap_angle(est[POSE_THETA_IDX])
                est[POSE_THETA_COS_IDX] = np.cos(est[POSE_THETA_IDX])
                est[POSE_THETA_SIN_IDX] = np.sin(est[POSE_THETA_IDX])
        self.x_est = est
        state = est
        if self.delay_steps > 0:
            state = self.plant.rollout(est, np.asarray(self.delay_buffer), n_sub=1)[-1].astype(np.float64)
        return state[GYM_OF_X].copy()

    def shifted_inputs(self, x0: np.ndarray) -> np.ndarray:
        """The previous plan's inputs one step later, extended with the first input of its braking
        manoeuvre, so the shifted plan follows the previously certified trajectory. No plan yet:
        stand still."""
        if self.plan_U is None:
            U = np.zeros((self.N, NU))
            U[:, IU_STEER] = np.clip(x0[IX_DELTA] / self.veh.steering_multiplier, self.u_lb[0], self.u_ub[0])
            return U
        return np.vstack([self.plan_U[1:], self.next_input[None]])

    def standing(self, x0: np.ndarray, U: np.ndarray) -> bool:
        """The car is (nearly) stopped and the inputs keep it there. This is a poor linearization point:
        rolling resistance must be overcome before the car moves, and near standstill the linearized
        model damps the speed so strongly that more throttle looks useless."""
        first = max(1, int(round(0.4 / self.dt)))     # the plan must get the car moving within 0.4 s
        return abs(x0[IX_VX]) < 0.1 and np.max(np.abs(self.model_rollout(x0, U[:first])[:, IX_VX])) < 0.2

    def creep_inputs(self, x0: np.ndarray) -> np.ndarray:
        """Linearization point for a stopped car: gentle throttle."""
        U = np.zeros((self.N, NU))
        U[:, IU_STEER] = np.clip(x0[IX_DELTA] / self.veh.steering_multiplier, self.u_lb[0], self.u_ub[0])
        U[:, IU_ACCEL] = 0.5 * self.u_ub_plan[IU_ACCEL]
        return U

    def emergency_inputs(self, x0: np.ndarray) -> np.ndarray:
        """A braking manoeuvre from now (its first N inputs): the first one that is safe from x0, else the
        one that keeps the most distance."""
        self.check(x0, np.zeros((0, NU)))
        return self.last_cert["inputs"][:self.N]

    def check_prefixes(self, x0: np.ndarray, U: np.ndarray):
        """Certificate of a candidate's first input: its first k stages followed by a braking manoeuvre,
        for k in MPCC_CERT_PREFIXES (shares of the horizon, longest first; at least one stage). Any safe k
        makes the first input safe: the next step can repeat the rest of that certified trajectory. The
        candidate becomes those k inputs followed by the manoeuvre's (the same trajectory, since the
        manoeuvre was simulated from the same state with the same model). Returns (safe, clearance,
        states, inputs, input after the horizon, k)."""
        X = self.model_rollout(x0, U)
        ks = sorted({min(self.N, max(1, int(round(f * self.N)))) for f in Settings.MPCC_CERT_PREFIXES}, reverse=True)
        best = None
        for k in ks:
            safe, clear, nxt = self.check(x0, U[:k])
            if best is None or clear > best[1]:
                best = (safe, clear, k, nxt, self.last_cert["inputs"])
            if safe:
                best = (safe, clear, k, nxt, self.last_cert["inputs"])
                break
        safe, clear, k, nxt, Ut = best
        self.last_prefix = {"k": k, "tail_inputs": Ut}     # for the viewer: certified prefix and manoeuvre
        if k == self.N:
            return safe, clear, X, U, nxt, k
        U_k = np.vstack([U[:k], Ut[:self.N - k]])
        nxt = Ut[self.N - k] if self.N - k < len(Ut) else Ut[-1]
        return safe, clear, self.model_rollout(x0, U_k), U_k, nxt, k

    def nearest_index(self, x: np.ndarray) -> int:
        s, _, _ = self.track.project(x[None, :2], x[None, IX_PSI], self.s_hint, window_ahead=3.0)
        return int(np.searchsorted(self.track.s, s[0], side="right") - 1) % self.track.n_points

    def check(self, x0: np.ndarray, U: np.ndarray):
        """Safety certificate of the plan U (possibly no inputs) from x0: safe if it, followed by any of the
        braking manoeuvres, keeps every corner more than MPCC_CHECK_MARGIN from the simulator's obstacle
        pixels at every simulator step, and stops. Returns (safe, clearance, first input of the
        certifying manoeuvre); the certifying manoeuvre is the first safe one in MPCC_MANOEUVRES, or the
        one with the most clearance if none is safe. Per-manoeuvre results are kept in ``last_cert``."""
        U = np.asarray(U, dtype=np.float64).reshape(-1, NU)
        x_end = self.model_rollout(x0, U)[-1] if len(U) else x0
        clear, v_end, U_t = certificate(
            jnp.asarray(x0, jnp.float32), jnp.asarray(U, jnp.float32), self.nearest_index(x_end), self.mans,
            self.pol_jax, self.track_jax[6], self.track_jax[7], self.dtm_jax, self.dmeta_jax, self.car_params,
            self.n_tail, self.dt, self.n_sub, self.ode_model, self.corners, self.tail_prm)
        clear, v_end = np.asarray(clear, dtype=np.float64), np.asarray(v_end, dtype=np.float64)
        ok = (clear > Settings.MPCC_CHECK_MARGIN) & (v_end <= STOP_SPEED)
        k = int(np.argmax(ok)) if ok.any() else int(np.argmax(clear))
        U_t = np.asarray(U_t[k], dtype=np.float64)
        self.last_cert = {"ok": ok, "clear": clear, "v_end": v_end, "chosen": k, "inputs": U_t}
        return bool(ok[k]), float(clear[k]), U_t[0]

    def raceline_frames(self, X: np.ndarray) -> np.ndarray:
        """(s_bar, n_bar, kappa) of every planned position; s_bar continuous along the plan.

        Each stage is projected only near the previous stage's arc length (at most the distance
        the car can travel in one stage), so a plan cannot jump onto a later part of the track.
        """
        L = self.track.length
        step = self.veh.v_max * self.dt + 0.2
        s0, n0, _ = self.track.project(X[:1, :2], X[:1, IX_PSI], self.s_hint, window_ahead=3.0)
        s, n = [float(s0[0])], [float(n0[0])]
        for k in range(1, len(X)):
            sk, nk, _ = self.track.project(X[k:k + 1, :2], X[k:k + 1, IX_PSI], s[-1],
                                           window_back=step, window_ahead=step)
            s.append(s[-1] + (float(sk[0]) - s[-1] + 0.5 * L) % L - 0.5 * L)
            n.append(float(nk[0]))
        s, n = np.array(s), np.array(n)
        kappa = self.track.kappa_at(s)
        lim = 0.8 / np.maximum(np.abs(kappa), 1e-6)    # keep 1 - n kappa away from 0
        return np.stack([s, np.clip(n, -lim, lim), kappa], axis=1)

    def model_rollout(self, x0: np.ndarray, U: np.ndarray) -> np.ndarray:
        X = rollout(jnp.asarray(x0, jnp.float32), jnp.asarray(U, jnp.float32), self.car_params,
                    self.dt, self.n_sub, self.ode_model)
        return np.asarray(X, dtype=np.float64)

    def linearize_model(self, X: np.ndarray, U: np.ndarray):
        F, A, B = linearize_dynamics(jnp.asarray(X[:-1], jnp.float32), jnp.asarray(U, jnp.float32),
                                     self.car_params, self.dt, self.n_sub, self.ode_model)
        return (np.asarray(F, dtype=np.float64), np.nan_to_num(np.asarray(A, dtype=np.float64)),
                np.nan_to_num(np.asarray(B, dtype=np.float64)))

    def linearize_errors(self, X: np.ndarray, frames: np.ndarray):
        fr = frames.copy()
        fr[:, 0] -= np.floor(fr[0, 0] / self.track.length) * self.track.length   # keep float32 precise
        E, J = linearize_errors(jnp.asarray(X, jnp.float32), jnp.asarray(fr, jnp.float32), self.track_jax,
                                self.corners, self.err_prm)
        return np.asarray(E, dtype=np.float64), np.asarray(J, dtype=np.float64)

    # ================================================================================ QP
    def ix(self, k):
        return k * NX

    def iu(self, k):
        return (self.N + 1) * NX + k * NU

    def isl(self, k):  # slacks of the soft constraints of stage k = 1..N
        return (self.N + 1) * NX + self.N * NU + (k - 1) * NH

    def build_qp(self, x0, X_bar, U_bar, F, A, B, E, J, u_prev):
        """Sparse QP data (triplets) in absolute variables w = [x_0..x_N, u_0..u_N-1, slacks].
        The triplet positions depend only on N, so the sparsity pattern is fixed."""
        N = self.N
        n_s = N * NH
        n_w = self.isl(N + 1)
        P = np.asarray(Settings.MPCC_PROX_STATE, dtype=np.float64)
        P_u = np.asarray(Settings.MPCC_PROX_INPUT, dtype=np.float64)
        R = np.asarray(Settings.MPCC_R_RATE, dtype=np.float64)
        Hr, Hc, Hv = [], [], []
        g = np.zeros(n_w)

        def h_add(rows, cols, vals):
            Hr.append(np.ravel(rows)); Hc.append(np.ravel(cols)); Hv.append(np.ravel(vals).astype(np.float64))

        xi = np.arange(N + 1)[:, None] * NX + np.arange(NX)[None, :]
        ui = self.iu(0) + np.arange(N)[:, None] * NU + np.arange(NU)[None, :]
        # proximal term around the linearization point
        h_add(xi, xi, np.broadcast_to(2.0 * P, xi.shape))
        g[xi] -= 2.0 * P * X_bar
        # progress of the last state: -q_p s_N (linear)
        g[xi[N]] -= Settings.MPCC_Q_PROGRESS * J[N, 1]
        # squared linearized errors q (J x + e - J x_bar)^2: lateral offset over stages 1..N,
        # heading error at the last stage
        def sq(ks, row, q):
            jr = J[ks, row]
            c = E[ks, row] - np.einsum("kx,kx->k", jr, X_bar[ks])
            h_add(np.repeat(xi[ks], NX, axis=1), np.tile(xi[ks], NX),
                  2.0 * q * np.einsum("ki,kj->kij", jr, jr).reshape(len(ks), -1))
            g[xi[ks]] += 2.0 * q * c[:, None] * jr
        sq(np.arange(1, N + 1), 0, Settings.MPCC_Q_CONTOUR)
        sq(np.array([N]), 2, Settings.MPCC_Q_HEADING_END)
        # inputs: proximal term and rate penalty R (u_k - u_k-1)^2, u_-1 = last applied command
        diag_u = np.tile(2.0 * (P_u + R), (N, 1))
        diag_u[:-1] += 2.0 * R
        h_add(ui, ui, diag_u)
        h_add(ui[1:], ui[:-1], np.tile(-2.0 * R, (N - 1, 1)))
        h_add(ui[:-1], ui[1:], np.tile(-2.0 * R, (N - 1, 1)))
        g[ui] -= 2.0 * P_u * U_bar
        g[ui[0]] -= 2.0 * R * u_prev
        # slacks: L1 sigma + 1/2 L2 sigma^2
        si = np.arange(self.isl(1), n_w)
        h_add(si, si, np.full(n_s, Settings.MPCC_SLACK_L2))
        g[si] += Settings.MPCC_SLACK_L1

        Ar, Ac, Av, lbg, ubg = [], [], [], [], []
        row = 0

        def a_add(rows, cols, vals):
            Ar.append(np.ravel(rows)); Ac.append(np.ravel(cols)); Av.append(np.ravel(vals).astype(np.float64))

        # linearized dynamics: x_k+1 - A x_k - B u_k = F - A x_bar - B u_bar
        dr = row + np.arange(N)[:, None] * NX + np.arange(NX)[None, :]
        a_add(dr, xi[1:], np.ones((N, NX)))
        a_add(np.repeat(dr, NX, axis=1), np.repeat(xi[:-1], NX, axis=0).reshape(N, -1), -A.reshape(N, -1))
        a_add(np.repeat(dr, NU, axis=1), np.repeat(ui, NX, axis=0).reshape(N, -1), -B.reshape(N, -1))
        rhs = F - np.einsum("kij,kj->ki", A, X_bar[:-1]) - np.einsum("kij,kj->ki", B, U_bar)
        lbg.append(rhs.ravel()); ubg.append(rhs.ravel())
        row += N * NX
        # soft constraints, stages 1..N: J_h x - sigma <= bound - h + J_h x_bar
        Jh = J[1:, 3:]
        hr = row + np.arange(N)[:, None] * NH + np.arange(NH)[None, :]
        a_add(np.repeat(hr, NX, axis=1), np.repeat(xi[1:], NH, axis=0).reshape(N, -1), Jh.reshape(N, -1))
        a_add(hr, si.reshape(N, NH), -np.ones((N, NH)))
        bound = np.r_[np.full(NW, -Settings.MPCC_WALL_MARGIN), np.full(NB, 1e3 if Settings.MPCC_CENTER_BORDER_SLACK is None else Settings.MPCC_CENTER_BORDER_SLACK),
                      np.zeros(NS)]
        ub = bound - E[1:, 3:] + np.einsum("khx,kx->kh", Jh, X_bar[1:])
        lbg.append(np.full(N * NH, -np.inf)); ubg.append(ub.ravel())
        row += N * NH
        # servo rate inside the simulator's clip: sv_min <= servo_p (m u_steer - delta) <= sv_max
        veh = self.veh
        sr = row + np.arange(N)
        a_add(sr, ui[:, IU_STEER], np.full(N, veh.servo_p * veh.steering_multiplier))
        a_add(sr, xi[:-1, IX_DELTA], np.full(N, -veh.servo_p))
        lbg.append(np.full(N, 0.98 * veh.sv_min)); ubg.append(np.full(N, 0.98 * veh.sv_max))
        row += N

        lbw = np.full(n_w, -np.inf)
        ubw = np.full(n_w, np.inf)
        lbw[:NX] = ubw[:NX] = x0
        lbw[ui] = self.u_lb
        ubw[ui] = self.u_ub_plan
        lbw[si] = 0.0
        return {"H": (np.concatenate(Hr), np.concatenate(Hc), np.concatenate(Hv), n_w),
                "A": (np.concatenate(Ar), np.concatenate(Ac), np.concatenate(Av), row, n_w),
                "g": g, "lbg": np.concatenate(lbg), "ubg": np.concatenate(ubg), "lbw": lbw, "ubw": ubw,
                "w_bar": np.concatenate([X_bar.ravel(), U_bar.ravel(), np.zeros(n_s)])}

    @staticmethod
    def to_csc(r, c, v, shape):
        from scipy.sparse import coo_matrix
        M = coo_matrix((v, (r, c)), shape=shape).tocsc()
        M.sum_duplicates()
        return M

    def solve_qp(self, qp):
        """Solve with CasADi's conic interface (solver and sparsity created on the first call)."""
        Hr, Hc, Hv, n_w = qp["H"]
        Ar, Ac, Av, n_g, _ = qp["A"]
        Hm = self.to_csc(Hr, Hc, Hv, (n_w, n_w))
        Am = self.to_csc(Ar, Ac, Av, (n_g, n_w))
        if self.qp is None:
            H_sp = ca.Sparsity(n_w, n_w, Hm.indptr.tolist(), Hm.indices.tolist())
            A_sp = ca.Sparsity(n_g, n_w, Am.indptr.tolist(), Am.indices.tolist())
            opts = {"error_on_fail": False, "print_time": False}
            opts.update(Settings.MPCC_QP_OPTIONS.get(Settings.MPCC_QP_SOLVER, {}))
            self.qp = (ca.conic("mpcc_qp", Settings.MPCC_QP_SOLVER, {"h": H_sp, "a": A_sp}, opts), H_sp, A_sp)
        solver, H_sp, A_sp = self.qp
        w0 = self.qp_warm if self.qp_warm is not None and len(self.qp_warm) == len(qp["g"]) else qp["w_bar"]
        sol = solver(h=ca.DM(H_sp, Hm.data), g=qp["g"], a=ca.DM(A_sp, Am.data), lba=qp["lbg"], uba=qp["ubg"],
                     lbx=qp["lbw"], ubx=qp["ubw"], x0=w0)
        w = np.asarray(sol["x"]).ravel()
        ok = bool(solver.stats().get("success", False)) and np.all(np.isfinite(w))
        if ok:
            self.qp_warm = w
        return w, ok

    def unpack(self, w: np.ndarray):
        X = w[:self.iu(0)].reshape(self.N + 1, NX)
        U = w[self.iu(0):self.isl(1)].reshape(self.N, NU)
        return X, U

    # ============================================================================= misc
    @property
    def render_utils(self):
        return self._render_utils

    @render_utils.setter
    def render_utils(self, ru):
        # The rollout layer (here: the braking manoeuvre) is red by default, like the track borders. Set
        # before the first frame: the browser reads layer colours once, when the page loads.
        self._render_utils = ru
        if ru is not None:
            ru.mppi_visualization_color = (0, 200, 255)

    def after_step(self, ok, source, safe, clear, qp_time, step_time):
        st = self.stats
        st["steps"] += 1
        st["qp_fail"] += int(not ok)
        st[source] += 1
        st["qp_time"] += qp_time
        st["step_time"] += step_time
        self.debug = {"source": source, "safe": safe, "clear": round(clear, 3)}
        self.last_info = {"qp_ok": ok, "qp_ms": round(1e3 * qp_time, 1), "step_ms": round(1e3 * step_time, 1),
                          **self.debug}
        if st["steps"] % STATS_PRINT_EVERY == 0:
            n = st["steps"]
            print(f"[MPCC] {n} steps: QP failed {100 * st['qp_fail'] / n:.1f}%, creep {100 * st['creep'] / n:.1f}%, shifted plan "
                  f"{100 * st['shifted'] / n:.1f}% (certified on a shorter prefix {100 * st['prefix'] / n:.1f}%), braking manoeuvre {100 * st['emergency'] / n:.1f}%, no safe candidate "
                  f"{100 * st['unsafe'] / n:.1f}%, mean QP {1e3 * st['qp_time'] / n:.1f} ms, "
                  f"mean step {1e3 * st['step_time'] / n:.1f} ms | last: {self.last_info}")
        if self.render_utils is not None:
            # Viewer: orange = the certified prefix of the plan, cyan = the braking manoeuvre that certified
            # it, from the end of the prefix to standstill (what the safety certificate checked).
            def to_gym(X):
                traj = np.zeros((len(X), NUMBER_OF_STATES))
                traj[:, GYM_OF_X] = X
                traj[:, POSE_THETA_COS_IDX] = np.cos(X[:, IX_PSI])
                traj[:, POSE_THETA_SIN_IDX] = np.sin(X[:, IX_PSI])
                return traj
            k = self.cert_k
            tail = self.model_rollout(self.plan_X[k], self.cert_tail_inputs)
            self.render_utils.update_mpc(rollout_trajectory=to_gym(tail)[None],
                                         optimal_trajectory=to_gym(self.plan_X[:k + 1])[None])
            self.render_utils.set_label_dict({
                "MPCC": f"{source}{'' if safe else ' (NO SAFE CANDIDATE)'}, certified prefix {k * self.dt:.2f} s, "
                        f"clearance {clear:.3f} m"})
