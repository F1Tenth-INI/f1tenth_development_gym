"""acados NMPC with the safe tube around the raceline as terminal set (``model.py``, ``tube.py``, ``certifier.py``).

Each control step:

1. Predict the state at which the new command takes effect (control delay) with
   the commands still in the delay buffer.
2. Solve the OCP over 1.2 s; the plan has to end inside the tube (speed below the tube's
   speed bound, lateral offset and heading inside its cross-section).
3. Replay the plan on the simulator dynamics, continued by the tube controller for
   ``TUBE_FOLLOW_STEPS`` periods, then braking along the raceline down to exact standstill.
   If it passes all checks, it becomes the stored plan.  The continuation is a certificate,
   not part of the OCP: the horizon stays short.
4. Otherwise keep following the stored plan, shifted by one control period, with feedback.
   It already contains the continuation and the stop, so this needs no feasible OCP.
5. If the car has left the neighbourhood of the stored plan, or the stored plan does not
   pass the replay any more, brake with the emergency policy until a new plan passes.

Scope: if every prediction is exact, the car starts with a safe plan (e.g. parked inside
the track) and its model equals the simulator, then step 4 always succeeds and no border
is touched.  Model error, delay jitter and localisation are covered by margins, feedback
and sampled perturbations, which is not a robust guarantee.  Step 5 is best effort.
Opponents are not considered.
"""

from __future__ import annotations

import copy
import time
from collections import deque

import numpy as np

from Control_Toolkit_ASF.Controllers import template_planner
from utilities.Settings import Settings
from utilities.car_files.vehicle_parameters import VehicleParameters
from utilities.state_utilities import (
    ANGULAR_VEL_Z_IDX,
    LINEAR_VEL_X_IDX,
    LINEAR_VEL_Y_IDX,
    POSE_THETA_COS_IDX,
    POSE_THETA_IDX,
    POSE_THETA_SIN_IDX,
    POSE_X_IDX,
    POSE_Y_IDX,
    STEERING_ANGLE_IDX,
)

from . import config as cfg
from .certifier import BRAKE, PLAN, STOP, TUBE, Certifier, Plan, Replay
from .feedback import LateralFeedback
from .find_tube import load_or_build_tube
from .model import IU_ACCEL, IU_STEER, IX_DELTA, IX_MU, IX_N, IX_R, IX_S, IX_VX, IX_VY, NU, NX, create_solver
from .plant import Plant, border_clearance, gym_to_frenet
from .track import RacelineTrack, wrap_angle

STATS_PRINT_EVERY = 250
SOURCES = ("solver", "stored", "emergency")
RESTART_AFTER = 6  # rejected solves in a row before the SQP restarts from the stored plan


def esc_accel(veh, accel_cmd):
    """Acceleration produced by a raw command (NumPy version of ``model.esc_accel``)."""
    blend = np.tanh(25.0 * accel_cmd)
    return accel_cmd * 0.5 * ((1.0 - blend) * veh.brake_multiplier + (1.0 + blend) * veh.accel_multiplier)


class SafeMPCPlanner(template_planner):
    def __init__(self):
        super().__init__()
        print("Loading SafeMPCPlanner (acados)")
        if Settings.MOTOR_PID_IN_CAR_MODEL:
            raise ValueError("mpc-acados needs acceleration commands (MOTOR_PID_IN_CAR_MODEL = False)")
        self.veh = VehicleParameters(Settings.CONTROLLER_CAR_PARAMETER_FILE)
        if Settings.FRICTION_FOR_CONTROLLER is not None:
            self.veh.mu = Settings.FRICTION_FOR_CONTROLLER
        self.dt = float(Settings.TIMESTEP_CONTROL)
        self.n_sub = int(round(Settings.TIMESTEP_CONTROL / Settings.TIMESTEP_SIM))
        self.delay_steps = int(round(Settings.CONTROL_DELAY / Settings.TIMESTEP_SIM))
        self.N, self.M = cfg.N_HORIZON, cfg.CERT_STEPS
        self.grid = np.ones(self.N, dtype=int)
        assert self.N + cfg.TUBE_FOLLOW_STEPS < self.M, "CERT_STEPS must leave time for the final stop"

        self.track: RacelineTrack | None = None
        self.plant: Plant | None = None
        self.solver = self.f_fine = self.certifier = self.feedback = self.tube = None
        self.optimal_control_sequence = np.zeros((self.N, NU))
        self.last_info: dict = {}
        self.debug: dict = {}
        self.reset()

    def reset(self):
        super().reset()
        self.stats = {**{k: 0 for k in SOURCES}, "steps": 0, "unsafe_stored": 0, "solve_time": 0.0,
                      "step_time": 0.0, "max_prediction_error": 0.0}
        self.delay_buffer = deque([np.zeros(2)] * self.delay_steps, maxlen=max(self.delay_steps, 1))
        self.last_command = np.zeros(2)
        self.plan: Plan | None = None        # stored plan, reference starts at the next predicted state
        self.iterate = None                  # (time grid, X, U) of the last solve
        self.rejected = 0
        self.s_hint: float | None = None

    # ------------------------------------------------------------------ setup
    def _ensure_track(self, waypoints: np.ndarray) -> None:
        track = RacelineTrack(
            waypoints,
            mu=self.veh.mu,
            g=self.veh.g,
            lat_acc_factor_ref=cfg.LAT_ACC_FACTOR_REF,
            kappa_smoothing_window=cfg.KAPPA_SMOOTHING_WINDOW,
        )
        if self.track is not None and track.fingerprint == self.track.fingerprint:
            return
        t0 = time.time()
        print(f"[SafeMPC] building acados solver for track {track.fingerprint} (cached builds are instant) ...")
        self.track = track
        self.plant = Plant(self.veh, Settings.TIMESTEP_SIM, self.n_sub)
        ocp_veh = copy.copy(self.veh)
        ocp_veh.mu *= cfg.PLAN_MU_FACTOR
        self.solver, self.f_fine = create_solver(ocp_veh, track, self.dt, self.n_sub)
        self.feedback = LateralFeedback(self.veh, self.dt, self.n_sub, float(np.abs(track.kappa).max()))
        self.tube = load_or_build_tube(track, cfg.TUBE_FRICTION_FACTOR, Settings.MAP_NAME)
        self._terminal_profiles()
        self.certifier = Certifier(self.veh, track, Settings.TIMESTEP_SIM, self.n_sub, self.tube)
        self.reset()
        # compile all jitted functions before the first control step
        self.plant.rollout(np.zeros(10), np.zeros((max(self.delay_steps, 1), 2)), n_sub=1)
        for perturbed in (False, True):
            self.certifier.replay(np.zeros(10), np.zeros(2), self._parked_plan(np.zeros(10)), perturbed)
        print(f"[SafeMPC] solver and certifier ready in {time.time() - t0:.1f}s")

    # --------------------------------------------------------------- coordinates
    def _frenet_state(self, state: np.ndarray, accel_prev: float) -> np.ndarray:
        s, n, mu = gym_to_frenet(self.track, state, self.s_hint)
        return np.array([s[0], n[0], mu[0], state[LINEAR_VEL_X_IDX], state[LINEAR_VEL_Y_IDX],
                         state[ANGULAR_VEL_Z_IDX], state[STEERING_ANGLE_IDX], accel_prev], dtype=np.float64)

    def _gym_states(self, X: np.ndarray) -> np.ndarray:
        out = np.zeros((len(X), 10))
        out[:, [POSE_X_IDX, POSE_Y_IDX]] = self.track.to_xy(X[:, IX_S], X[:, IX_N])
        psi = wrap_angle(self.track.tangent_at(X[:, IX_S]) + X[:, IX_MU])
        out[:, POSE_THETA_IDX], out[:, POSE_THETA_COS_IDX], out[:, POSE_THETA_SIN_IDX] = psi, np.cos(psi), np.sin(psi)
        out[:, LINEAR_VEL_X_IDX], out[:, LINEAR_VEL_Y_IDX] = X[:, IX_VX], X[:, IX_VY]
        out[:, ANGULAR_VEL_Z_IDX], out[:, STEERING_ANGLE_IDX] = X[:, IX_R], X[:, IX_DELTA]
        return out

    # --------------------------------------------------------------- terminal set
    def _terminal_profiles(self) -> None:
        """Bounds of the OCP's terminal set along the track (track arc length)."""
        tube, share = self.tube, cfg.TERMINAL_TUBE_SHARE
        self.tube_scale = tube.length / self.track.length  # tube (arc-spline) arc length per track arc length
        half_n = share * np.sqrt(np.maximum(tube.alpha, 0.0)) * tube.meta["size"]
        self.term_s = tube.s_grid
        self.term_v = np.maximum(tube.v_bound - 0.05, tube.consts["v_lo"])
        self.term_n = np.maximum(half_n, 1e-3)

    def _terminal_params(self, s_track: float, v: float) -> np.ndarray:
        s = np.mod(s_track * self.tube_scale, self.tube.length)
        n_half = float(np.interp(s, self.term_s, self.term_n, period=self.tube.length))
        v_term = float(np.interp(s, self.term_s, self.term_v, period=self.tube.length))
        v_tube = float(np.clip(v, self.tube.consts["v_lo"], v_term))
        mu_ref = float(self.tube.steady_np(v_tube, self.tube.kappa_np(s, v_tube))[1])
        return np.array([v_term, n_half, 0.5 * n_half, mu_ref])

    # --------------------------------------------------------------- plans
    def _parked_plan(self, state: np.ndarray) -> Plan:
        """Only the standstill policy."""
        M = self.M
        return Plan(np.tile(state, (M, 1)), np.zeros(M), np.zeros((M, 2)), np.zeros((M, 5)), np.full(M, STOP))

    def _solver_plan(self, X: np.ndarray, U: np.ndarray, grid: np.ndarray) -> Plan:
        """Solver output on the control periods, then the tube controller, then braking along the raceline."""
        t, k = np.concatenate([[0], np.cumsum(grid)]), np.arange(self.M)
        stage = np.clip(np.searchsorted(t, k, side="right") - 1, 0, self.N - 1)
        Xk = np.stack([np.interp(k, t, X[:, i]) for i in range(NX)], axis=1)
        K = self.feedback(Xk[:, IX_VX], self.track.kappa_at(Xk[:, IX_S]))
        mode = np.where(k < t[-1], PLAN, np.where(k < t[-1] + cfg.TUBE_FOLLOW_STEPS, TUBE, BRAKE))
        return Plan(self._gym_states(Xk), self.track.tangent_at(Xk[:, IX_S]), U[stage], K, mode)

    def _checked_plan(self, plan: Plan, replay: Replay) -> Plan:
        """The replayed trajectory itself as reference: exact predictions reproduce exactly the checked commands."""
        return plan._replace(ref=replay.states[:-1], u=replay.commands)

    def _near_plan(self, state: np.ndarray) -> bool:
        ref = self.plan.ref[0]
        if not self.plan.active[0]:  # tube, braking or standstill policy: state feedback, no reference
            return True
        return (np.hypot(state[POSE_X_IDX] - ref[POSE_X_IDX], state[POSE_Y_IDX] - ref[POSE_Y_IDX]) < cfg.EMERGENCY_POSITION
                and abs(wrap_angle(state[POSE_THETA_IDX] - ref[POSE_THETA_IDX])) < np.deg2rad(cfg.EMERGENCY_HEADING_DEG)
                and abs(state[LINEAR_VEL_X_IDX] - ref[LINEAR_VEL_X_IDX]) < cfg.EMERGENCY_SPEED)

    # --------------------------------------------------------------- policies
    def _raceline_steering(self, x: np.ndarray) -> float:
        """Raw Stanley-like steering command within the servo rate limit."""
        veh = self.veh
        delta = x[IX_DELTA]
        cmd = (np.arctan((veh.lf + veh.lr) * float(self.track.kappa_at(x[IX_S]))) - cfg.GUESS_K_HEADING * x[IX_MU]
               - np.arctan(cfg.GUESS_K_LATERAL * x[IX_N] / (abs(x[IX_VX]) + 1.0)))
        d_delta = 0.98 * veh.sv_max / veh.servo_p
        cmd = np.clip(cmd, max(veh.s_min, delta - d_delta), min(veh.s_max, delta + d_delta))
        return float(cmd) / veh.steering_multiplier

    def _braking_command(self, x: np.ndarray, factor: float) -> float:
        """Raw command that brakes with ``factor`` of the grip not needed for cornering and fades out at rest."""
        veh, mu_g, v = self.veh, self.veh.mu * self.veh.g, x[IX_VX]
        if v <= 0.0:
            return float(-cfg.STANDSTILL_GAIN * v / veh.accel_multiplier)
        a_lat = min(max(abs(v * x[IX_R]), v * v * abs(float(self.track.kappa_at(x[IX_S])))), 0.95 * mu_g)
        resistance = veh.c_rr * veh.g + veh.curve_resistance_factor * a_lat
        brake = factor * np.sqrt(mu_g ** 2 - a_lat ** 2) - resistance
        return float(-min(max(brake, 0.0), cfg.STANDSTILL_GAIN * v) / veh.brake_multiplier)

    def _launch_guess(self, x0: np.ndarray, steps: int) -> tuple[np.ndarray, np.ndarray]:
        """Drive along the raceline at a moderate speed (OCP model)."""
        veh, mu_g = self.veh, self.veh.mu * self.veh.g
        X, U = np.empty((steps + 1, NX)), np.empty((steps, NU))
        X[0] = x0
        for k in range(steps):
            x = X[k]
            v_tgt = min(cfg.GUESS_MAX_SPEED, float(self.track.v_ref_at(x[IX_S])),
                        cfg.GUESS_SPEED_FACTOR * float(self.track.v_wp_at(x[IX_S])))
            a = np.clip(cfg.GUESS_SPEED_GAIN * (v_tgt - x[IX_VX]), -0.5 * mu_g, min(veh.a_max, 0.5 * mu_g))
            accel = a / (veh.accel_multiplier if a > 0.0 else veh.brake_multiplier)
            U[k, IU_STEER], U[k, IU_ACCEL] = self._raceline_steering(x), accel
            X[k + 1] = np.asarray(self.f_fine(x, U[k])).ravel()
        return X, U

    # --------------------------------------------------------------- OCP
    def _initial_guess(self, x0, replay: Replay | None, grid):
        t = np.concatenate([[0], np.cumsum(grid)])
        if self.iterate is not None and self.rejected % RESTART_AFTER:
            # the last solve was rejected: continue its SQP iterations
            t_old, X_old, U_old = self.iterate
            X = np.stack([np.interp(t + 1, t_old, X_old[:, i]) for i in range(NX)], axis=1)
            X[:, IX_S] -= self.track.length * np.round((X[0, IX_S] - x0[IX_S]) / self.track.length)
            U = U_old[np.clip(np.searchsorted(t_old, t[:-1] + 1, side="right") - 1, 0, self.N - 1)]
        else:
            if replay is not None and replay.states[10, LINEAR_VEL_X_IDX] > cfg.GUESS_STOPPED_SPEED:
                st, Uf = replay.states[t], replay.commands
                s, n, mu = self.track.project_path(st[:, [POSE_X_IDX, POSE_Y_IDX]], st[:, POSE_THETA_IDX], x0[IX_S])
                accel = np.concatenate([x0[-1:], esc_accel(self.veh, Uf[t[1:] - 1, IU_ACCEL])])
                X = np.column_stack([s, n, mu, st[:, LINEAR_VEL_X_IDX], st[:, LINEAR_VEL_Y_IDX],
                                      st[:, ANGULAR_VEL_Z_IDX], st[:, STEERING_ANGLE_IDX], accel])
            else:
                Xf, Uf = self._launch_guess(x0, int(t[-1]))
                X = Xf[t]
            U = np.array([Uf[a:b].mean(axis=0) for a, b in zip(t[:-1], t[1:])])
        X[0] = x0
        return X, U

    def _solve(self, x0, replay, grid):
        X, U = self._initial_guess(x0, replay, grid)
        t = np.concatenate([[0], np.cumsum(grid)])
        # the certifier's margins (beyond BORDER_MARGIN, which already covers its geometric terms)
        growth = cfg.MARGIN_GROWTH * np.minimum(t * self.dt / cfg.MARGIN_GROWTH_TIME, 1.0)
        terminal = self._terminal_params(X[-1, IX_S], X[-1, IX_VX])
        for i in range(self.N + 1):
            duration = grid[i] * self.dt if i < self.N else self.dt
            self.solver.set(i, "p", np.concatenate([[duration, 1.0, growth[i]], terminal]))
            self.solver.set(i, "x", X[i])
            if i < self.N:
                self.solver.set(i, "u", U[i])
        self.solver.set(0, "lbx", x0)
        self.solver.set(0, "ubx", x0)
        status = self.solver.solve()
        X = np.array([self.solver.get(i, "x") for i in range(self.N + 1)])
        U = np.array([self.solver.get(i, "u") for i in range(self.N)])
        finite = bool(np.all(np.isfinite(X)) and np.all(np.isfinite(U)))
        self.iterate = (t, X, U) if finite else None
        return X, U, finite, status

    # ------------------------------------------------------------------- main
    def process_observation(self, controller_observation):
        t_step = time.perf_counter()
        state = np.asarray(controller_observation["car_state"], dtype=np.float64)
        self._ensure_track(np.asarray(controller_observation["waypoints"]))

        if self.delay_steps > 0:
            x_pred = self.plant.rollout(state, np.asarray(self.delay_buffer), n_sub=1)[-1].astype(np.float64)
        else:
            x_pred = state
        x0 = self._frenet_state(x_pred, esc_accel(self.veh, self.last_command[IU_ACCEL]))
        self.s_hint = float(x0[IX_S])

        # The replay measures the distance to the borders, not the side: it is only valid from inside the track.
        inside = bool(border_clearance(self.track, self.veh, x0[IX_S], x0[IX_N], x0[IX_MU])[0] > 0.0)

        # stored plan, replayed from the current prediction
        if self.plan is None and inside and np.hypot(x_pred[LINEAR_VEL_X_IDX], x_pred[LINEAR_VEL_Y_IDX]) < 0.05:
            self.plan = self._parked_plan(x_pred)
        stored, deviation = None, 0.0
        if self.plan is not None:
            if self.plan.active[0]:
                deviation = float(np.hypot(*(x_pred - self.plan.ref[0])[[POSE_X_IDX, POSE_Y_IDX]]))
            stored = self.certifier.replay(x_pred, self.last_command, self.plan, perturbed=False)
        stored_ok = inside and stored is not None and stored.safe and self._near_plan(x_pred)

        grid = self.grid
        X, U, finite, status = self._solve(x0, stored if stored_ok else None, grid)
        solve_time = float(self.solver.get_stats("time_tot"))

        new_plan = new = None
        if finite:
            new_plan = self._solver_plan(X, U, grid)
            new = self.certifier.replay(x_pred, self.last_command, new_plan, perturbed=bool(cfg.ROBUST_CHECK))

        if inside and new is not None and new.certified:
            source, replay, command = "solver", new, new.commands[0]
            self.plan = self._checked_plan(new_plan, new).shifted()
            self.rejected = 0
        else:
            self.rejected += 1
            if stored_ok:
                source, replay, command = "stored", stored, stored.commands[0]
                self.plan = self.plan.shifted()
            else:
                source, replay = "emergency", None
                self.stats["unsafe_stored"] += self.plan is not None
                self.plan = None
                command = np.array([self._raceline_steering(x0),
                                    self._braking_command(x0, cfg.EMERGENCY_BRAKE_FACTOR)])

        command = np.array(command, dtype=np.float64)
        self.last_command = command
        for _ in range(self.n_sub if self.delay_steps > 0 else 0):
            self.delay_buffer.append(command.copy())

        self.optimal_control_sequence = (replay.commands[: self.N].copy() if replay is not None
                                         else np.tile(command, (self.N, 1)))
        self.debug = {"x_pred": x_pred, "X": X, "U": U, "replay": replay, "new": new, "grid": grid}
        step_time = time.perf_counter() - t_step
        self.last_info = {
            "source": source, "inside": inside, "acados_status": int(status),
            "clearance": None if replay is None else round(replay.outline, 3),
            "deviation": round(deviation, 4), "plan_s": round(float(grid.sum() * self.dt), 2),
            "solve_ms": round(1e3 * solve_time, 1), "step_ms": round(1e3 * step_time, 1),
        }
        self._update_stats(source, deviation, solve_time, step_time)
        if self.render_utils is not None:
            trajectory = replay.states[1:] if replay is not None else self.plant.rollout(x_pred, command[None])
            self.render_utils.update_mpc(rollout_trajectory=None, optimal_trajectory=trajectory[None])

        self.angular_control, self.translational_control = float(command[0]), float(command[1])
        return self.angular_control, self.translational_control

    def _update_stats(self, source: str, deviation: float, solve_time: float, step_time: float) -> None:
        st = self.stats
        st[source] += 1
        st["steps"] += 1
        st["solve_time"] += solve_time
        st["step_time"] += step_time
        st["max_prediction_error"] = max(st["max_prediction_error"], deviation)
        if st["steps"] % STATS_PRINT_EVERY == 0:
            n = st["steps"]
            print(f"[SafeMPC] {n} steps: new plan {100 * st['solver'] / n:.1f}%, "
                  f"stored plan {100 * st['stored'] / n:.1f}%, emergency {100 * st['emergency'] / n:.1f}%, "
                  f"max deviation from plan {100 * st['max_prediction_error']:.2f} cm, "
                  f"mean acados {1000 * st['solve_time'] / n:.1f} ms, mean step {1000 * st['step_time'] / n:.1f} ms"
                  f" | last: {self.last_info}")
