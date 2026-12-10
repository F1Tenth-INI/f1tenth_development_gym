"""Safety check of a plan: replay on the simulator dynamics down to exact standstill.

A *plan* is a reference trajectory with feed-forward commands and feedback gains, one
entry per control period (mode ``PLAN``), continued by the tube controller (``TUBE``,
``tube.py``), braking along the raceline (``BRAKE``) and the standstill policy (``STOP``).
The replay calls the same 10 ms step as the simulator (including its clips, ESC scales and
standstill hold) and checks the car outline against the x/y border polylines after every step.

Why the nominal check implies "never touches the border" (given a start inside the track
and a car that follows the replayed model):

* ``clearance`` is a lower bound of the distance to the border polylines (distance field
  minus its sampling and interpolation error);
* distance is 1-Lipschitz, so a distance of more than ``spacing / 2 + travel / 2`` at all
  outline points covers the outline between the points and, with linear motion, the time
  between two steps;
* the final state is exactly at rest, which the standstill hold makes invariant.

The perturbed replays (friction, ESC, delay, initial state) are samples of an error set.
They are evidence of robustness, not a robust invariance proof.
"""

from __future__ import annotations

import hashlib
import os
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial import cKDTree

from sim.f110_sim.envs.dynamic_model_pacejka_jax import car_dynamics_with_standstill_hold
from utilities.Settings import Settings
from utilities.state_utilities import (
    ANGULAR_VEL_Z_IDX as R_,
    LINEAR_VEL_X_IDX as VX,
    LINEAR_VEL_Y_IDX as VY,
    POSE_THETA_COS_IDX as COS,
    POSE_THETA_IDX as PSI,
    POSE_THETA_SIN_IDX as SIN,
    POSE_X_IDX as X_,
    POSE_Y_IDX as Y_,
    STEERING_ANGLE_IDX as DELTA,
)

from . import config as cfg
from .tube import Tube

CPU = jax.devices("cpu")[0]  # small sequential rollouts are much faster on the CPU
BORDER_SAMPLE = 0.004        # [m] spacing of the border samples behind the distance field
FIELD_RANGE = 0.6            # [m] distances are saturated here (more than FAR + car radius + travel)
MAX_FIELD_NODES = 2.0e7
FAR = 0.15                   # [m] above every margin: no need to check the outline points


PLAN, TUBE, BRAKE, STOP = range(4)  # policy of a control period


class Plan(NamedTuple):
    """``CERT_STEPS`` control periods. ``ref``, ``tangent``, ``u``, ``K`` are only used where ``mode == PLAN``."""
    ref: np.ndarray      # (M, 10) gym states
    tangent: np.ndarray  # (M,) raceline heading at the reference
    u: np.ndarray        # (M, 2) raw feed-forward commands
    K: np.ndarray        # (M, 5) lateral feedback gains
    mode: np.ndarray     # (M,) PLAN, TUBE, BRAKE or STOP

    @property
    def active(self) -> np.ndarray:
        return self.mode == PLAN

    def shifted(self) -> "Plan":
        return Plan(*(np.concatenate([a[1:], a[-1:]]) for a in self))


class Replay(NamedTuple):
    states: np.ndarray    # (M + 1, 10) nominal states at the control periods
    tube: np.ndarray      # (M + 1,) V / alpha of the nominal states (> 1 or NaN: outside the tube's level)
    in_band: np.ndarray   # (M + 1,) speed inside the tube's band
    commands: np.ndarray  # (M, 2) raw commands of the nominal replay
    nominal: float        # smallest (clearance - required clearance), nominal, all margins
    outline: float        # same without the robustness margins (outline must not touch the border)
    stops: bool           # nominal replay ends exactly at rest
    perturbed: np.ndarray       # outline value of every perturbed replay (empty if not replayed)
    perturbed_stops: np.ndarray

    @property
    def safe(self) -> bool:
        """The nominal replay stops without touching the border."""
        return self.stops and self.outline > 0.0

    @property
    def certified(self) -> bool:
        """Accepted as a new plan: nominal replay with all margins, and all perturbed replays."""
        ok = self.safe and self.nominal > 0.0
        if cfg.ROBUST_CHECK:
            ok = ok and len(self.perturbed) > 0 and bool(np.all(self.perturbed_stops & (self.perturbed > 0.0)))
        return ok


class BorderField:
    """Lower bound of the distance to the border polylines, on a grid."""

    def __init__(self, track):
        borders = [track.xy + d[:, None] * np.stack([-np.sin(track.tangent), np.cos(track.tangent)], axis=1)
                   for d in (track.d_left, -track.d_right)]
        samples = []
        for b in borders:
            for p, q in zip(b, np.roll(b, -1, axis=0)):
                n = max(2, int(np.ceil(np.linalg.norm(q - p) / BORDER_SAMPLE)) + 1)
                samples.append(p + np.linspace(0.0, 1.0, n)[:, None] * (q - p))
        samples = np.concatenate(samples)
        self.origin = samples.min(axis=0) - 0.5
        extent = samples.max(axis=0) + 0.5 - self.origin
        self.res = max(cfg.CERT_GRID_RESOLUTION, float(np.sqrt(np.prod(extent) / MAX_FIELD_NODES)))
        self.shape = tuple((np.ceil(extent / self.res).astype(int) + 2))
        key = hashlib.sha1(repr((track.fingerprint, self.res, self.shape, BORDER_SAMPLE, FIELD_RANGE)).encode()
                           + samples.tobytes()).hexdigest()[:12]
        path = os.path.join(cfg.CODEGEN_DIR, f"border_field_{key}.npy")
        if os.path.isfile(path):
            self.d = np.load(path)
        else:
            self.d = self._distances(samples)
            os.makedirs(cfg.CODEGEN_DIR, exist_ok=True)
            tmp = f"{path}.{os.getpid()}.tmp"
            with open(tmp, "wb") as f:
                np.save(f, self.d)
            os.replace(tmp, path)  # atomic: parallel runs never read a partial file
        # bilinear interpolation of a 1-Lipschitz function + sampled border + float32
        self.error = self.res / np.sqrt(2.0) + 0.5 * BORDER_SAMPLE + 1.0e-4

    def _distances(self, samples: np.ndarray) -> np.ndarray:
        """Saturated distance of all nodes; blocks of nodes that are entirely out of range are skipped.

        Single-threaded on purpose: ``cKDTree.query(workers > 1)`` crashed in parallel runs (SciPy 1.15.3).
        """
        tree, block = cKDTree(samples), 16
        d = np.full(self.shape, FIELD_RANGE, dtype=np.float32)
        half_diagonal = 0.5 * np.sqrt(2.0) * block * self.res
        starts = np.stack(np.meshgrid(*(np.arange(0, n, block) for n in self.shape), indexing="ij"), -1).reshape(-1, 2)
        centres = self.origin + self.res * (starts + 0.5 * block)
        near = tree.query(centres, distance_upper_bound=FIELD_RANGE + half_diagonal)[0] < np.inf
        for i0, j0 in starts[near]:
            i, j = np.arange(i0, min(i0 + block, self.shape[0])), np.arange(j0, min(j0 + block, self.shape[1]))
            nodes = self.origin + self.res * np.stack(np.meshgrid(i, j, indexing="ij"), axis=-1)
            dist = tree.query(nodes.reshape(-1, 2), distance_upper_bound=FIELD_RANGE)[0]
            d[i0:i0 + block, j0:j0 + block] = np.minimum(dist, FIELD_RANGE).reshape(len(i), len(j))
        return d

    def __call__(self, xy: np.ndarray) -> np.ndarray:
        """Lower bound of the distance for points ``(..., 2)``; negative infinity outside the grid or for NaN."""
        q = (np.asarray(xy, dtype=np.float64) - self.origin) / self.res
        inside = np.all((q >= 0.0) & (q < np.array(self.shape) - 1.0), axis=-1)  # False for NaN
        q = np.where(inside[..., None], q, 0.0)
        i = q.astype(np.int64)
        a, b = np.moveaxis(q - i, -1, 0)
        i, j = np.moveaxis(i, -1, 0)
        d = ((1 - a) * (1 - b) * self.d[i, j] + a * (1 - b) * self.d[i + 1, j]
             + (1 - a) * b * self.d[i, j + 1] + a * b * self.d[i + 1, j + 1])
        return np.where(inside, d - self.error, -np.inf)


def outline_points(length: float, width: float, n: int) -> tuple[np.ndarray, float]:
    """About ``n`` points on the car outline (corners included) and their largest spacing."""
    spacing = 2.0 * (length + width) / n
    nx, ny = int(np.ceil(length / spacing)), int(np.ceil(width / spacing))
    xs, ys = np.linspace(-length / 2, length / 2, nx + 1), np.linspace(-width / 2, width / 2, ny + 1)
    pts = [(x, s * width / 2) for x in xs for s in (-1, 1)] + [(s * length / 2, y) for y in ys[1:-1] for s in (-1, 1)]
    return np.array(pts), max(length / nx, width / ny)


def _wrap(a):
    return jnp.arctan2(jnp.sin(a), jnp.cos(a))


def _policy(state, j, ref, tangent, u_ff, K, mode, p, tube):
    """Command of one control period, the new arc index of the tube reference and the tube level
    ``V / alpha`` and speed-band membership of ``state``.

    ``PLAN``: plan tracking (lateral LQR + speed feedback); ``TUBE``: tube controller;
    ``BRAKE``: tube steering, braking with ``TUBE_BRAKE_FACTOR`` of the grip left by cornering;
    ``STOP`` (and ``BRAKE`` below ``TUBE_STOP_SPEED``): standstill policy.
    """
    dx, dy = state[X_] - ref[X_], state[Y_] - ref[Y_]
    e_s = dx * jnp.cos(tangent) + dy * jnp.sin(tangent)
    e = jnp.array([-dx * jnp.sin(tangent) + dy * jnp.cos(tangent), _wrap(state[PSI] - ref[PSI]),
                   state[VY] - ref[VY], state[R_] - ref[R_], state[DELTA] - ref[DELTA]])
    steer = jnp.clip(u_ff[0] - K @ e, p["steer_lo"], p["steer_hi"])
    a_fb = jnp.clip(3.0 * (ref[VX] - state[VX]) - 1.0 * e_s, -0.4, 0.4)
    accel = u_ff[1] + a_fb / jnp.where(u_ff[1] < 0.0, p["brake"], p["accel"])
    accel = jnp.maximum(accel, -8.0 * jnp.maximum(state[VX], 0.0) / p["brake"])  # never brakes into reverse
    track_plan = jnp.array([steer, accel])
    follow, braking, j_new, level, band = Tube.evaluate(tube, state, j, p["tube_brake"])
    stop = jnp.array([state[DELTA] / p["steer"],
                      -cfg.STANDSTILL_GAIN * state[VX] / jnp.where(state[VX] > 0.0, p["brake"], p["accel"])])
    mode = jnp.where((mode == BRAKE) & (state[VX] < p["stop_speed"]), STOP, mode)
    cmd = jnp.select([mode == PLAN, mode == TUBE, mode == BRAKE], [track_plan, follow, braking], stop)
    return cmd.astype(jnp.float32), j_new, level, band


def make_step(ode_model: str, dt_sim: float):
    """The simulator's 10 ms step (``RaceCar.update_pose``)."""
    limit = Settings.GLOBAL_SPEED_LIMIT

    def step(state, command, params):
        nxt = car_dynamics_with_standstill_hold(state, command, params, dt_sim, ode_model=ode_model)
        return nxt if limit is None else nxt.at[VX].set(jnp.clip(nxt[VX], -float(limit), float(limit)))

    return step


class Certifier:
    def __init__(self, veh, track, dt_sim: float, n_sub: int, tube: Tube):
        self.veh, self.n_sub, self.dt_sim, self.M = veh, n_sub, dt_sim, cfg.CERT_STEPS
        self.tube = tube
        self._arc_xy = tube.arcs.p[:-1]
        self.field = BorderField(track)
        self.points, self.spacing = outline_points(veh.length, veh.width, cfg.CERT_FOOTPRINT_POINTS)
        self.radius = float(np.hypot(veh.length, veh.width) / 2)
        t = dt_sim * np.arange(1, self.M * n_sub + 1)
        self.margin = cfg.LOCALIZATION_MARGIN + cfg.MARGIN_GROWTH * np.minimum(t / cfg.MARGIN_GROWTH_TIME, 1.0)
        self.policy_params = {k: jnp.float32(v) for k, v in dict(
            steer_lo=veh.s_min / veh.steering_multiplier, steer_hi=veh.s_max / veh.steering_multiplier,
            brake=veh.brake_multiplier, accel=veh.accel_multiplier, steer=veh.steering_multiplier,
            tube_brake=cfg.TUBE_BRAKE_FACTOR, stop_speed=cfg.TUBE_STOP_SPEED).items()}
        self._build_scenarios()
        step = make_step(Settings.ODE_MODEL_OF_CAR_DYNAMICS, dt_sim)
        p = self.policy_params

        tube_data = tube.data

        def rollout(state0, j0, u_prev, params, lag, plan):
            def period(carry, inp):
                state, u_old, j = carry
                u, j, level, band = _policy(state, j, *inp, p, tube_data)

                def sub(s, i):
                    s = step(s, jnp.where(i < lag, u_old, u), params)
                    return s, s

                end, subs = jax.lax.scan(sub, state, jnp.arange(n_sub))
                return (end, u, j), (subs, u, level, band)

            _, (states, commands, level, band) = jax.lax.scan(period, (state0, u_prev, j0), plan)
            return states, commands, level, band

        self._rollout = jax.jit(jax.vmap(rollout, in_axes=(0, None, None, 0, 0, None)))

    def _build_scenarios(self) -> None:
        """Row 0 is nominal. Columns: mu, brake, accel factors, extra delay, lateral, heading, speed error."""
        m, e, lag = cfg.ROBUST_MU, cfg.ROBUST_ESC, cfg.ROBUST_DELAY_STEPS
        n, h, v = cfg.ROBUST_LATERAL, np.deg2rad(cfg.ROBUST_HEADING_DEG), cfg.ROBUST_SPEED
        rows = [(1, 1, 1, 0, 0, 0, 0)]
        if cfg.ROBUST_CHECK:
            rows += [(1 - m, 1, 1, 0, 0, 0, 0), (1 + m, 1, 1, 0, 0, 0, 0), (1, 1 - e, 1 + e, 0, 0, 0, 0),
                     (1, 1 + e, 1 - e, 0, 0, 0, 0), (1, 1, 1, lag, 0, 0, 0)]
            rows += [(1 - m, 1 - e, 1 + e, lag, s * n, s * h, v) for s in (-1, 1)]  # errors add up
        self.scenarios = np.array(rows, dtype=np.float64)
        params = np.tile(self.veh.to_np_array(), (len(rows), 1))
        params[:, 0] *= self.scenarios[:, 0]
        params[:, 29] *= self.scenarios[:, 1]
        params[:, 30] *= self.scenarios[:, 2]
        with jax.default_device(CPU):
            self._params = jnp.asarray(params, dtype=jnp.float32)
            self._lag = jnp.asarray(self.scenarios[:, 3], dtype=jnp.int32)

    def clearance(self, states: np.ndarray) -> np.ndarray:
        """Lower bound of ``min over outline (distance) - spacing / 2 - travel in one step / 2``, states ``(..., 10)``.

        Away from the border (``FAR``) the distance of the car centre is enough.
        """
        s = np.asarray(states, dtype=np.float64)
        travel = (np.hypot(s[..., VX], s[..., VY]) + np.abs(s[..., R_]) * self.radius) * self.dt_sim
        out = self.field(s[..., [X_, Y_]]) - self.radius - 0.5 * travel
        near = ~(out > FAR)  # includes NaN
        out[near] = self._outline_clearance(s[near]) - 0.5 * travel[near]
        return out

    def _outline_clearance(self, s: np.ndarray) -> np.ndarray:
        c, sn = np.cos(s[..., PSI, None]), np.sin(s[..., PSI, None])
        px, py = self.points[:, 0], self.points[:, 1]
        xy = np.stack([s[..., X_, None] + c * px - sn * py, s[..., Y_, None] + sn * px + c * py], axis=-1)
        return self.field(xy).min(axis=-1) - 0.5 * self.spacing

    @staticmethod
    def _inputs(plan: Plan):
        return (*(jnp.asarray(a, jnp.float32) for a in plan[:4]), jnp.asarray(plan.mode, jnp.int32))

    def arc_index(self, state: np.ndarray) -> int:
        """Arc of the tube reference nearest to the car (start of the projection search)."""
        d = np.sum((self._arc_xy - np.asarray(state)[[X_, Y_]]) ** 2, axis=1)
        return int(max(np.argmin(d) - 1, 0))

    def replay(self, state: np.ndarray, u_prev: np.ndarray, plan: Plan, perturbed: bool) -> Replay:
        sc = self.scenarios if perturbed else self.scenarios[:1]
        starts = np.tile(np.asarray(state, dtype=np.float64), (len(sc), 1))
        psi = starts[:, PSI].copy()
        starts[:, X_] -= sc[:, 4] * np.sin(psi)
        starts[:, Y_] += sc[:, 4] * np.cos(psi)
        starts[:, PSI] = psi + sc[:, 5]
        starts[1:, COS], starts[1:, SIN] = np.cos(starts[1:, PSI]), np.sin(starts[1:, PSI])
        if starts[0, VX] > 0.5:
            starts[:, VX] += sc[:, 6]
        with jax.default_device(CPU):
            subs, commands, level, band = self._rollout(
                jnp.asarray(starts, jnp.float32), jnp.int32(self.arc_index(state)), jnp.asarray(u_prev, jnp.float32),
                self._params[:len(sc)], self._lag[:len(sc)], self._inputs(plan))
        subs, commands, level, band = np.asarray(subs), np.asarray(commands), np.asarray(level), np.asarray(band)
        flat = subs.reshape(len(sc), -1, subs.shape[-1])
        clear = self.clearance(np.concatenate([starts[:, None], flat], axis=1))
        rest = np.all(flat[:, -1][:, [VX, VY, R_]] == 0.0, axis=1)
        nominal = float(np.min(clear[0, 1:] - self.margin))
        return Replay(
            states=np.vstack([starts[:1], subs[0, :, -1]]).astype(np.float64),
            tube=np.append(level[0], np.nan), in_band=np.append(band[0], False),
            commands=commands[0].astype(np.float64),
            nominal=nominal, outline=float(clear[0].min()),
            stops=bool(rest[0]), perturbed=clear[1:].min(axis=1), perturbed_stops=rest[1:])
