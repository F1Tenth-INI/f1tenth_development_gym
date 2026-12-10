"""Headless closed-loop test of the safe MPC on the simulator step (with control delay).

Usage::

    JAX_PLATFORMS=cpu python -m Control_Toolkit_ASF.Controllers.MPCAcados.closed_loop_test --steps 1500

The simulated car can differ from the controller's model (``--mu``, ``--esc-brake``,
``--esc-accel``, ``--extra-delay``), the measured pose can be noisy (``--pose-noise``) and
the car can be pushed sideways (``--push``, ``--push-step``).  Border contact is measured on
the border polylines directly, independent of the certifier's distance field.
Exit code 1 if the car outline crosses a border.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import time
from collections import deque

import numpy as np

from utilities.Settings import Settings
from utilities.state_utilities import (
    POSE_THETA_COS_IDX,
    POSE_THETA_IDX,
    POSE_THETA_SIN_IDX,
    POSE_X_IDX,
    POSE_Y_IDX,
    create_car_state,
)

from .mpc_acados_planner import SafeMPCPlanner
from .plant import Plant, border_clearance, gym_to_frenet
from .track import load_waypoints


def outline_distance(track, veh, state, s) -> float:
    """Exact distance between car outline and the nearby border polylines (0 if they intersect)."""
    c, sn = np.cos(state[POSE_THETA_IDX]), np.sin(state[POSE_THETA_IDX])
    hl, hw = 0.5 * veh.length, 0.5 * veh.width
    idx = np.arange(track.n_points)
    ds = np.abs((track.s - s + 0.5 * track.length) % track.length - 0.5 * track.length)
    idx = idx[ds < 4.0]
    nxt = (idx + 1) % track.n_points
    best = np.inf
    for d in (track.d_left, -track.d_right):
        b = track.xy + d[:, None] * np.stack([-np.sin(track.tangent), np.cos(track.tangent)], axis=1)
        rel = b - state[[POSE_X_IDX, POSE_Y_IDX]]
        local = np.stack([c * rel[:, 0] + sn * rel[:, 1], -sn * rel[:, 0] + c * rel[:, 1]], axis=1)
        p, q = local[idx], local[nxt]
        pts = p[:, None] + np.linspace(0.0, 1.0, 101)[None, :, None] * (q - p)[:, None]  # about 1 mm apart
        out = np.maximum(np.abs(pts) - np.array([hl, hw]), 0.0)
        best = min(best, float(np.hypot(out[..., 0], out[..., 1]).min()))
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--start-index", type=int, default=0)
    ap.add_argument("--map", default=Settings.MAP_NAME)
    ap.add_argument("--mu", type=float, default=1.0, help="factor on the simulated friction")
    ap.add_argument("--esc-brake", type=float, default=1.0, help="factor on the simulated brake multiplier")
    ap.add_argument("--esc-accel", type=float, default=1.0, help="factor on the simulated accel multiplier")
    ap.add_argument("--extra-delay", type=int, default=0, help="additional simulator steps of control delay")
    ap.add_argument("--pose-noise", type=float, default=0.0, help="std of the measured x/y [m] (heading: 0.2 rad/m)")
    ap.add_argument("--push", type=float, default=0.0, help="sudden sideways displacement [m] at --push-step")
    ap.add_argument("--push-step", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    wps = load_waypoints(args.map)
    planner = SafeMPCPlanner()
    planner._ensure_track(wps)
    track = planner.track
    veh = copy.copy(planner.veh)
    veh.mu *= args.mu
    veh.brake_multiplier *= args.esc_brake
    veh.accel_multiplier *= args.esc_accel
    car = Plant(veh, Settings.TIMESTEP_SIM, planner.n_sub)

    i0 = args.start_index % track.n_points
    x0, y0 = track.xy[i0]
    state = create_car_state({"pose_x": x0, "pose_y": y0, "pose_theta": track.tangent[i0]}).astype(np.float64)
    sim_buffer = deque([np.zeros(2)] * (planner.delay_steps + args.extra_delay))

    s_hint, s_travel, prev_s = None, 0.0, None
    min_dist, n_out, laps, lap_start = np.inf, 0, [], 0
    step_ms, certified_unsafe, margins, sources = [], 0, [], []
    t_wall = time.time()
    for k in range(args.steps):
        measured = state.copy()
        if args.pose_noise > 0.0:
            measured[[POSE_X_IDX, POSE_Y_IDX]] += rng.normal(0.0, args.pose_noise, 2)
            measured[POSE_THETA_IDX] += rng.normal(0.0, 0.2 * args.pose_noise)
            measured[POSE_THETA_COS_IDX] = np.cos(measured[POSE_THETA_IDX])
            measured[POSE_THETA_SIN_IDX] = np.sin(measured[POSE_THETA_IDX])
        u = np.array(planner.process_observation({"car_state": measured, "waypoints": wps}))
        step_ms.append(planner.last_info["step_ms"])
        sources.append(planner.last_info["source"])
        replay = planner.debug["replay"]
        certified_unsafe += replay is None or not replay.safe
        if replay is not None:
            margins.append(replay.outline)
        for _ in range(planner.n_sub):
            sim_buffer.append(u)
            state = car.rollout(state, sim_buffer.popleft()[None], n_sub=1)[-1].astype(np.float64)
        if args.push and k == args.push_step:
            state[POSE_X_IDX] -= args.push * np.sin(state[POSE_THETA_IDX])
            state[POSE_Y_IDX] += args.push * np.cos(state[POSE_THETA_IDX])
        s, n, mu = gym_to_frenet(track, state, s_hint)
        s_hint = float(s[0])
        outside = float(border_clearance(track, planner.veh, s, n, mu)[0]) < -0.02
        dist = 0.0 if outside else outline_distance(track, planner.veh, state, s_hint)
        min_dist = min(min_dist, dist)
        n_out += dist <= 0.0
        if prev_s is not None:
            before = s_travel
            s_travel += (s_hint - prev_s + 0.5 * track.length) % track.length - 0.5 * track.length
            if int(s_travel // track.length) > int(before // track.length):
                laps.append(round((k - lap_start) * planner.dt, 2))
                lap_start = k
        prev_s = s_hint

    sim_time = args.steps * planner.dt
    st = planner.stats
    runs = max((len(list(g)) for q, g in itertools.groupby(sources) if q == "stored"), default=0)
    print("\n=== closed-loop summary ===")
    print(f"simulated {sim_time:.1f}s in {time.time() - t_wall:.1f}s wall, distance {s_travel:.1f} m "
          f"({s_travel / track.length:.2f} laps), mean speed {s_travel / sim_time:.2f} m/s, lap times {laps}")
    print(f"min distance car outline - border {min_dist:.3f} m, steps touching or outside: {n_out}")
    print(f"applied: new plan {st['solver']}, stored plan {st['stored']} (longest run {runs}), "
          f"emergency {st['emergency']}; steps without a safe checked plan: {certified_unsafe}; "
          f"max deviation from the plan {1000 * st['max_prediction_error']:.3f} mm")
    print(f"smallest checked clearance {min(margins, default=float('nan')):.4f} m; "
          f"acados {1000 * st['solve_time'] / st['steps']:.1f} ms, planner step mean {np.mean(step_ms):.1f} ms, "
          f"p99 {np.percentile(step_ms, 99):.1f} ms, max {np.max(step_ms):.1f} ms")
    return int(n_out > 0)


if __name__ == "__main__":
    raise SystemExit(main())
