"""Crash / fault tracking for ego vs opponents (RaceJudge + event log).

CarSystem owns an ``IncidentTracker``, updates it each step into the controller
observation, and saves crash events at simulation end.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from utilities.RaceJudge import FAULT_OPPONENT, RaceJudge
from utilities.state_utilities import POSE_THETA_IDX, POSE_X_IDX, POSE_Y_IDX
from utilities.waypoint_utils import WP_X_IDX, WP_Y_IDX


def with_true_opponents(controller_obs: dict) -> dict:
    """Observation as RaceJudge expects it, built from the true poses of all opponents.

    Covers simulated opponents (``env_state["car_states"]``, also gives the true ego state) and
    virtual opponents (``virtual_opponent_poses``). Slots: simulated opponents first, then virtual.
    Waypoint indices are left out on purpose: waypoints are about as far apart as a car is long,
    too coarse to tell who is ahead at contact. RaceJudge then uses the gap along ego's heading.
    """
    ego = np.asarray(controller_obs.get("car_state", []), dtype=np.float64)
    poses = []
    states = (controller_obs.get("env_state") or {}).get("car_states")
    if states is not None and len(states) > 0:
        index = int(controller_obs.get("driver_index", 0))
        ego = np.asarray(states[index], dtype=np.float64)
        pose_idx = [POSE_X_IDX, POSE_Y_IDX, POSE_THETA_IDX]
        poses += [np.asarray(s, dtype=np.float64)[pose_idx] for i, s in enumerate(states) if i != index]
    virtual = np.asarray(controller_obs.get("virtual_opponent_poses", []), dtype=np.float64)
    if virtual.ndim == 2 and virtual.shape[1] >= 3:
        poses += list(virtual[:, :3])
    poses = np.asarray(poses, dtype=np.float64).reshape(-1, 3)

    slots = np.zeros((len(poses), 3))  # [present, forward, left] in ego's frame
    if len(poses):
        c, s = np.cos(ego[POSE_THETA_IDX]), np.sin(ego[POSE_THETA_IDX])
        dx, dy = poses[:, 0] - ego[POSE_X_IDX], poses[:, 1] - ego[POSE_Y_IDX]
        slots = np.column_stack([np.isfinite(poses).all(axis=1), c * dx + s * dy, -s * dx + c * dy])
    return {
        **controller_obs,
        "car_state": ego,
        "virtual_opponent_states": slots,
        "virtual_opponent_poses": poses,
        "virtual_opponent_waypoint_indices": [],
    }


def nearest_waypoint(controller_obs: dict, x: float, y: float) -> int | str:
    """Index of the raceline waypoint closest to (x, y), "" if unknown."""
    waypoints = np.asarray(controller_obs.get("waypoints", []), dtype=np.float64)
    if waypoints.ndim != 2 or len(waypoints) == 0 or not np.isfinite([x, y]).all():
        return ""
    return int(np.argmin(np.hypot(waypoints[:, WP_X_IDX] - x, waypoints[:, WP_Y_IDX] - y)))


class IncidentTracker:
    """Wraps RaceJudge and accumulates crash events for plotting/stats."""

    def __init__(self) -> None:
        self.race_judge = RaceJudge()
        self.crash_events: list[dict] = []
        self._episode_id = -1
        self._step = 0
        self.reset()

    def reset(self) -> None:
        self.race_judge.reset()
        self._crash_logged_this_episode = False
        self._episode_id += 1
        self._last_opponent_fault = "ego"
        self._last_opponent_fault_reason = "unknown"

    def update(self, controller_obs: dict, *, step: Optional[int] = None) -> dict[str, Any]:
        """Advance RaceJudge history; return fault fields for the observation."""
        if step is not None:
            self._step = int(step)
        self.race_judge.update(with_true_opponents(controller_obs), step=self._step)
        return {
            "opponent_crash_fault": self._last_opponent_fault,
            "opponent_crash_fault_reason": self._last_opponent_fault_reason,
        }

    def judge_opponent_collision(self, controller_obs: dict) -> dict:
        verdict = self.race_judge.judge_opponent_collision(with_true_opponents(controller_obs))
        self._last_opponent_fault = str(verdict.get("fault", "ego"))
        self._last_opponent_fault_reason = str(verdict.get("fault_reason", "unknown"))
        return verdict

    def opponent_crash_is_ego_fault(self, controller_obs: dict) -> bool:
        verdict = self.judge_opponent_collision(controller_obs)
        return verdict.get("fault") != FAULT_OPPONENT

    def maybe_record_crash(self, controller_obs: dict, termination: dict) -> Optional[dict]:
        if self._crash_logged_this_episode:
            return None
        kinds = []
        # virtual opponent, or a simulated one (the simulator reports which car was hit, -1 = none)
        opponent_collision = bool(termination.get("virtual_opponent_collision", False)) or (
            bool(termination.get("collision", False))
            and int(controller_obs.get("collision_car_index", -1)) >= 0
        )
        if opponent_collision:
            kinds.append("opponent")
        elif bool(termination.get("collision", False)):
            kinds.append("wall")
        if bool(termination.get("leave_track", False)):
            kinds.append("leave_track")
        if bool(termination.get("spinning", False)):
            kinds.append("spin")
        if not kinds:
            return None

        self._crash_logged_this_episode = True
        controller_obs = with_true_opponents(controller_obs)
        car_state = np.asarray(controller_obs.get("car_state", []), dtype=np.float64)
        env = controller_obs.get("env") or {}
        verdict = self.race_judge.judge_crash(controller_obs, kinds)
        if "opponent" in kinds:
            self._last_opponent_fault = str(verdict.get("fault", "ego"))
            self._last_opponent_fault_reason = str(verdict.get("fault_reason", "unknown"))

        slot = verdict.get("slot", "")
        opponent_x = float(verdict.get("opponent_x", float("nan")))
        opponent_y = float(verdict.get("opponent_y", float("nan")))
        opponent_theta = float(verdict.get("opponent_theta", float("nan")))
        if "opponent" in kinds and not np.isfinite(opponent_x):
            _slot, opponent_x, opponent_y, opponent_theta = self._closest_opponent_pose(
                controller_obs
            )
            if slot in ("", None):
                slot = _slot

        event = {
            "episode": int(self._episode_id),
            "time": float(env.get("time", controller_obs.get("time", 0.0)) or 0.0),
            "step": int(self._step),
            "slot": slot,
            "ego_x": float(car_state[POSE_X_IDX]) if car_state.size > POSE_X_IDX else float("nan"),
            "ego_y": float(car_state[POSE_Y_IDX]) if car_state.size > POSE_Y_IDX else float("nan"),
            "ego_theta": (
                float(car_state[POSE_THETA_IDX]) if car_state.size > POSE_THETA_IDX else float("nan")
            ),
            "opponent_x": opponent_x,
            "opponent_y": opponent_y,
            "opponent_theta": opponent_theta,
            "gap_m": verdict.get("gap_m", ""),
            "range_m": verdict.get("range_m", ""),
            "left_m": verdict.get("left_m", ""),
            "opponent_wp": nearest_waypoint(controller_obs, opponent_x, opponent_y),
            "event": "crash",
            "kind": "+".join(kinds),
            "fault": verdict.get("fault", "ego"),
            "fault_reason": verdict.get("fault_reason", "unknown"),
        }
        event["ego_wp"] = nearest_waypoint(controller_obs, event["ego_x"], event["ego_y"])
        self.crash_events.append(event)
        print(
            f"[IncidentTracker] crash kind={'+'.join(kinds)} "
            f"fault={verdict.get('fault')} reason={verdict.get('fault_reason')} "
            f"gap_m={verdict.get('gap_m')}"
        )
        return event

    @staticmethod
    def _closest_opponent_pose(controller_obs: dict) -> tuple[int | str, float, float, float]:
        poses = np.asarray(controller_obs.get("virtual_opponent_poses", []), dtype=np.float64)
        car_state = np.asarray(controller_obs.get("car_state", []), dtype=np.float64)
        if poses.ndim != 2 or poses.shape[0] == 0 or poses.shape[1] < 2 or car_state.size <= POSE_Y_IDX:
            return "", float("nan"), float("nan"), float("nan")
        ego_xy = car_state[[POSE_X_IDX, POSE_Y_IDX]]
        deltas = poses[:, :2] - ego_xy
        nearest = int(np.argmin(np.sum(deltas * deltas, axis=1)))
        theta = float(poses[nearest, 2]) if poses.shape[1] >= 3 else float("nan")
        return nearest, float(poses[nearest, 0]), float(poses[nearest, 1]), theta
