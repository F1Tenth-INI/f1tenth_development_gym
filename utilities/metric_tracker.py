"""Track the ego's lap times, collisions, other failures and overtakes during an experiment."""

from __future__ import annotations
from utilities.Settings import Settings
from utilities.state_utilities import POSE_THETA_IDX, POSE_X_IDX, POSE_Y_IDX
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from run.run_simulation import RacingSimulation
    from utilities.car_system import CarSystem
import numpy as np
from utilities.car_files.vehicle_parameters import VehicleParameters
EGO_LENGTH = float(VehicleParameters(Settings.CONTROLLER_CAR_PARAMETER_FILE).length)
OPPONENT_LENGTH = Settings.VIRTUAL_OPPONENT_SIZE[1]
CLEARANCE = (EGO_LENGTH + OPPONENT_LENGTH)/2


def _distance_and_clearance(sim: RacingSimulation, i: int):
    """Distance ego <-> opponent i [m] and ego's offset along the opponent's heading [m] (> 0: ego ahead)."""
    ego_state, opp_state = sim.world_sim.agents[0].state, sim.world_sim.agents[i + 1].state
    difference_vector = np.asarray(ego_state[[POSE_X_IDX, POSE_Y_IDX]]) - np.asarray(opp_state[[POSE_X_IDX, POSE_Y_IDX]])
    opp_theta = opp_state[POSE_THETA_IDX]
    distance = np.sqrt(np.dot(difference_vector, difference_vector))
    clearance = np.cos(opp_theta)*difference_vector[0] + np.sin(opp_theta)*difference_vector[1]
    return distance, clearance


class OvertakeTracker:

    def __init__(self, sim: RacingSimulation):
        self.overtaking_in_progress = []
        self.nr_overtakings = 0

        for i in range(len(sim.drivers) - 1):
            distance, clearance = _distance_and_clearance(sim, i)
            is_ahead = clearance > 0
            self.overtaking_in_progress.append(bool(not is_ahead and distance < 10*CLEARANCE))

    def update(self, sim):
        for i in range(len(sim.drivers) - 1):
            distance, clearance = _distance_and_clearance(sim, i)
            is_ahead = clearance > 0

            if not is_ahead:
                self.overtaking_in_progress[i] = bool(distance < 10*CLEARANCE)
            else:
                if self.overtaking_in_progress[i] and clearance >= CLEARANCE:
                    #Ego has succesfully overtaken opponent.
                    self.nr_overtakings += 1
                    self.overtaking_in_progress[i] = False

    def reset(self):
        self.overtaking_in_progress = [False] * len(self.overtaking_in_progress)

class MetricTracker:

    def __init__(self, overtake_tracker: OvertakeTracker):
        self.overtake_tracker = overtake_tracker
        self.lap_times = []
        self.completed_laps = 0
        self.car_collisions = 0
        self.wall_collisions = 0
        self.other_resets = 0
        self.last_outcome = None

    def update(self, sim: RacingSimulation):
        ego: CarSystem = sim.drivers[0]
        ego_observations = ego.driver_observation

        if ego._lap_finished:
            self.lap_times.append(float(ego._last_lap_time))
            self.completed_laps += 1

        if ego_observations["done"]:
            term = ego_observations["episode_termination"]
            if sim.world_sim.collision_idx[0] > 0:
                self.car_collisions += 1
                self.last_outcome = "car_collision"
            elif sim.world_sim.agents[0].in_collision:
                self.wall_collisions += 1
                self.last_outcome = "wall_collision"
            else:
                self.other_resets += 1
                if term.get("leave_track"):
                    self.last_outcome = "leave_track"
                elif term.get("spinning"):
                    self.last_outcome = "spinning"
                elif term.get("stuck"):
                    self.last_outcome = "stuck"
                elif term.get("terminated") or term.get("episode_length_reached"):
                    self.last_outcome = "timeout"
                else:
                    self.last_outcome = "other"
            self.lap_times.append(np.nan)
            self.overtake_tracker.reset()
            return

        self.overtake_tracker.update(sim)

    def summary(self):
        print(f"Metric Summary: \n - Lap times: {self.lap_times} \n - Average Lap Time: {np.nanmean(self.lap_times)} \n - Number of overtakings: {self.overtake_tracker.nr_overtakings}\n - Completed Laps: {self.completed_laps} \n - Car Collisions: {self.car_collisions} \n - Wall Collisions: {self.wall_collisions} \n - Other resets: {self.other_resets}")
