"""Log the true state of every car once per control step, as training data for opponent predictors.

Call start_episode(sim) at the end of reset(), log(sim) after on_step_end() and before check_done(),
and save(folder) at the end of the run (see run/collect_gp_data.py).
"""

import os
import json
from datetime import datetime
import numpy as np
from utilities.Settings import Settings
from utilities.state_utilities import STATE_VARIABLES


class TrajectoryLogger:

    def __init__(self, sim, extra_meta=None):
        self.episode = -1
        self.step = 0                   # control step in the current episode

        self._episode = []
        self._step = []
        self._t = []
        self._states = []               # Shape: (n_agents, n_state) each
        self._controls = []             # Shape: (n_agents, 2)
        self._collision = []            # Shape: (n_agents, )
        self._collision_idx = []        # Shape: (n_agents, )
        self._done = []
        self.episode_info = []          # One dict per episode (start states, opponent speed, etc)

        self.meta = dict(
            created=f"{datetime.now():%Y-%m-%d %H:%M:%S}",
            map=Settings.MAP_NAME,
            reverse_direction=bool(Settings.REVERSE_DIRECTION),
            agent_controllers=[d.controller_name for d in sim.drivers],
            dt=float(Settings.TIMESTEP_CONTROL),
            control_delay=float(Settings.CONTROL_DELAY),
            noise_level_car_state=list(map(float, Settings.NOISE_LEVEL_CAR_STATE)),
            opponents_simulate_lidar=bool(Settings.OPPONENTS_SIMULATE_LIDAR),
            state_variables=[str(v) for v in STATE_VARIABLES],
        )

        if extra_meta:
            self.meta.update(extra_meta)

    def start_episode(self, sim):
        self.episode += 1
        self.step = 0
        opp_factors = [getattr(d.planner, "waypoint_velocity_factor", None) for d in sim.drivers[1:]]
        self.episode_info.append(dict(
            episode=self.episode,
            start_states=np.stack([a.state.copy() for a in sim.world_sim.agents]).tolist(),
            # key name is read by run/evaluate_opponent_predictors.py (exact pure-pursuit predictor)
            opponent_vel_factors=[None if f is None else float(f) for f in opp_factors],
        ))

    def log(self, sim):
        if self.episode < 0:            # no reset seen yet
            return
        self._episode.append(self.episode)
        self._step.append(self.step)
        self._t.append(float(sim.sim_time))
        self._states.append(np.stack([a.state.astype(np.float64, copy=True) for a in sim.world_sim.agents]))
        self._controls.append(np.asarray(sim.env_state["controls"], dtype=np.float64))
        self._collision.append(np.asarray(sim.sim_obs["collisions"], dtype=bool))
        self._collision_idx.append(np.asarray(sim.world_sim.collision_idx, dtype=np.int32))
        self._done.append(bool(sim.drivers[0].driver_observation["done"]))
        self.step += 1

    def __len__(self):
        return len(self._t)

    def save(self, folder):
        os.makedirs(folder, exist_ok=True)
        opponents = sorted(set(self.meta["agent_controllers"][1:])) or ["none"]
        tag = f"{self.meta['map']}_{'-'.join(opponents)}"

        path = os.path.join(folder, f"traj_{tag}_{datetime.now():%Y-%m-%d_%H-%M-%S}.npz")
        np.savez_compressed(
            path,
            meta=json.dumps(self.meta),
            episode_info=json.dumps(self.episode_info),
            episode=np.asarray(self._episode, dtype=np.int32),
            step=np.asarray(self._step, dtype=np.int32),
            t=np.asarray(self._t, dtype=np.float64),
            states=np.asarray(self._states, dtype=np.float64),              # Shape: (T, n_agents, n_state)
            controls=np.asarray(self._controls, dtype=np.float64),          # Shape: (T, n_agents, 2)
            collision=np.asarray(self._collision, dtype=bool),              # Shape: (T, n_agents)
            collision_idx=np.asarray(self._collision_idx, dtype=np.int32),  # Shape: (T, n_agents)
            done=np.asarray(self._done, dtype=bool),                        # Shape: (T,)
        )
        return path