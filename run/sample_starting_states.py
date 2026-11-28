"""Sample random starting states with the simulator's own randomization and save them as a scenario file (JSON).

The output is what Settings.SCENARIO_FILE / ScenarioScheduler read. Run from the repository root, e.g.:
    python run/sample_starting_states.py --n 10 --seed 0 --out utilities/maps/RCA1/start_states.json
"""
import argparse
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.getcwd())  # repo root

from utilities.Settings import Settings
from run.run_simulation import RacingSimulation
from utilities.state_utilities import POSE_X_IDX, POSE_Y_IDX, POSE_THETA_IDX


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=10, help="number of starting states")
    parser.add_argument("--seed", type=int, default=0, help="base seed (scenario i uses seed + i)")
    parser.add_argument("--out", default="start_states.json")
    parser.add_argument("--opponents", type=int, default=None,
                        help="number of opponents (default: Settings.NUMBER_OF_OPPONENTS)")
    args = parser.parse_args()
    if args.opponents is not None:
        Settings.NUMBER_OF_OPPONENTS = args.opponents

    sim = RacingSimulation()
    sim.init_drivers()  # needed: the randomization samples from drivers[0].waypoint_utils.waypoints

    scenarios = []
    for i in range(args.n):
        seed = args.seed + i
        random.seed(seed)      # positions use Python's `random`
        np.random.seed(seed)   # velocity factor uses np.random

        states = sim.get_initial_states()  # (n_agents, 10); calls get_starting_positions() internally
        vel_factor = float(np.random.uniform(-0.05, 0.05) + Settings.OPPONENTS_VEL_FACTOR)

        scenarios.append({
            "seed": seed,
            "poses": states[:, [POSE_X_IDX, POSE_Y_IDX, POSE_THETA_IDX]].tolist(),  # [x, y, yaw] per car
            "states": states.tolist(),                                               # full 10-dim states
            "opponent_vel_factor": vel_factor,
        })
        print(f"scenario {i} (seed {seed}): ego at {np.round(scenarios[-1]['poses'][0], 2).tolist()}")

    out = {
        "map": Settings.MAP_NAME,
        "number_of_opponents": Settings.NUMBER_OF_OPPONENTS,
        "scenarios": scenarios,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {len(scenarios)} starting states to {args.out}")


if __name__ == "__main__":
    main()