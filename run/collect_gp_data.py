"""Run the simulator and log every car's trajectory for training the GP opponent predictor (arXiv 2204.12533).

Writes one .npz per run to --out (format: utilities/trajectory_logger.py). Run from the repository root, e.g.:
    python run/collect_gp_data.py --opponent-controller pp --opponents 1 --total-minutes 30 --map RCA2 --vel-factor 0.5 0.8
"""
import argparse
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.getcwd())  # repository root

from utilities.Settings import Settings


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--opponent-controller", default=Settings.OPPONENTS_CONTROLLER, help="pp, ftg, mpc, rpgd-lite-jax, sac_agent")
    parser.add_argument("--ego-controller", default=Settings.CONTROLLER)
    parser.add_argument("--opponents", type=int, default=1, help="number of opponents (paper: 1; more opponents = more data, but other opponents' "
                        "influence is not in the features)")
    parser.add_argument("--map", default=Settings.MAP_NAME)
    parser.add_argument("--reverse", action="store_true", help="drive the track in reverse direction")
    parser.add_argument("--total-minutes", type=float, default=30.0, help="simulated time to collect")
    parser.add_argument("--episode-seconds", type=float, default=60.0, help="max simulated length of one episode")
    parser.add_argument("--vel-factor", type=float, nargs="+", default=None,
                   help="opponent speed factor: one value (fixed) or two values (uniform range per episode). "
                        "Only applies to controllers with a waypoint_velocity_factor (pure pursuit). "
                        "Default: Settings.OPPONENTS_VEL_FACTOR +- 0.05 per run, as in the simulator.")
    parser.add_argument("--opponent-lidar", choices=["auto", "on", "off"], default="auto",
                   help="simulate lidar for opponents (auto: on for every controller except pp)")
    parser.add_argument("--use-prediction", choices=["keep", "on", "off"], default="keep",
                   help="ego's opponent prediction (Settings.USE_PREDICTION); 'keep' leaves the setting as is")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=os.path.join("ExperimentRecordings", "gp_trajectories"))
    return parser.parse_args()


def configure_settings(args):
    Settings.MAP_NAME = args.map
    Settings.recalculate_paths()
    Settings.REVERSE_DIRECTION = args.reverse
    Settings.CONTROLLER = args.ego_controller
    Settings.OPPONENTS_CONTROLLER = args.opponent_controller
    Settings.NUMBER_OF_OPPONENTS = args.opponents
    if args.opponent_lidar == "auto":
        Settings.OPPONENTS_SIMULATE_LIDAR = args.opponent_controller != "pp"
    else:
        Settings.OPPONENTS_SIMULATE_LIDAR = args.opponent_lidar == "on"

    if args.use_prediction != "keep":
        Settings.USE_PREDICTION = args.use_prediction == "on"

    Settings.START_FROM_RANDOM_POSITION = True
    Settings.RESET_ON_DONE = True
    Settings.RESPAWN_ON_RESET = False

    Settings.RENDER_MODE = None
    Settings.SAVE_RECORDINGS = False
    Settings.SAVE_PLOTS = False
    Settings.MAX_SIM_FREQUENCY = None
    Settings.TRACK_METRICS = False
    Settings.STOP_AFTER_N_LAPS = None
    Settings.MAX_EPISODE_LENGTH = None
    Settings.EXPERIMENT_MAX_LENGTH = int(args.episode_seconds/Settings.TIMESTEP_SIM) + 1000
    Settings.NUMBER_OF_EXPERIMENTS = 1


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    configure_settings(args)

    from run.run_simulation import RacingSimulation
    from utilities.trajectory_logger import TrajectoryLogger
    from tqdm import trange

    sim = RacingSimulation()
    sim.prepare_simulation()

    vel_range = args.vel_factor
    logger = TrajectoryLogger(sim, extra_meta=dict(
        seed = args.seed,
        ego_controller = args.ego_controller,
        use_prediction = Settings.USE_PREDICTION,
        vel_factor_setting = vel_range,
        episode_seconds = args.episode_seconds,
    ))

    original_reset = sim.reset
    original_check_done = sim.check_done

    def reset_hook(*a, **kw):
        original_reset(*a, **kw)
        if vel_range:
            for opp in sim.drivers[1:]:
                if hasattr(opp.planner, "waypoint_velocity_factor"):
                    opp.planner.waypoint_velocity_factor = (
                        vel_range[0] if len(vel_range) == 1 else float(np.random.uniform(vel_range[0], vel_range[1]))
                    )
        logger.start_episode(sim)

    def check_done_hook():
        logger.log(sim)
        original_check_done()

    sim.reset = reset_hook
    sim.check_done = check_done_hook

    total_steps = int(args.total_minutes * 60.0 / Settings.TIMESTEP_CONTROL)
    episode_steps = int(args.episode_seconds/Settings.TIMESTEP_CONTROL)

    print(f"Collecting {args.total_minutes:.1f} min on {args.map}{' (reverse)' if args.reverse else ''}: "
        f"ego={args.ego_controller}, {args.opponents} x {args.opponent_controller}, "
        f"opponent lidar={Settings.OPPONENTS_SIMULATE_LIDAR}")
    wall_start = time.time()
    path = None
    try:
        sim.reset()
        for _ in trange(total_steps):
            sim.simulation_step()
            if logger.step >= episode_steps:     # episode time limit (crashes reset automatically)
                sim.reset()
    except KeyboardInterrupt:
        print("Interrupted - saving what was collected so far.")
    finally:
        if len(logger) > 0:
            path = logger.save(args.out)
            print(f"Saved {len(logger)} steps in {logger.episode + 1} episodes to {path} "
                  f"({time.time() - wall_start:.0f} s wall time)")
        try:
            sim.on_simulation_end(collision=False)
        except Exception as e:  # cleanup only
            print(f"on_simulation_end failed: {e}")
    return path


if __name__ == "__main__":
    main()