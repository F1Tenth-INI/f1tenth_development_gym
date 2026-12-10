"""Run scripts/benchmark/bench_run.py with the setup of the MPCC tests.

usage (from the gym root): python scripts/mpcc_safety/bench.py <noise> [SETTING=value ...] -- <bench_run args>

- car parameters: yokomo1_sysid_car_parameters.yml for the simulated car and the controller
- observation noise: <noise> (uniform) on every state
- start: first raceline waypoint, facing along the raceline (the random start can land outside the track)
- RECORD=<file.npz> (environment): record the true (noise-free) and observed car state and the commanded inputs every control step
Nothing that reads the map name is imported before bench_run has set it (waypoints would be the default map's).
"""
import os, sys
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), "scripts", "benchmark"))
i = sys.argv.index("--")
noise = float(sys.argv[1]); overrides = sys.argv[2:i]; sys.argv = ["bench_run.py"] + sys.argv[i + 1:]
from utilities.Settings import Settings
Settings.ENV_CAR_PARAMETER_FILE = Settings.CONTROLLER_CAR_PARAMETER_FILE = "yokomo1_sysid_car_parameters.yml"
Settings.NOISE_LEVEL_CAR_STATE = [noise] * len(Settings.NOISE_LEVEL_CAR_STATE)
for a in overrides:
    k, v = a.split("=", 1); setattr(Settings, k, eval(v))
import bench_run

_orig_cfg = bench_run.configure_settings


def _cfg(args):
    St = _orig_cfg(args)
    import numpy as np
    raw = np.genfromtxt(f"utilities/maps/{args.map}/{args.map}_wp.csv", delimiter=",", skip_header=1)
    x0, y0, x1, y1 = raw[0, 1], raw[0, 2], raw[1, 1], raw[1, 2]
    St.START_FROM_RANDOM_POSITION = False
    St.STARTING_POSITION = [[float(x0), float(y0), float(np.arctan2(y1 - y0, x1 - x0))]]
    if os.environ.get("RECORD"):
        from utilities import car_system as _cs
        _po = _cs.CarSystem.process_observation
        rec = {"t": [], "state": [], "obs": [], "u": []}

        def _rec(self, obs):
            out = _po(self, obs)
            rec["t"].append(float(self.time)); rec["obs"].append(np.asarray(obs["car_state"], dtype=np.float64))
            rec["state"].append(np.asarray(getattr(self, "car_state_noiseless", obs["car_state"]), dtype=np.float64))
            rec["u"].append([float(self.angular_control_calculated), float(self.translational_control_calculated)])
            if len(rec["t"]) % 25 == 0:
                np.savez(os.environ["RECORD"], **{k: np.asarray(v) for k, v in rec.items()})
            return out
        _cs.CarSystem.process_observation = _rec
    return St


bench_run.configure_settings = _cfg
sys.exit(bench_run.main())
