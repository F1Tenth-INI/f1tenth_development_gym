"""Count how often run.py would have ended the episode for leaving the track (bench_run turns that off).

usage (from the gym root): python scripts/mpcc_safety/leave_track.py <map> <recording.npz> [...]

run.py's rule (utilities/episode_termination.py): the observed car centre's lateral offset d (projection
onto the raceline polyline) more than LEAVE_TRACK_SLACK past d_left / d_right of next_waypoints[0]
(IGNORE_STEPS past the nearest waypoint, local search -3..+5). Reports the steps in violation and the
number of separate events (entries into violation), per recording.
"""
import os, sys, json
sys.path.insert(0, os.getcwd())
import numpy as np
from utilities.Settings import Settings
Settings.MAP_NAME = sys.argv[1]; Settings.recalculate_paths()
from utilities.waypoint_utils import (WaypointUtils, get_nearest_waypoint, WP_X_IDX, WP_Y_IDX,
                                      WP_D_LEFT_IDX, WP_D_RIGHT_IDX)
from utilities.state_utilities import POSE_X_IDX, POSE_Y_IDX

wu = WaypointUtils()
W = wu.waypoints
xy = W[:, [WP_X_IDX, WP_Y_IDX]]
p0, v = xy[:-1], xy[1:] - xy[:-1]
slack = float(Settings.LEAVE_TRACK_SLACK)
for path in sys.argv[2:]:
    S = np.load(path)["obs"]
    jumps = np.r_[False, np.hypot(np.diff(S[:, POSE_X_IDX]), np.diff(S[:, POSE_Y_IDX])) > 1.0]
    viol, near = np.zeros(len(S), bool), None
    for k, st in enumerate(S):
        if jumps[k]:
            near = None
        near, _ = get_nearest_waypoint(st, W) if near is None else get_nearest_waypoint(st, W, near, -3, 5)
        p = st[[POSE_X_IDX, POSE_Y_IDX]]
        t = np.clip(((p - p0) * v).sum(1) / ((v * v).sum(1) + 1e-12), 0, 1)
        pr = p0 + t[:, None] * v
        i = int(np.argmin(((p - pr) ** 2).sum(1)))
        psi = np.arctan2(v[i, 1], v[i, 0])
        d = float(np.dot(p - pr[i], [-np.sin(psi), np.cos(psi)]))
        nxt = W[(near + Settings.IGNORE_STEPS) % len(W)]
        viol[k] = d > nxt[WP_D_LEFT_IDX] + slack or d < -(nxt[WP_D_RIGHT_IDX] + slack)
    events = int(np.sum(viol[1:] & ~viol[:-1]) + viol[0])
    print(json.dumps({"recording": os.path.basename(path), "steps": len(S), "steps_off_track": int(viol.sum()),
                      "leave_track_events": events}))
