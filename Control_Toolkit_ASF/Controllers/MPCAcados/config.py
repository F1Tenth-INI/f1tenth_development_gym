"""Tunables for the safe acados MPC (``Settings.CONTROLLER = 'mpc-acados'``).

Every upper-case number / string can be overridden with an environment variable
``SAFE_MPC_<NAME>`` (e.g. ``SAFE_MPC_SQP_MAX_ITER=5``); the solver is rebuilt automatically.
"""

import os

ACADOS_SOURCE_DIR = os.environ.get("ACADOS_SOURCE_DIR", os.path.expanduser("~/acados"))
CODEGEN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "c_generated_code")

# --- Horizon / solver -----------------------------------------------------------
N_HORIZON = 30                 # stages of one control period each (1.2 s at 40 ms)
SQP_MAX_ITER = 2               # SQP iterations per control step
GLOBALIZATION = "MERIT_BACKTRACKING"  # full steps (FIXED_STEP) diverge on this model
HESSIAN_APPROX = "EXACT"       # Gauss-Newton ignores the curvature of the tyre model and stalls
LEVENBERG_MARQUARDT = 0.1
QP_COND_BLOCK = 4              # HPIPM partial condensing: stages per condensed block
NLP_TOL = 1.0e-4               # SQP stops early once converged (eq / ineq / complementarity)
NLP_TOL_STAT = 1.0e-2
PLAN_MU_FACTOR = 0.90          # the OCP plans with this fraction of mu: grip reserve for the perturbed replays
SOLVER_TIGHTENING = 0.10       # solver limits are this fraction tighter than the nominal ones
OCP_ESC_STEEPNESS = 25.0       # brake/accel multiplier blend, simulator value: 25

# --- Track constraints ------------------------------------------------------------
BORDER_MARGIN = 0.10           # [m] OCP: every car corner keeps this distance to the border
MAX_SLIP_FRONT = 0.25          # [rad] soft tyre slip-angle limits (keeps the NLP well conditioned)
MAX_SLIP_REAR = 0.15
KAPPA_SMOOTHING_WINDOW = 5     # waypoints, circular moving average on geometric curvature

# --- Terminal set: the safe tube around the raceline (tube.py, find_tube.py) -------------------------
TUBE_FRICTION_FACTOR = 0.7      # tube speed bound: cornering and braking within this fraction of mu g
TERMINAL_TUBE_SHARE = 0.7       # OCP: end the plan inside this share of the tube's lateral / heading extent
TUBE_FOLLOW_STEPS = 25          # certificate: control periods of the tube controller after the plan ...
TUBE_BRAKE_FACTOR = 0.8         # ... then braking along the raceline with this fraction of the free grip ...
TUBE_STOP_SPEED = 0.3           # [m/s] ... and below this speed the standstill policy
STANDSTILL_GAIN = 5.0           # [1/s] standstill policy: a = -gain * v_x, steering held

# --- Certifier: replay on the simulator dynamics (10 ms steps) down to exact standstill ------
# plan, tube controller, braking along the raceline, standstill: the replay ends at rest (exactly invariant)
CERT_STEPS = 140                # control periods: N_HORIZON + TUBE_FOLLOW_STEPS + the stop from the tube's top speed
CERT_FOOTPRINT_POINTS = 24      # border distance is checked at these points on the car outline
CERT_GRID_RESOLUTION = 0.01     # [m] border distance field
LOCALIZATION_MARGIN = 0.03      # [m] extra distance for pose error (nominal replay, all steps)
MARGIN_GROWTH = 0.02            # [m] further distance, growing linearly over MARGIN_GROWTH_TIME, so that a
MARGIN_GROWTH_TIME = 1.0        # [s] shifted plan has slack for model error
# Perturbed replays of the same feedback policy (each must stop without its outline touching the border)
ROBUST_CHECK = 1                # 0: nominal replay only
ROBUST_MU = 0.05                # relative friction error
ROBUST_ESC = 0.10               # relative error of brake / accel multiplier
ROBUST_DELAY_STEPS = 1          # additional delay [simulator steps]
ROBUST_LATERAL = 0.03           # [m] initial lateral error
ROBUST_HEADING_DEG = 1.0        # [deg] initial heading error
ROBUST_SPEED = 0.10             # [m/s] initial speed error

# --- Emergency: the car has left the neighbourhood of the stored plan (best effort, no guarantee) ---
EMERGENCY_POSITION = 0.15       # [m]
EMERGENCY_HEADING_DEG = 10.0
EMERGENCY_SPEED = 0.7           # [m/s]
EMERGENCY_BRAKE_FACTOR = 0.8    # fraction of the grip not used for cornering

# --- Speed reference ---------------------------------------------------------------
LAT_ACC_FACTOR_REF = 0.85      # cost reference: v_ref = min(v_wp, sqrt(f * mu g / |kappa|))

# Smoothing of the simulator's near-singular resistance terms in the OCP model
OCP_V_DEAD = 0.3               # [m/s] sign deadband of rolling/cornering resistance
OCP_LAT_FORCE_SMOOTH = 0.3     # [N] |F_y| ~ sqrt(F_y^2 + eps^2) - eps

# --- Cost weights -----------------------------------------------------------------
W_LATERAL = 15.0
W_HEADING = 0.0
W_PROGRESS = 3.0               # reward on progress rate s_dot (m/s); the MPC picks its own speed
W_SPEED = 0.0                  # optional tracking of the relative error 1 - vx / v_ref
W_YAW_ERR = 0.00
W_VY = 0.0
W_STEER_RATE = 0.05            # on servo rate (rad/s)
W_ACCEL = 0.0
W_ACCEL_RATE = 0.5             # on accel change per stage (m/s^2)
W_TERMINAL_SCALE = 0.1
SLACK_L1 = 1.0e4               # exact penalty: soft == hard solution whenever the hard problem is feasible
SLACK_L2 = 1.0e2
SLIP_SLACK_L1 = 1.0e2          # slip limits are not safety constraints, only a mild penalty
SLIP_SLACK_L2 = 1.0e2

# --- Raceline-tracking policy --------------------------------------------------------------
# Launch guess (standing still is a local minimum of the OCP) and emergency steering.
GUESS_SPEED_FACTOR = 0.9       # fraction of the waypoint speed
GUESS_MAX_SPEED = 2.0          # [m/s] launch guess
GUESS_STOPPED_SPEED = 0.5      # [m/s] below: launch guess instead of the stored plan
GUESS_SPEED_GAIN = 4.0         # [1/s]
GUESS_K_LATERAL = 1.0
GUESS_K_HEADING = 1.0

for _name, _value in list(globals().items()):
    if _name.isupper() and isinstance(_value, (int, float, str)) and f"SAFE_MPC_{_name}" in os.environ:
        globals()[_name] = type(_value)(os.environ[f"SAFE_MPC_{_name}"])
