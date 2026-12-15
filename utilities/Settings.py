import os
class Settings():

    ## Environment ##
    ENVIRONMENT_NAME = 'Car'  # Car or Quadruped
    ENV_CAR_PARAMETER_FILE = "sim1_car_parameters.yml" # sim1 (sim / CI), ini1, ini2. Car parameters for simulated car (per car: gym_settings_override.yaml)
    SIM_ODE_IMPLEMENTATION = "jax_pacejka"  # Use the implementation  'jax_pacejka' or 'jit_Pacejka' or 'residual': For fast simulation / 'ODE_TF': For SI_Toolkit batch model thats also used in mpc
    CAR_NAME = "yokomo1"  # per car: racecar/config/<car>/gym_settings_override.yaml

    ## Map ##
    MAP_NAME = "RCA1"  # hangar3, hangar9, hangar12, hangar14, hangar16, london3_small, london3_large, ETF1, ini10, icra2022, RCA1, RCA2, IPZ2
    MAP_PATH = os.path.join("utilities", "maps", MAP_NAME)
    MAP_CONFIG_FILE = os.path.join(MAP_PATH, MAP_NAME+".yaml")
    MAP_SCALE = 1.0  # Uniform scale for map origin/resolution and waypoint positions (1.0 = unchanged)
    WAYPOINT_SPACING = None  # Resample spacing [m] after MAP_SCALE; None = median spacing from CSV

    BLANK_MAP = False  # If True, skip setting map for all sensors (no borders, no scans, no crashes possible)

    # Controller Settings
    CONTROLLER = 'mppi-cpp' # Options: 'manual','mpc','ftg',neural,'pp','stanley', 'mppi-lite', 'mppi-lite-jax', 'sac_agent', 'rpgd-lite-jax', 'mppi-cpp', 'rpgd-cpp', 'example'
    # mppi-cpp (C++ MPPI Lite, build with Control_Toolkit_ASF/Controllers/MPPICpp/build.sh)
    MPPI_CPP_BACKEND = None  # 'cpu' (C++ threads), 'sycl' (Intel GPU) or None: sycl if built and loadable, else cpu
    MPPI_CPP_THREADS = None  # cpu backend and rpgd-cpp: number of threads, None = hardware threads minus 2 (minus 1 below 8)
    MPPI_CPP_DEVICE = None  # sycl backend: 'gpu', 'cpu' or None (SYCL default device, prefers a GPU)
    MPPI_CPP_AUTO_BUILD = True  # mppi-cpp / rpgd-cpp: compile the C++ module on start if missing or older than its sources
    MPPI_CPP_HIGH_PRIORITY = True  # cpu backend and rpgd-cpp: raise the planner threads' priority (macOS: QoS user-interactive; Linux: nice -10, needs root/CAP_SYS_NICE)
    MOTOR_PID_IN_CAR_MODEL = False  # If True: control[1] is desired speed and PI is used. If False: control[1] is direct acceleration.

    TIMESTEP_CONTROL = 0.04    # Multiple of 0.01; how often to recalculate control input
    TIMESTEP_SIM = 0.01       # Dont touch.
    MAX_SIM_FREQUENCY = None   # Max simulation frequency in Hz (e.g. 250). None = no limit. If step is faster, waits so it takes exactly 1/freq.
    ACCELERATION_TIME = 20                   #nni 50, mpc 10 (necessary to overcome initial velocity of 0 m/s)
    ACCELERATION_AMPLITUDE = 10           #nni 2, mpc 10 [Float!]

    # Zero Angle offset
    ZERO_ANGLE_OFFSET = 0.00  # Angle offset for the car (left drift is positive, right drift is negative) absolut max steeringangle = 0.4186
    
    ## driving behaviour ## 
    START_FROM_RANDOM_POSITION = True # Start from random position (randomly selected waypoint + delta)
    STARTING_POSITION = [[3.62, 6.26, 0.378]] # Starting position [x, y, yaw] in case of START_FROM_RANDOM_POSITION = False
    
    REVERSE_DIRECTION = False # Drive reverse waypoints
    GLOBAL_WAYPOINT_VEL_FACTOR = 1.0
    
    RANDOM_WAYPOINT_VEL_FACTOR = False

    
    GLOBAL_SPEED_LIMIT = 15.0
    APPLY_SPEED_SCALING_FROM_CSV = False # Speed scaling from speed_scaling.yaml are multiplied with GLOBAL_WAYPOINT_VEL_FACTOR

    ## Recordings ##
    SAVE_RECORDINGS = True
    SAVE_PLOTS = True # Only possible when SAVE_RECORDINGS is True
    SAVE_REWARDS = True
    SAVE_VIDEOS = False
    
    RECORDING_INDEX = 0
    RECORDING_NAME = '2026-06-19_08-49-32_.csv'
    RECORDING_FOLDER = './ExperimentRecordings/'
    RECORDING_PATH = os.path.join(RECORDING_FOLDER, RECORDING_NAME)
    DATASET_NAME = ""
    RECORDING_MODE = 'online'  # 'online' or 'offline', also 'disable' - partly redundant with SAVE_RECORDINGS
    TIME_LIMITED_RECORDING_LENGTH = None  # FIXME: Not yet working in F1T

    CONNECT_RACETUNER_TO_MAIN_CAR = False

    # Oponents
    NUMBER_OF_OPPONENTS = 0
    # YAML in utilities/car_files for opponent physics, size, and collision.
    # None uses ENV_CAR_PARAMETER_FILE.
    OPPONENT_CAR_PARAMETER_FILE = None

    OPPONENTS_CONTROLLER = 'pp'
    OPPONENTS_VEL_FACTOR = 0.6
    OPPONENTS_GET_WAYPOINTS_FROM_MPC = False
    # Erratic opponents (testing opponent predictors): OU noise on speed factor and steering. 0 = off.
    OPPONENTS_ERRATIC_SPEED_STD = 0.0   # relative std of the opponent's speed factor (e.g. 0.15 = ±15 %)
    OPPONENTS_ERRATIC_SPEED_TAU = 4.0   # s, correlation time of the speed drift
    OPPONENTS_ERRATIC_STEER_STD = 0.0   # rad, std of the steering offset
    OPPONENTS_ERRATIC_STEER_TAU = 0.5   # s, correlation time of the steering offset
    OPPONENTS_ERRATIC_SEED = 0
    # Part of the lap where the opponent is erratic, as fractions of the raceline length (reliable elsewhere).
    # 0.5 -> 1.0: second half; 0.0 -> 1.0: whole track; start > end wraps over the start line (e.g. 0.75 -> 0.25).
    OPPONENTS_ERRATIC_TRACK_START = 0.5
    OPPONENTS_ERRATIC_TRACK_END = 1.0
    OPPONENTS_ERRATIC_TRACK_FADE_M = 2.0  # m, fade in / out at the ends of that part (no steering jump)
    OPPONENTS_SIMULATE_LIDAR = False  # If False, only ego runs lidar; opponents get max-range placeholder scans.

    # Virtual opponents: lightweight lidar occluders replaying recorded trajectories (no physics).
    # Per-opponent arrays may hold more entries than NUMBER_OF_VIRTUAL_OPPONENTS; the first N are used.
    NUMBER_OF_VIRTUAL_OPPONENTS = 0
    VIRTUAL_OPPONENT_TRAJECTORY_FOLDER = os.path.join("utilities", "virtual_opponent_trajectories")
    # CSV filenames must contain Settings.MAP_NAME (e.g. sac_opponent_trajectory_RCA1.csv).
    VIRTUAL_OPPONENT_RECORDINGS = [
        "sac_opponent_trajectory_RCA1.csv",
        "sac_opponent_trajectory_RCA1.csv",
        "sac_opponent_trajectory_RCA1.csv",
        "sac_opponent_trajectory_RCA1.csv",
    ]
    VIRTUAL_OPPONENT_DISTANCE_AHEAD_WAYPOINTS = [30, 100, 170, 240]
    VIRTUAL_OPPONENT_DISTANCE_AHEAD_WAYPOINTS_RANDOM_MAX = 20  # Extra waypoints added per opponent at spawn; 0 = off.
    VIRTUAL_OPPONENT_VEL_FACTORS = [0.85, 0.1, 0.1, 0.1]
    VIRTUAL_OPPONENT_START_OFFSET_S = [0.0, 0.0, 0.0, 0.0]
    VIRTUAL_OPPONENT_TRIM_TO_SINGLE_LAP = True  # Use one clean lap from recording (no loop jump).
    VIRTUAL_OPPONENT_SIZE = [0.25, 0.38]  # [width, length] in meters; None uses ego car dimensions.
    VIRTUAL_OPPONENT_LOOP = True  # Loop single-lap recording when playback time exceeds lap duration.
    TERMINATE_ON_VIRTUAL_OPPONENT_COLLISION = True  # End episode with crash penalty on body overlap.

    # Opponent tracker: detect/track opponents (real or virtual) from the ego lidar.
    # Coarse search: lidar hits that are inside the track corridor (waypoint borders)
    # and away from the static map. Fine evaluation: all hits around each candidate
    # are re-collected, merged per body and fitted with a box (centre + heading),
    # then tracked with a constant-velocity Kalman filter.
    OPPONENT_TRACKER_ENABLED = False
    OPPONENT_TRACKER_WALL_MARGIN = 0.30       # m inside the border still counted as wall (coarse search)
    OPPONENT_TRACKER_USE_STATIC_MAP = True    # also reject hits close to non-free cells of the map image
    OPPONENT_TRACKER_MAP_MARGIN = 0.25        # m, coarse search: min distance of a hit to the static map
    OPPONENT_TRACKER_MAX_BEAM_ANGLE_DEG = 125.0  # deg, ignore outer beams (own chassis / occlusion-edge artifacts)
    OPPONENT_TRACKER_MIN_RANGE = 0.40         # m, drop closer hits (physical car: rear beams hit own chassis at ~0.1 m)
    OPPONENT_TRACKER_MAX_RANGE = 8.0          # m, ignore lidar hits beyond this for opponents
    OPPONENT_TRACKER_CLUSTER_GAP = 0.40       # m, max gap between adjacent points in one cluster
    OPPONENT_TRACKER_CLUSTER_ANGULAR_GAP_DEG = 3.0  # deg, max angular gap between beams in one cluster
    OPPONENT_TRACKER_MIN_POINTS = 4           # min lidar points to accept an opponent cluster (body at 6 m still has ~12)
    OPPONENT_TRACKER_MIN_SIZE = 0.15          # m, min cluster extent
    OPPONENT_TRACKER_MAX_SIZE = 0.8           # m, max cluster extent (rejects wall fragments)
    OPPONENT_TRACKER_OPPONENT_SIZE = [0.28, 0.45]  # [width, length] m for box fitting; None: virtual opponent / OPPONENT_CAR_PARAMETER_FILE
    OPPONENT_TRACKER_GATING_DISTANCE = 1.0    # m, max association distance to the predicted track position
    OPPONENT_TRACKER_CONFIRM_HITS = 3         # detections before a track is reported
    OPPONENT_TRACKER_MAX_MISSED = 12          # drop a track after this many missed updates
    OPPONENT_TRACKER_MAX_SPEED = 10.0         # m/s, cap on the tracked opponent speed
    OPPONENT_TRACKER_HISTORY_LEN = 25         # closest-opponent frames remembered for the policy
    # Baseline opponent model: lap-indexed lookup table of LiDAR-tracked opponent states (needs OPPONENT_TRACKER_ENABLED).
    OPPONENT_LOOKUP_TABLE_ENABLED = False
    OPPONENT_LOOKUP_TABLE_NEW_PASS_GAP_S = 2.0  # s without observation in a bin before the next sample counts as a new lap
    # Opponent predictions fed to the MPC: 'pure_pursuit' (pp_predictor, uses sim ground truth) or
    # 'lookup_table' (LiDAR-only, needs OPPONENT_TRACKER_ENABLED + OPPONENT_LOOKUP_TABLE_ENABLED).
    OPPONENT_PREDICTION_SOURCE = 'pure_pursuit'
    # Overtaking is decided by the uncertainty: the car follows unless a passing car fits beside where the opponent may be
    OPPONENT_OVERTAKE_SAFETY_GAP = 0.10                # m, gap between the cars on top of 3 sigma / the physical limits
    OPPONENT_OVERTAKE_CHECK_HORIZON_S = 4.0            # s, a pass must be finished within this time, with the same side open until then
    OPPONENT_OVERTAKE_SPEED_FACTOR = 0.9               # expected ego speed while passing = this * raceline speed
    OPPONENT_OVERTAKE_FADE_M = 0.15                    # m of spare room over which following fades out (1 -> 0)
    OPPONENT_LOOKUP_TABLE_MEMORY_S = 3.0               # keep predicting from the last LiDAR sighting for this long
    # Where the table has < 2 laps, the uncertainty is what the opponent can physically do without crashing (grip, corner speeds, track width)
    OPPONENT_LOOKUP_TABLE_ACCEL_MARGIN = 1.2           # factor on the opponent's grip (mu*g) and motor / brake limit (recordings peak at ~1.2 * mu*g)
    OPPONENT_LOOKUP_TABLE_VELOCITY_ERROR = 0.8         # m/s, bound on the LiDAR velocity error (~99th percentile)
    OPPONENT_LIVE_PLOT = False                         # plot of the opponent's history, our estimate and its uncertainty: web renderer /opponent-plot (menu), a picture file, and a window if there is a display
    OPPONENT_LIVE_PLOT_FILE = None                     # picture of that plot; None = RECORDING_FOLDER/opponent_live_plot.png
    OPPONENT_LIVE_PLOT_EVERY_S = 2.0                   # s of race time between updates of that window
    OPPONENT_LOOKUP_TABLE_RENDER_HORIZON_S = 2.0       # rendered lookup-table estimate of the opponent (orange circles)
    EGO_KNOWS_OPPONENT_GT = False                      # True: feed the lookup table / predictor the simulator's true opponent
                                                       # state instead of LiDAR detections (tests the predictor without the detector)
    OPPONENT_LATERAL_SIGMA_MARGIN = 3.0                # RPGD: extra lateral clearance = this * opponent's lateral spread (0 = off)
    
    # Stop sim / recording after N completed laps (None = use SIMULATION_LENGTH only).
    STOP_AFTER_N_LAPS = None
    STOP_RECORDING_AFTER_N_LAPS = None
    
    # Head2Head Settings
    STOP_IF_OBSTACLE_IN_FRONT = False # Stop if obstacle is immediately in front of the car
    SLOW_DOWN_IF_OBSTACLE_ON_RACELINE = False # Slow down if obstacle is close to the next waypoints
    ALLOW_ALTERNATIVE_RACELINE = False # TODO: check and automatically generate file

    # CBF-QP safety filter (controller-agnostic, applied in CarSystem after the planner).
    # Tunables live in utilities/cbf_safety_filter.py; this is only the on/off switch.
    CBF_SAFETY_FILTER = False         # Master switch for the safety filter

    # MPC predictive safety filter (Tearle et al.). Tunables live in
    # utilities/mpc_safety_filter/; this is only the CarSystem on/off switch.
    MPC_SAFETY_FILTER = False          # Master switch (lazy-loads Pacejka PSF)

    # Random Obstacles
    PLACE_RANDOM_OBSTACLES = False  # You can place random obstacles on the map. Have a look at the obstacle settings in maps_files/random_obstacles.yaml
    DELETE_MAP_WITH_OBSTACLES_IF_CRASHED = False
    
    MAX_CRASH_REPETITIONS = 10000000
    
    TRUNCATE_ON_LEAVE_TRACK = True
    LEAVE_TRACK_SLACK = 0.08  # [m] Frenet overshoot past border before truncate
    # "Ouch" on /sound/play_string and a reason on /gym_bridge/crash.
    # Off by default. Turn on with ANNOUNCE_CRASHES = True, or launch
    # sim_args:="--ANNOUNCE_CRASHES True". The two lines below can each be False.
    ANNOUNCE_CRASHES = False
    ANNOUNCE_BORDER_CRASH = True   # virtual: car past the waypoint track border
    ANNOUNCE_IMU_CRASH = True      # real: horizontal IMU acceleration above the next value
    IMU_CRASH_ACCEL = 12.0         # [m/s^2] horizontal acceleration counted as a crash
    CRASH_ANNOUNCE_REPEAT_S = 3.0  # [s] say it again while the crash is still true
    RESET_ON_DONE = True  # Reset the environment when done
    RESPAWN_ON_RESET = False  # If True, respawn to state N timesteps ago instead of complete reset
    RESPAWN_SETBACK_TIMESTEPS = 50  # Number of timesteps to go back when respawning

    # Experiment Settings
    NUMBER_OF_EXPERIMENTS = 1  # How many times to run the car racing experiment
    EXPERIMENT_MAX_LENGTH = 8000  # In sim timesteps: Length until the simulation is reset
    SIMULATION_LENGTH = 8000 # In sim timesteps: Length until the simulation is terminated
    MAX_EPISODE_LENGTH = 2048 


    ## Noise ##
    CONTROL_DELAY = 0.08 # Delay between control calculated and control applied to the car, multiple of 0.01 [s]
    # Delay on physical car is about 0.06s (Baseline right now is 0.1s)
    
    # NOISE_LEVEL_CAR_STATE = [0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05]
    NOISE_LEVEL_CAR_STATE = [ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    NOISE_LEVEL_CONTROL = [0.0, 0.0] # noise level [angular, translational]
    # NOISE_LEVEL_CONTROL = [0.05, 0.1] # noise level [angular, translational]
    # NOISE_LEVEL_CONTROL = [0.1, 0.7] # noise level [angular, translational]

    
    FACTOR_APPLIED_TRANSLATIONAL_CONTROL = 1.0
    CONTROL_NOISE_DURATION = 10 # Number of timesteps for which the control noise is applied

    ## waypoints generation ##
    MIN_CURV_SAFETY_WIDTH = 0.6             # Safety width [m] incliding car width for the Waypoint generation /utilities/run_create_min_curve_waypoints.py  
    LOOK_AHEAD_STEPS = 30                    # Number of original waypoints that are considered for cost
    INTERPOLATION_STEPS = 1                  # >= 1 Interpolation steps to increase waypoint resolution
    DECREASE_RESOLUTION_FACTOR = 4           # >= 1 Only take every n^th waypoint to decrease resolution
    IGNORE_STEPS = 1                         # Number of interpolated waypoints to ignore starting at the closest one
    INTERPOLATE_LOCA_WP = 1
    GLOBAL_WAYPOINTS_SEARCH_THRESHOLD = 10.0  # If there is a waypoint in cache with a distance to the car position smaller than this, only cache is searched for nearest waypoints, set None to always use global search
    WAYPOINT_LOCAL_SEARCH_BACK = 10   # Local nearest-wpt search behind last index (was 3)
    WAYPOINT_LOCAL_SEARCH_AHEAD = 15  # Local nearest-wpt search ahead of last index (was 5)
    

    ##Lidar Settings ##
    LIDAR_COVERED_ANGLE_DEG = 270
    LIDAR_NUM_SCANS = 1080

    LIDAR_MODE = 'decimation'  # possible: 'decimation', 'custom indices'
    LIDAR_PROCESSED_ANGLE_DEG = 250  # number or 'max'; 170 corresponds to old "LOOK_FORWARD" option
    LIDAR_DECIMATION = 25  # Only taken into account if LIDAR_MODE is 'decimation'

    LIDAR_CORRUPT = False
    LIDAR_MAX_CORRUPTED_RATIO = 0.5

    LIDAR_PLOT_SCANS = False


    ## Pure Pursuit Controller ##
    PP_USE_CURVATURE_CORRECTION = False
    PP_WAYPOINT_VELOCITY_FACTOR = 1.0
    PP_LOOKAHEAD_DISTANCE = 1.62461887897713965  # lookahead distance [m], Seems not used
    PP_VEL2LOOKAHEAD = 0.3  # lookahead [m] per m/s; None for fixed lookahead distance (PP_LOOKAHEAD_DISTANCE). Was 0.6 with the old steering multiplier (1.53x); with physical steering 0.6 runs wide and crashes
    PP_FIXPOINT_FOR_CURVATURE_FACTOR = (0.2, 0.3)  # Second number big - big shortening of the lookahead distance, you can change from 0.2+ (no hyperbolic effect) to 1.0 (lookahead minimal already at minimal curvature)
    PP_NORMING_V_FOR_CURRVATURE = 10.0  # Bigger number - higher velocity required to have effect on shortening of lookahead horizon
    PP_BACKUP_LOOKAHEAD_POINT_INDEX = 1  # Backup should be obsolete after new change
    PP_MINIMAL_LOOKAHEAD_DISTANCE = 0.5

    RELOAD_WP_IN_BACKGROUND = False  # If True, waypoints are reloaded in a separate thread

    
    ## MPC Controller ##
    # SysId (CONTROLLER = 'sysid', see Control_Toolkit_ASF/Controllers/SysId and f1tenth_system/sysid/README.md)
    SYSID_PROGRAM = "full"            # "full" (~4.5 min), "quick" (~2.5 min: fewer speeds, one staircase per direction) or "transients" (~1.5 min: only the large steering doublets)
    SYSID_DIRECTIONS = "both"         # "both" (figure eight between ccw and cw), "ccw" or "cw" (start the car in that direction)
    SYSID_WALL_MARGIN = 0.35          # [m] body-to-wall margin of the main circle
    SYSID_ABORT_CLEARANCE = 0.12      # [m] body-to-wall distance at which the program brakes to a stop and ends
    SYSID_ABORT_RADIUS_ERROR = 0.7    # [m] distance from the circle at which the program aborts
    SYSID_SPEED_MAX = 4.5             # [m/s] highest speed any maneuver asks for
    SYSID_RECORDING_FOLDER = "./ExperimentRecordings/Sysid/"

    CONTROLLER_CAR_PARAMETER_FILE = "sim1_car_parameters.yml"  # per car: gym_settings_override.yaml. Car parameters for future state estimation (might derrive from the GYM_CAR_PARAMETER_FILE) for simulationg "wrong" model
    ODE_MODEL_OF_CAR_DYNAMICS = 'ODE:ks_pacejka'  # Its the model that the predictor uses. Only used for mpc predictions, if ODE predictor chosen
    
    NUM_TRAJECTORIES_TO_PLOT = 20
    OPTIMIZE_EVERY_N_STEPS = 1
    
    ANALYZE_COST = False # Analyze and plot diufferent parts of the MPC cost
    ANALYZE_COST_PERIOD = 100 # Period for analyzing the cost
    

    WAYPOINTS_FROM_MPC = False # Use waypoints generated from MPC instead of the map
    PLAN_EVERY_N_STEPS = 4 # in case of waypoints from MPC, plan the waypoints every Nth step
    
    
    ## Visualization ##
    KEYBOARD_INPUT_ENABLE = False  # Allows for keyboard input during experiment. Causes silent crash on some computers
    RENDER_MODE = 'human_fast'    #selects rendering cadence only: None, 'human', or 'human_fast'
    # RENDER_MODE = None          # no rendering
    RENDER_BACKEND = 'web'               # backend: 'web', 'pyglet' (deprecated), or 'pygame' (experimental)
    WEB_RENDER_HOST = '0.0.0.0'          # web renderer bind host (0.0.0.0 exposes to LAN/VPN)
    WEB_RENDER_PORT = 8765               # base TCP port for actor 0; actor N uses WEB_RENDER_PORT + N
    WEB_RENDER_AUTO_OPEN = True          # open a browser tab per sim on startup (one tab per renderer)
    WEB_RENDER_SIM_CONTROLS = True       # allow the browser to restart / pause / step / change speed of the sim
    WEB_RENDER_CONTROL_TOKEN = None      # if set, controls require ?token=<value> in the page URL (renderer is LAN-visible)
    WEB_RENDER_DRAW_POLYNOMIAL = False    # show fitted local raceline polynomial in the web renderer
    # Live display delay in *simulation* seconds. Same-PC pygame parity ≈ 1 control step (~0.04–0.08).
    # Raise (e.g. 1.5–2.5) only for remote/VPN viewing where you prefer smoothness over lag.
    WEB_RENDER_LIVE_DELAY_S = 0.06
    WEB_RENDER_BUFFER_WINDOW_S = 1.5
    # Dense overlays each frame (0 = every published pose). Lower only if remote bandwidth is tight.
    WEB_RENDER_OVERLAY_HZ = 0.0
    WEB_RENDER_LIDAR_POINTS = 220
    WEB_RENDER_MAX_ROLLOUTS = 6
    WEB_RENDER_MAX_ROLLOUT_POINTS = 24
    PYGAME_RENDER_FPS = 60               # cap pygame draw rate; sim still runs at full speed, only screen flips are throttled

    CAMERA_AUTO_FOLLOW = False  # Automatically follow the first car on the map
    RENDER_INFO = True  # Render additional information on the screen
    PRINTING_ON = False
    PRINT_CONTROL_TIME = False  # print average/max control time (state -> control) every 100 steps
    FLOAT_ON_TOP = False  # Float the rendering window on top of all other windows, implemented for Mac only

    KEYBOARD_LISTENER_ON = False
    
    ## RL Settings
    RL_CRASH_REWQARD_RAMPING = False
    
    
    ## Experiment Analysis Settings ##
    
    ## Forged history settings 
    FORGE_HISTORY = False # Forge history of friction values
    SAVE_STATE_METRICS = False # Save state metrics for analysis
    FRICTION_FOR_CONTROLLER = None # Friction value for the controller. If None, controller will use the friction value from the car params / Settings.SURFACE_FRICTION

    
    ### Other Settings ###
    ROS_BRIDGE = True # Automatically determined on program start
    GLOBALLY_DISABLE_COMPILATION = False # Disable TF Compilation
    DISABLE_GPU = True # Disable GPU usage for TF

    ## SAC Agent planner
    ACTOR_ID = 0                         # RL actor index (TCP learner + web renderer port offset)
    LEARNER_TCP_HOST = "127.0.0.1"       # learner server address for sac_agent training client
    LEARNER_TCP_PORT = 5555              # learner server port (match run_training.py --port)
    SAC_INFERENCE_MODEL_NAME = None  # Model name to be used for inference. If None, the agent will be in training mode
    # SAC_INFERENCE_MODEL_NAME = 'Example-3b'  # Model name to be used for inference. If None, the agent will be in training mode
    # If set (seconds), training actor sends learner terminate once at least two completed laps
    # are strictly faster than this (so metrics can include the first sub-threshold lap).
    SAC_TERMINATE_BELOW_LAPTIME = None
    SAC_AGENT_DEBUG = False
    LEARNER_SERVER_DEBUG = False
    # Log every N streamed batches to stdout (1 = every batch).
    LEARNER_INGEST_LOG_EVERY_BATCHES = 5
    # Min seconds between train status updates when not using run_training combined display.
    LEARNER_SERVER_TRAIN_LOG_INTERVAL_S = 1.0

    SAC_SPEED_CURRICULUM_LEARNING = False
    SAC_CURRICULUM_DEBUG = False

    SAC_CURRICULUM_ENABLED = False

    ## start to t1 -> starting difficulty | t1 to t2 -> linear increase to 1.0 | t2 to end -> 1.0
    ## t1=0 ensures difficulty rises from the first boost; t1=0.3 required 6+ boosts before any visible change
    SAC_CURRICULUM_STARTING_DIFFICULTY = 0.0 
    SAC_CURRICULUM_T1 = 0.0        # progress threshold: difficulty stays at initial until progress > t1
    SAC_CURRICULUM_T2 = 0.9

    ## Translational control clipping: curriculum increases clip from min to max as difficulty increases
    SAC_TRANSLATIONAL_CLIP_MIN = 2.5   # clip at low difficulty (conservative)
    SAC_TRANSLATIONAL_CLIP_MAX = 6.0   # clip at high difficulty (full range)
    SAC_TRANSLATIONAL_CONTROL_CLIP = 2.5  # runtime value, updated by curriculum (default for inference)

    ## Curriculum speed limit: v_max in car model increases with difficulty (works with acceleration control)
    SAC_CURRICULUM_V_MAX_ENABLED = True
    SAC_CURRICULUM_V_MAX_MIN = 3.0   # v_max at low difficulty [m/s]
    SAC_CURRICULUM_V_MAX_MAX = 10.0  # v_max at high difficulty [m/s], or use vehicle default
    SAC_CURRICULUM_V_MAX = None      # runtime value, set by curriculum (None = use vehicle default)

    ## Adaptive curriculum: when avg reward over last N episodes > threshold, boost progress
    SAC_CURRICULUM_ADAPTIVE = True
    SAC_CURRICULUM_REWARD_THRESHOLD = 10.0  # avg reward above this triggers difficulty boost (0 = break-even)
    SAC_CURRICULUM_REWARD_WINDOW = 4       # number of episodes for rolling average (smaller = more responsive)
    SAC_CURRICULUM_FAST_TRACK_BOOST = 0.05  # progress increment when threshold exceeded
    ## Episode-length curriculum: when X% of last N episodes reach max length, increase difficulty
    SAC_CURRICULUM_MAX_LENGTH_PERCENTAGE = 0.6  # fraction of episodes at max length to trigger boost (e.g. 0.6 = 60%)

    SAC_SAVE_MODEL_CHECKPOINTS = True
    SAC_CHECKPOINT_FREQUENCY = 5000 #in timesteps
    # Replay CSV during background checkpoints (can be slow; main model save is always kept).
    SAC_CHECKPOINT_SAVE_REPLAY = False
    # UDT = learner total_weight_updates / total_actor_timesteps. When set, SAC agent adjusts
    # MAX_SIM_FREQUENCY after each training_info update (see learner_server + sac_agent_planner).
    SAC_TARGET_UTD = None
    SAC_MAX_UTD = 4 
    SAC_UDT_FREQ_ADJUST_STEP_RATIO = 0.05
    SAC_MIN_SIM_FREQUENCY = 20.0
    SAC_UDT_REF_SIM_FREQUENCY = 200.0
    # SAC replay minibatch size (samples per gradient step on the learner).
    SAC_BATCH_SIZE = 256
    # torch intra-op threads for the learner (None = torch default = all logical CPUs).
    # On the Core Ultra 7 255H (6P+8E+2LPE) the default of 16 runs ~10x slower than 8-12.
    SAC_LEARNER_TORCH_THREADS = 8
    # Learner on CUDA: replay buffer mirrored on the GPU and each SAC gradient step replayed as one
    # captured CUDA graph (~3x faster per step). False = eager PyTorch updates.
    SAC_CUDA_GRAPH = True
    # Simulators run_training.py --auto-start-client launches (actor ids 0..N-1, web render ports
    # WEB_RENDER_PORT + id). The learner stops once all of them have finished.
    SAC_NUM_ACTORS = 1
    # Hidden-layer activation of actor and critic ("relu" or "tanh"; Example-1 used "tanh").
    SAC_ACTIVATION = "tanh"
    # Policy output [-1, 1] -> [steering rad, acceleration m/s^2]. None = from CONTROLLER_CAR_PARAMETER_FILE: [steering lock, a_max, -a_min].
    # Three values [steer, throttle, brake]: positive longitudinal actions scale with throttle, negative with brake.
    SAC_ACTION_DENORM = None
    # Initial log std of the SAC policy noise (None = SB3 default, about 0, i.e. std 1 pre-tanh).
    SAC_INIT_LOG_STD = None
    # SAC entropy target (None = SB3 "auto" = -action_dim = -2).
    SAC_TARGET_ENTROPY = None
    # Reward per meter of along-track progress (Example-1 effectively trained with 2.0, see RewardCalculator).
    SAC_PROGRESS_WEIGHT = 1.0
    SAC_W_D_STEERING = 0.1  # reward penalty per rad of applied steering change per control step
    SAC_W_D_ACCELERATION = 0.1
    SAC_W_HEADING_ERROR = 0.05  # reward penalty per rad of |heading error| to the raceline per control step
    SAC_LOWPASS_ALPHA = 0.9  # control low-pass: 1 = off; None = off in training, model's value (info.yaml) in inference
    # Multi-step TD: critic target uses an n-step return instead of 1-step Bellman.
    # 1 = classic SAC. Typical values 3–5; larger n reduces bias, increases variance.
    SAC_N_STEP = 1
    # Stream transitions to the learner every N env steps (episode tail is flushed on done).
    SAC_STREAM_BATCH_SIZE = 32
    # Skip episode-end TCP batches shorter than this (guards crash-only spam).
    SAC_MIN_EPISODE_END_BATCH_SIZE = 2
    # Metrics PNG (training_metrics.png):
    # SAC_METRICS_PLOT_INTERVAL_S > 0: refresh every N seconds (wall clock).
    # SAC_METRICS_PLOT_EVERY (when interval is 0): positive int = every N CSV rows; "end" = only when training stops.
    SAC_METRICS_PLOT_INTERVAL_S = 0
    SAC_METRICS_PLOT_EVERY = "end"
    # TrainingPlot dashboard (run TrainingPlot/run_training_plot.py separately).
    TRAINING_PLOT_PORT = 8070
    TRAINING_PLOT_POLL_S = 2.0
    # Legacy aliases kept for older scripts / web renderer configs.
    LEARNER_METRICS_HTTP_ENABLED = True
    LEARNER_METRICS_HTTP_PORT = TRAINING_PLOT_PORT
    LEARNER_METRICS_HTTP_POLL_S = TRAINING_PLOT_POLL_S
    # Open SAC metrics side panel in the web renderer on load (sac_agent only).
    SAC_METRICS_PANEL_OPEN_DEFAULT = False
    # Matplotlib PNG (training_metrics.png) written to the model directory.
    SAC_MODEL_AUTOSAVE_INTERVAL_S = 60.0
    # When UDT is below target, allow larger grad bursts (updates per train round).
    SAC_GRAD_BURST_MULTIPLIER = 4
    SAC_MAX_GRAD_BURST = 2048

    # Saves full obs and action for each transition, so that for analysis, models can be called on all transitions explored during training directly
    SAC_STAT_TRACKER = False
    SAC_STAT_TRACKER_FULL_OBS_ACTION_SAVE = True 

    USE_CUSTOM_SAC_SAMPLING = False
    

    
    ## Speed cap ##
    ## Curriculum speed cap: GLOBAL_SPEED_LIMIT increases with difficulty (clips car state in base_classes)
    GLOBAL_SPEED_LIMIT_CURRICULUM_ENABLED = False
    GLOBAL_SPEED_LIMIT_MIN = 3.0   # at low difficulty [m/s]
    GLOBAL_SPEED_LIMIT_MAX = 15.0  # at high difficulty [m/s]

    ## Friction ##
    SURFACE_FRICTION = None # Surface friction coefficient

    ## Per-episode domain randomization (see utilities/episode_randomization.py) ##
    EPISODE_RANDOMIZATION_FILE = None # YAML spec; sampled values applied on each episode reset
    # EPISODE_RANDOMIZATION_FILE = "utilities/episode_randomization.yaml"  # YAML spec; sampled values applied on each episode reset
    EPISODE_RANDOMIZATION_VERBOSE = True  # Print sampled values at each episode reset

    # Deprecated
    AVERAGE_WINDOW = 200  # Window for avg filter [friction]
    WALL_CLOCK_LAPTIMES = True

    @classmethod
    def recalculate_paths(cls) -> None:
        """Recompute path dependent settings after attribute overrides."""
        cls.MAP_PATH = os.path.join("utilities", "maps", cls.MAP_NAME)
        cls.MAP_CONFIG_FILE = os.path.join(cls.MAP_PATH, cls.MAP_NAME + ".yaml")
        cls.RECORDING_PATH = os.path.join(cls.RECORDING_FOLDER, cls.RECORDING_NAME)


    def save_snapshot(self, path: str) -> None:
        """
        Save the current settings into a YAML file located at <path>/settings_snapshot.yml.
        """

        os.makedirs(path, exist_ok=True)
        out_path = os.path.join(path, "settings_snapshot.yml")
        with open(out_path, "w") as f:
            for attr, value in Settings.__dict__.items():
                if not attr.startswith("__") and not callable(getattr(Settings, attr)):
                    f.write(f"{attr}: {value}\n")
        print(f"Settings snapshot saved to {out_path}")


def _car_settings_override_path():
    """Per-car override file, or None.

    GYM_SETTINGS_OVERRIDE=<path> names it directly. Otherwise, on a car of the
    f1tenth_system workspace (RACECAR_CAR_NAME set), it is
    racecar/config/<RACECAR_CAR_NAME>/gym_settings_override.yaml next to this gym.
    """
    explicit = os.environ.get("GYM_SETTINGS_OVERRIDE", "").strip()
    if explicit:
        return explicit
    car = os.environ.get("RACECAR_CAR_NAME", "").strip()
    if not car:
        return None
    gym_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(gym_root, "..", "..", "racecar", "config", car, "gym_settings_override.yaml")
    return os.path.normpath(path) if os.path.isfile(path) else None


def apply_car_settings_override():
    """Apply the per-car override file (see _car_settings_override_path) to Settings.

    Runs once on import, before any --sim-args, so command-line overrides still win.
    Keys must already exist in Settings (catches typos).
    """
    path = _car_settings_override_path()
    if path is None:
        return
    import yaml
    with open(path, "r") as f:
        overrides = yaml.safe_load(f) or {}
    unknown = [k for k in overrides if not hasattr(Settings, k)]
    if unknown:
        raise ValueError(f"{path}: unknown Settings keys {unknown}")
    for key, value in overrides.items():
        setattr(Settings, key, value)
    Settings.recalculate_paths()
    Settings.CAR_SETTINGS_OVERRIDE_FILE = path
    print(f"Settings: per-car overrides from {path}: "
          + ", ".join(f"{k}={v}" for k, v in overrides.items()))


apply_car_settings_override()
