#!/usr/bin/env python3
"""
Agent client that replaces the PurePursuit planner and communicates with the
learner_server over TCP to:
  - receive policy weights
  - compute actions locally (CPU) using SB3 SAC policy
  - stream experience tuples (s, a, r, s', done, info) back to the learner

Drop-in replacement for your controller class (planner): implements
`process_observation(...)` and exposes `on_step_end(reward, done, info)` which
you should call from your env step once reward/done are known.

Integration (minimal diff):
1) Construct the planner:
     Settings.LEARNER_TCP_HOST / Settings.LEARNER_TCP_PORT (override via CLI, e.g. --LEARNER_TCP_PORT 5556)
2) In `RacingEnv.step` *after* you compute `reward`, `terminated`, `truncated`,
   and `info`, add:
     if hasattr(driver, "planner") and hasattr(driver.planner, "on_step_end"):
         driver.planner.on_step_end(float(reward), bool(terminated or truncated), info)

This mirrors the actor→learner design we discussed.
"""
from __future__ import annotations
import os
import sys
import signal
import importlib.util

# Configure unbuffered output for immediate print statements (important for ROS nodes)
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(line_buffering=True)
else:
    # Fallback for older Python versions
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, line_buffering=True)

from typing import Optional, Dict, Any, Callable
from collections import deque
import numpy as np
import torch

from stable_baselines3 import SAC
from utilities.Settings import Settings

from Control_Toolkit_ASF.Controllers import template_planner
from Control_Toolkit_ASF.Controllers.PurePursuit.pp_planner import PurePursuitPlanner

root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.append(root_dir)
        
# Your project imports
try:
    from TrainingLite.rl_racing.tcp_client import _TCPActorClient
    from TrainingLite.rl_racing.sac_utilities import SacUtilities, TransitionLogger
except ModuleNotFoundError:
    from f1tenth_development_gym.TrainingLite.rl_racing.tcp_client import _TCPActorClient
    from f1tenth_development_gym.TrainingLite.rl_racing.sac_utilities import SacUtilities, TransitionLogger
from utilities.CurriculumSupervisor import CurriculumSupervisor
torch.set_num_threads(1)          # intra-op parallelism
torch.set_num_interop_threads(1)  # inter-op parallelism

# ------------------------
# RL Agent Planner (drop-in replacement for PurePursuitPlanner)
# ------------------------
class RLAgentPlanner(template_planner):
    HISTORY_LEN = 10
    LIDAR_HISTORY_LEN = 32
    BOOTSTRAP_TRANSITIONS = 2

    # ------------------------------------------------------------------
    # Logging helpers
    # ------------------------------------------------------------------
    def _log_info(self, message: str) -> None:
        print(message)

    def _log_debug(self, message: str) -> None:
        if Settings.SAC_AGENT_DEBUG:
            print(message)

    def _init_mode_runtime_flags(self) -> None:
        """Initialize mode-dependent runtime flags."""
        self._warned_no_weights = False
        self._warned_no_observation_builder = False
        # Training waits for learner weights; inference starts ready.
        self._received_weights = not self.training_mode

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def __init__(self):
        super().__init__()
        self._log_info("Initializing RLAgentPlanner (actor client)")

        # Training vs Inference   
        self.inference_model_name = Settings.SAC_INFERENCE_MODEL_NAME  # Model name thats loaded: if none: use weights from server
        self.training_mode = (self.inference_model_name is None)  # Training mode if no inference model specified
        
        if self.training_mode:
            self._log_info("[RLAgentPlanner] Mode: TRAINING (receiving weights from server)")
            n_step = max(1, int(getattr(Settings, "SAC_N_STEP", 1)))
            self._log_info(
                f"[RLAgentPlanner] Streaming 1-step (s, a, r, s') tuples; "
                f"learner applies {n_step}-step TD (Settings.SAC_N_STEP)"
            )
        else:
            self._log_info(
                f"[RLAgentPlanner] Mode: INFERENCE (using model: {self.inference_model_name})"
            )


        self.clear_buffer_on_reset = False
        self.terminate_server_after_simulation = True
        self.observation_builder_fn: Optional[Callable[[Dict[str, np.ndarray], Any], np.ndarray]] = None
        self.model: Optional[SAC] = None
        self.client: Optional[_TCPActorClient] = None
        self.latest_training_info: Optional[Dict[str, Any]] = None
        self._last_client_model_dir: Optional[str] = None
        self._udt_filtered_sim_hz: Optional[float] = None
        self._init_mode_runtime_flags()

        # --- networking ---

        if self.training_mode:
            actor_id = int(getattr(Settings, "ACTOR_ID", 0))
            host = str(getattr(Settings, "LEARNER_TCP_HOST", "127.0.0.1"))
            port = int(getattr(Settings, "LEARNER_TCP_PORT", 5555))
            self.client = _TCPActorClient(host=host, port=port, actor_id=actor_id)
            self.client.start()
            self._log_info(f"[RLAgentPlanner] TCP client -> {host}:{port} (actor_id={actor_id})")
            
            # Send clear buffer message on initialization
            if self.clear_buffer_on_reset:
                self.client.send_clear_buffer()
                self._log_info("[RLAgentPlanner] Sent clear buffer message to server")

        if not self.training_mode:
            self._init_inference_model()

        # constant warmup action in policy space [-1, 1]: [steer, accel]
        # no VecNormalize in this setup
        self.vec_normalize = None

        # planner state
        self.angular_control = 0.0
        self.translational_control = 0.0
        self.action_history_queue = deque([np.zeros(2) for _ in range(self.HISTORY_LEN)], maxlen=self.HISTORY_LEN)
        self.lidar_history: deque[np.ndarray] = deque(maxlen=self.LIDAR_HISTORY_LEN)

        # Lowpass filter state for control outputs
        self.prev_angular_control = 0.0
        self.prev_translational_control = 0.0
        # Filter coefficient: 0 = no passing, 1 = no smoothing. None: 1.0 when training,
        # the model's training value (info.yaml) in inference.
        self.lowpass_alpha = Settings.SAC_LOWPASS_ALPHA
        self.prev_obs_raw: Optional[np.ndarray] = None
        self.prev_action: Optional[np.ndarray] = None

        self.action_denormalization_array = SacUtilities.action_denorm()
        if not self.training_mode:
            self._apply_model_action_denorm(SacUtilities.resolve_model_paths(self.inference_model_name)[1])

        d = self.action_denormalization_array
        self._log_info(
            f"[RLAgentPlanner] action denorm (±1 -> physical): "
            f"steer=±{d[0]:.4f} rad, "
            f"long=+{d[1]:.4f}/-{d[-1]:.4f} "
            f"{'m/s' if Settings.MOTOR_PID_IN_CAR_MODEL else 'm/s²'}"
        )

        # episode accumulation
        self._episode: list[dict] = []
        self.fallback_planner: PurePursuitPlanner = PurePursuitPlanner()
        self.fallback_planner.waypoint_utils = self.waypoint_utils
        self.fallback_planner.lidar_utils = self.lidar_utils
        self.transition_logger = TransitionLogger()
        self.save_transitions = False
        self.autonomous_driving = True
        self.control_index = 0
        # Send the first couple transitions early once per simulation so the learner can infer
        # obs_dim and broadcast weights without waiting for a full stream batch or episode end.
        self._bootstrap_sent = False
        self._stream_send_idx = 0
        self._stream_batch_size = int(getattr(Settings, "SAC_STREAM_BATCH_SIZE", 8))
        self._episode_id = 0
        # Init Curriculum Supervisor (when any curriculum feature is enabled)
        self.curriculum_supervisor = None
        curriculum_enabled = Settings.SAC_CURRICULUM_ENABLED
        if self.training_mode and curriculum_enabled:
            self.curriculum_supervisor = CurriculumSupervisor()

        self.reset()


    def reset(self):
        self.action_history_queue.clear()
        self.action_history_queue.extend([np.zeros(2) for _ in range(self.HISTORY_LEN)])

        self.transition_logger.clear()
        self.control_index = 0
        # Do not reset _bootstrap_sent here: car_system.reset() runs on every env
        # done (RESET_ON_DONE), not only at simulation start. Bootstrap is once per
        # planner lifetime (__init__).

        self.prev_obs_raw = None
        self.prev_action = None
        self.angular_control = 0.0
        self.translational_control = 0.0
        self.prev_angular_control = 0.0
        self.prev_translational_control = 0.0
        self.lidar_history.clear()
        # do not clear self._episode here; do it on episode end

    # ------------------------------------------------------------------
    # Control loop callbacks
    # ------------------------------------------------------------------
    def _append_lidar_history(self, controller_observation: Dict[str, Any]) -> None:
        ranges = controller_observation.get("processed_ranges")
        if ranges is None or len(ranges) == 0:
            return
        scan = np.asarray(ranges, dtype=np.float32).copy()
        if self.lidar_history and np.allclose(self.lidar_history[-1], scan):
            return
        self.lidar_history.append(scan)

    def _lidar_history_array(self, n_beams: int) -> np.ndarray:
        history = np.zeros((self.LIDAR_HISTORY_LEN, n_beams), dtype=np.float32)
        if not self.lidar_history:
            return history
        stacked = np.asarray(list(self.lidar_history), dtype=np.float32)
        n = min(stacked.shape[0], self.LIDAR_HISTORY_LEN)
        history[-n:] = stacked[-n:]
        return history

    # CONTROL LOOP
    def process_observation(self, controller_observation: Dict[str, Any]) -> tuple[float, float]:
        self._controller_observation = controller_observation
        self._maybe_handle_server_terminate()

        if not self.autonomous_driving:
            return self._fallback_action(controller_observation)

        sd_to_load = self._sync_from_server()
        if self.observation_builder_fn is None:
            if not self._warned_no_observation_builder:
                self._log_info(
                    "[RLAgentPlanner] Waiting for observation builder from server model/client folder; "
                    "sending zero action."
                )
                self._warned_no_observation_builder = True
            self.angular_control = 0.0
            self.translational_control = 0.0
            self.prev_angular_control = 0.0
            self.prev_translational_control = 0.0
            return 0.0, 0.0

        self.fallback_action = self._fallback_action(controller_observation)

        if not self.lidar_history:
            self._append_lidar_history(controller_observation)

        raw_obs = self._build_observation(controller_observation)
        self._ensure_model_and_apply_weights(raw_obs, sd_to_load)

        action = self._select_action(raw_obs)
        action = np.clip(action, -1, 1)
        steering, accel = self._to_physical(action)

        self.prev_obs_raw = raw_obs
        self.prev_action = action

        self.angular_control = (
            self.lowpass_alpha * steering
            + (1 - self.lowpass_alpha) * self.prev_angular_control
        )
        self.translational_control = (
            self.lowpass_alpha * accel
            + (1 - self.lowpass_alpha) * self.prev_translational_control
        )

        max_translational_control = float(
            getattr(Settings, "SAC_MAX_TRANSLATIONAL_CONTROL", 6.0)
        )
        self.translational_control = float(
            np.clip(
                self.translational_control,
                -max_translational_control,
                max_translational_control,
            )
        )

        self.prev_angular_control = self.angular_control
        self.prev_translational_control = self.translational_control

        # History holds the applied (filtered) control in policy units, so with the low-pass
        # filter on the observation still contains the filter state. Equal to action if alpha=1.
        self.action_history_queue.append(self._to_policy_units(np.array(
            [self.angular_control, self.translational_control], dtype=np.float32
        )))

        self.control_index += 1
        return self.angular_control, self.translational_control


    def on_step_end(self, driver_obs: Dict[str, Any]) -> None:
        """Called by env AFTER stepping with post-step controller observation."""
        self._maybe_handle_server_terminate()

        if not self.autonomous_driving:
            return

        if self.prev_obs_raw is None or self.prev_action is None:
            return  # first step guard

        self._append_lidar_history(driver_obs)
        # self._append_virtual_opponent_pose_relative_history(driver_obs)
        next_obs = self._build_observation(driver_obs)

        reward = float(driver_obs.get("reward", 0.0))
        done = bool(driver_obs.get("done", False))
        info = driver_obs.get("info", {})

        # Add curriculum difficulty to info for learner_server plotting (clamp to [0,1] to avoid float noise)
        info_out = dict(info or {})
        if self.curriculum_supervisor is not None:
            info_out["difficulty"] = float(np.clip(np.round(self.curriculum_supervisor.get_difficulty(), 4), 0.0, 1.0))
        at_episode_end = bool(done) or self.control_index >= Settings.MAX_EPISODE_LENGTH
        # Episode cut off only by the time limit (no crash / stuck / spin): the learner still ends the
        # episode on "done" but stores it as non-terminal, so the TD target bootstraps from next_obs.
        timeout = (
            at_episode_end
            and self.control_index >= Settings.MAX_EPISODE_LENGTH
            and not bool(driver_obs.get("truncated", False))
        )
        # 1-step tuple: the learner folds these into n-step TD returns (Settings.SAC_N_STEP).
        transition = {
            "obs":      self.prev_obs_raw.astype(np.float32),
            "action":   self.prev_action.astype(np.float32),
            "next_obs": next_obs.astype(np.float32),
            "reward":   float(reward),
            "done":     at_episode_end,
            "timeout":  bool(timeout),
            "info":     info_out,
        }
        self._episode.append(transition)

        self._maybe_bootstrap_send()
        self._maybe_stream_send()
        if self.save_transitions:
            self.transition_logger.log(transition)

        did_episode_end = done or self.control_index >= Settings.MAX_EPISODE_LENGTH
        if did_episode_end:
            total_reward = sum(t["reward"] for t in self._episode) if self._episode else 0.0
            #Update Curriculum Supervisor
            if self.curriculum_supervisor is not None:
                self.curriculum_supervisor.on_episode_end(total_reward, len(self._episode))
            #Save Transitions
            if self.save_transitions:
                self.transition_logger.save_csv()
            # Flush any transitions not yet streamed this episode
            if self.training_mode and self.autonomous_driving:
                self._flush_stream_send(episode_end=True)
                if Settings.SAC_AGENT_DEBUG and self._episode:
                    self._log_info(
                        f"[RLAgentPlanner] Episode done: {len(self._episode)} transitions, "
                        f"total reward {total_reward:.2f}."
                    )
            self._reset_episode_state()

    def on_simulation_end(self, collision: bool = False) -> None:
        """Called when the simulation ends. Sends a terminate message to the server."""
        if self.terminate_server_after_simulation:
            if self.training_mode and self.client is not None:
                self._terminate_server_with_retry()
       
    def close(self) -> None:
        if self.client is not None:
            try:
                self.client.close()
            except Exception:
                # Best-effort close during shutdown.
                pass

    def _terminate_server_with_retry(self) -> None:
        """Terminate learner with short ack retries, then close client."""
        delivered = False
        try:
            # Use short blocking retries at sim end so terminate is not lost
            # when Python exits and the daemon TCP thread stops immediately.
            for _ in range(2):
                delivered = bool(
                    self.client.send_terminate(
                        wait_for_ack=True,
                        ack_timeout=2.0,
                        urgent=True,
                    )
                )
                if delivered:
                    break
            if not delivered:
                # Fallback best-effort send in case ack path fails transiently.
                self.client.send_terminate(wait_for_ack=False, urgent=True)
            self._log_info("[RLAgentPlanner] Sent terminate message to server")
        except Exception as e:
            self._log_info(f"[RLAgentPlanner] Failed to send terminate message: {e}")
        finally:
            self.close()

    # ------------------------------------------------------------------
    # Fallback and observation construction
    # ------------------------------------------------------------------
    def _sync_fallback_planner_dependencies(self) -> None:
        """Keep fallback planner wired to current shared utilities."""
        self.fallback_planner.lidar_utils = self.lidar_utils
        self.fallback_planner.waypoint_utils = self.waypoint_utils

    def _to_physical(self, action: np.ndarray) -> np.ndarray:
        """Policy units [-1, 1] -> [steering rad, longitudinal control]. The denorm array is
        [steer, long] (symmetric) or [steer, throttle, brake]: positive longitudinal actions
        scale with throttle, negative ones with brake."""
        d = self.action_denormalization_array
        a = np.asarray(action, dtype=np.float32)
        return np.array([a[0] * d[0], a[1] * (d[1] if a[1] >= 0 else d[-1])], dtype=np.float32)

    def _to_policy_units(self, control: np.ndarray) -> np.ndarray:
        """Inverse of ``_to_physical`` (not clipped)."""
        d = self.action_denormalization_array
        c = np.asarray(control, dtype=np.float32).reshape(-1)
        return np.array([c[0] / d[0], c[1] / (d[1] if c[1] >= 0 else d[-1])], dtype=np.float32)

    def _fallback_action(
        self, controller_observation: Optional[Dict[str, Any]] = None, clip: bool = True
    ) -> np.ndarray:
        """Pure-pursuit action in policy units; clipped to [-1, 1] unless ``clip`` is False."""
        self._sync_fallback_planner_dependencies()
        if controller_observation is None:
            controller_observation = getattr(self, "_controller_observation", None)
        fallback_control = self.fallback_planner.process_observation(controller_observation)
        fallback_action = self._to_policy_units(fallback_control)
        return np.clip(fallback_action, -1.0, 1.0) if clip else fallback_action


    def _build_super_observation(
        self, controller_observation: Dict[str, Any]
    ) -> Dict[str, np.ndarray]:
        """Build a rich observation dict used by the model-specific observation builder."""

        car_state = self.get_car_state(controller_observation)
        last_actions = np.asarray(list(self.action_history_queue)[-3:], dtype=np.float32).reshape(-1)
        state_history = np.asarray(controller_observation["state_history"], dtype=np.float32)

        next_waypoints = np.asarray(controller_observation["next_waypoints"], dtype=np.float32)
        border_points = self.waypoint_utils.get_track_border_positions_relative(
            next_waypoints, car_state
        )

        # Unclipped for the observation: the pure-pursuit hint keeps its magnitude (how far below or
        # above the target speed the car is). Clipping it (9416ab75) cost Example-1-style training
        # about twice the samples; the fallback that drives the car stays clipped.
        fallback_action = self._fallback_action(controller_observation, clip=False)
        lidar_ranges = np.asarray(controller_observation["processed_ranges"], dtype=np.float32)
        sensors = controller_observation.get("sensors") or {}
        imu = controller_observation.get("imu", sensors.get("imu", {}))
        motor_sensors = controller_observation.get("motor_sensors", sensors.get("motor_sensors", {}))
        return {
            **controller_observation,
            "car_state": car_state,
            "state_history": state_history,
            "imu": imu,
            "motor_sensors": motor_sensors,
            "env_state": controller_observation["env_state"],
            "next_waypoints": next_waypoints,
            "border_points": np.asarray(border_points, dtype=np.float32),
            "lidar_ranges": lidar_ranges,
            "lidar_history": self._lidar_history_array(lidar_ranges.shape[0]),
            "last_actions": np.asarray(last_actions, dtype=np.float32),
            "frenet_coordinates": np.asarray(controller_observation["frenet_coordinates"], dtype=np.float32),
            "global_waypoint_vel_factor": np.array([Settings.GLOBAL_WAYPOINT_VEL_FACTOR], dtype=np.float32),
            "pp_action": np.asarray(fallback_action, dtype=np.float32),
            "fallback_action": np.asarray(fallback_action, dtype=np.float32),
        }

    def _build_observation(self, controller_observation: Dict[str, Any]) -> np.ndarray:
        if self.observation_builder_fn is None:
            raise RuntimeError(
                "No observation builder loaded from model folder. "
                "Expected '<model_dir>/client/observation_builder.py'."
            )
        super_obs = self._build_super_observation(controller_observation)
        obs = self.observation_builder_fn(super_obs, self)
        return np.asarray(obs, dtype=np.float32).reshape(-1)

    # ------------------------------------------------------------------
    # Networking and model sync
    # ------------------------------------------------------------------
    def _sync_from_server(self) -> Optional[dict[str, Any]]:
        """
        Pull latest messages from the TCP client:
        - model_sync: load observation builder from the mirrored/local client folder
        - training_info: apply UDT-based frequency adjustments
        - weights: return latest actor state_dict for model update
        """
        if not self.training_mode or self.client is None:
            return None

        self._maybe_update_observation_builder(self.client.pop_latest_model_sync())
        self._maybe_apply_training_info(self.client.pop_latest_training_info())

        return self.client.pop_latest_state_dict()

    def _maybe_update_observation_builder(self, model_sync: Any) -> None:
        """Update observation builder when model-sync points to a new client dir."""
        if not isinstance(model_sync, dict):
            return
        local_client_dir = model_sync.get("local_client_dir")
        if not isinstance(local_client_dir, str) or not local_client_dir:
            return
        if local_client_dir == self._last_client_model_dir:
            return
        loaded = self._load_observation_builder(local_client_dir, required=False)
        if loaded:
            self._last_client_model_dir = local_client_dir
            self._warned_no_observation_builder = False

    def _maybe_apply_training_info(self, training_info: Any) -> None:
        """Store and apply training-info payload from learner when valid."""
        if not isinstance(training_info, dict):
            return
        self.latest_training_info = training_info
        self._apply_udt_training_info(training_info)


    # ------------------------------------------------------------------
    # Model and builder loading
    # ------------------------------------------------------------------
    def _init_inference_model(self) -> None:
        """
        Load a saved SAC model for inference and attach a dummy env with matching obs_dim.
        """
        model_path_root, model_dir = SacUtilities.resolve_model_paths(self.inference_model_name)
        model_zip_path = model_path_root + ".zip"

        self._log_info(f"[RLAgentPlanner] Loading inference model from: {model_zip_path}")
        self.model = SAC.load(model_zip_path, device="cpu")

        try:
            obs_dim = int(self.model.observation_space.shape[0])
            dummy_env = SacUtilities.create_vec_env_from_obs_dim(obs_dim)
            if hasattr(self.model, "set_env"):
                self.model.set_env(dummy_env)
        except Exception:
            pass

        self._log_info(
            f"[Agent] Success: Loaded SAC model: {self.inference_model_name} from {model_zip_path}"
        )
        self._load_observation_builder(os.path.join(model_dir, "client"), required=True)

    def _apply_model_action_denorm(self, model_dir: str) -> None:
        """Use the action scaling the model was trained with (info.yaml), unless set explicitly;
        warn if the waypoint speed factor differs from training."""
        info_path = os.path.join(model_dir, "info.yaml")
        if not os.path.isfile(info_path):
            return
        try:
            import yaml
            with open(info_path) as f:
                info = yaml.safe_load(f) or {}
            denorm = info.get("action_denorm")
        except Exception as e:
            self._log_info(f"[RLAgentPlanner] Could not read action_denorm from {info_path}: {e}")
            return
        trained_vf = info.get("global_waypoint_vel_factor")
        if trained_vf is not None and abs(float(trained_vf) - float(Settings.GLOBAL_WAYPOINT_VEL_FACTOR)) > 1e-6:
            self._log_info(
                f"[RLAgentPlanner] WARNING: model was trained with GLOBAL_WAYPOINT_VEL_FACTOR={trained_vf}, "
                f"running with {Settings.GLOBAL_WAYPOINT_VEL_FACTOR}; pass --GLOBAL_WAYPOINT_VEL_FACTOR {trained_vf}"
            )
        if denorm is not None and getattr(Settings, "SAC_ACTION_DENORM", None) is None:
            self.action_denormalization_array = np.asarray(denorm, dtype=np.float32)
            self._log_info(f"[RLAgentPlanner] action denorm from model info.yaml: {list(denorm)}")
        trained_lp = info.get("lowpass_alpha")
        if trained_lp is not None and getattr(Settings, "SAC_LOWPASS_ALPHA", None) is None:
            self.lowpass_alpha = float(trained_lp)
            self._log_info(f"[RLAgentPlanner] lowpass alpha from model info.yaml: {self.lowpass_alpha}")

    def _load_observation_builder(self, client_model_dir: str, required: bool = False) -> bool:
        builder_path = os.path.join(client_model_dir, "observation_builder.py")
        if not os.path.isfile(builder_path):
            msg = f"[RLAgentPlanner] observation_builder.py not found at {builder_path}"
            if required:
                raise FileNotFoundError(msg)
            self._log_info(msg)
            return False
        try:
            module_name = f"observation_builder_{abs(hash(builder_path))}"
            spec = importlib.util.spec_from_file_location(module_name, builder_path)
            if spec is None or spec.loader is None:
                if required:
                    raise RuntimeError(f"Failed to load spec for {builder_path}")
                return False
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            fn = getattr(module, "build_observation", None)
            if callable(fn):
                self.observation_builder_fn = fn
                self._log_info(f"[RLAgentPlanner] Loaded observation builder from {builder_path}")
                return True
            if required:
                raise RuntimeError(f"'build_observation' is not callable in {builder_path}")
        except Exception as e:
            if required:
                raise
            self._log_info(
                f"[RLAgentPlanner] Failed to load observation builder from {builder_path}: {e}"
            )
        return False

    def _init_model_for_obs_dim(self, obs_dim: int) -> None:
        """
        Initialize SB3 SAC with a dummy env whose observation_space matches `obs_dim`.
        """
        if self.model is not None:
            return
        dummy_env = SacUtilities.create_vec_env_from_obs_dim(obs_dim)
        self.model = SacUtilities.create_model(dummy_env, device="cpu")
        # When training, the actor waits for weights broadcast from the learner.
        self._received_weights = False
        self._warned_no_weights = False

    def _ensure_model_and_apply_weights(self, raw_obs: np.ndarray, sd_to_load: Optional[dict]) -> None:
        """
        Ensure local SB3 model exists, then apply incoming actor weights if available.
        """
        if self.model is None:
            obs_dim = int(np.asarray(raw_obs, dtype=np.float32).reshape(-1).shape[0])
            self._init_model_for_obs_dim(obs_dim)

        if sd_to_load is not None and self.model is not None:
            self.model.policy.actor.load_state_dict(sd_to_load, strict=True)
            self.model.policy.actor.eval()
            self._received_weights = True
            self._log_debug("[RLAgentPlanner] ✅ Actor weights updated.")

    def _apply_udt_training_info(self, training_info: Dict[str, Any]) -> None:
        udt = training_info.get("udt_control")
        if not isinstance(udt, dict):
            return
        suggested = udt.get("suggested_sim_frequency_hz")
        if not isinstance(suggested, (int, float)):
            return

        alpha = 0.05
        fmin = float(udt.get("min_sim_frequency_hz", Settings.SAC_MIN_SIM_FREQUENCY))
        target = max(float(suggested), fmin)

        prev = self._udt_filtered_sim_hz
        if prev is None:
            cur = Settings.MAX_SIM_FREQUENCY
            prev = float(cur) if cur is not None else target

        filtered = alpha * target + (1.0 - alpha) * prev
        self._udt_filtered_sim_hz = filtered
        Settings.MAX_SIM_FREQUENCY = filtered

    # ------------------------------------------------------------------
    # Policy and control
    # ------------------------------------------------------------------
    def _select_action(self, raw_obs: np.ndarray) -> np.ndarray:
        """
        Select action from policy when weights are available, otherwise use fallback.
        """
        obs_for_policy = raw_obs
        if self.vec_normalize is not None:
            obs_for_policy = self.vec_normalize.normalize_obs(raw_obs[None, :])[0]

        if self._received_weights:
            action, _ = self.model.predict(obs_for_policy, deterministic=(not self.training_mode))
            return np.asarray(action, dtype=np.float32).reshape(-1)

        if not self._warned_no_weights:
            self._log_info("[RLAgentPlanner] ⚠️ No weights yet; using warmup strategy ")
            self._warned_no_weights = True
        return self._fallback_action()

    def _send_batch(self, batch: list, episode_id: int, episode_end: bool = False) -> None:
        if not batch:
            return
        self.client.send_transition_batch(batch, episode_id, episode_end=episode_end)

    # ------------------------------------------------------------------
    # Transition streaming
    # ------------------------------------------------------------------
    def _can_stream_transitions(self) -> bool:
        return (
            self.training_mode
            and self.autonomous_driving
            and self.client is not None
        )

    def _maybe_stream_send(self) -> None:
        """Stream fixed-size transition batches while the episode is running."""
        if not self._can_stream_transitions():
            return
        pending = len(self._episode) - self._stream_send_idx
        if pending < self._stream_batch_size:
            return
        batch = self._episode[self._stream_send_idx : self._stream_send_idx + self._stream_batch_size]
        try:
            self._send_batch(batch, self._episode_id)
            self._stream_send_idx += len(batch)
        except Exception as e:
            self._log_info(f"[RLAgentPlanner] Stream send failed: {e}")

    def _flush_stream_send(self, episode_end: bool = False) -> None:
        """Send any remaining transitions at episode end."""
        if not self._can_stream_transitions():
            return
        remaining = self._episode[self._stream_send_idx :]
        if not remaining:
            return
        min_episode_len = int(getattr(Settings, "SAC_MIN_EPISODE_END_BATCH_SIZE", 2))
        if episode_end and len(self._episode) < min_episode_len:
            if Settings.SAC_AGENT_DEBUG:
                self._log_info(
                    f"[RLAgentPlanner] Skipping short episode "
                    f"({len(self._episode)} transition(s), min={min_episode_len})"
                )
            self._stream_send_idx = len(self._episode)
            return
        try:
            self._send_batch(remaining, self._episode_id, episode_end=episode_end)
            self._stream_send_idx = len(self._episode)
        except Exception as e:
            self._log_info(f"[RLAgentPlanner] Flush send failed: {e}")

    def _maybe_bootstrap_send(self) -> None:
        """
        Send the first couple transitions early so the learner can infer obs_dim quickly.
        Only runs once per simulation (see reset()); not repeated every episode.
        """
        if not (self.training_mode and self.autonomous_driving and not self._bootstrap_sent):
            return
        if len(self._episode) < self.BOOTSTRAP_TRANSITIONS:
            return

        try:
            n = self.BOOTSTRAP_TRANSITIONS
            self._send_batch(self._episode[:n], self._episode_id)
            self._bootstrap_sent = True
            self._episode = self._episode[n:]
        except Exception as e:
            self._log_info(f"[RLAgentPlanner] Bootstrap send failed: {e}")

    def _reset_episode_state(self) -> None:
        self._episode_id += 1
        self._episode = []
        self._stream_send_idx = 0
        self.control_index = 0
        self.prev_obs_raw = None
        self.prev_action = None

    def _maybe_handle_server_terminate(self) -> None:
        if self.client is None:
            return
        payload = self.client.pop_server_terminate()
        if payload is None:
            return
        reason = payload.get("reason", "server_requested_terminate")
        self._log_info(
            f"[RLAgentPlanner] Received terminate from server: {reason}. Stopping client process."
        )
        try:
            self.client.close()
        except Exception:
            pass
        # Terminate the simulator/client process on explicit server request.
        os.kill(os.getpid(), signal.SIGTERM)
