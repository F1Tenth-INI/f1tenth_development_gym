#!/usr/bin/env python3
"""
Backend for the state comparison visualization webapp.
Handles CSV loading, JAX model predictions, config, and plot data.
"""

import importlib
import json
import os
import sys
import threading
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import jax.numpy as jnp
import numpy as np
import pandas as pd
import yaml

VIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(VIS_DIR))
CONFIG_PATH = os.path.join(VIS_DIR, "visualization_config.json")
UPLOADS_DIR = os.path.join(VIS_DIR, "uploads")
BROWSE_ROOTS = ["AnalyseData", "ExperimentRecordings"]
MAX_UPLOAD_BYTES = 100 * 1024 * 1024

sys.path.append(REPO_ROOT)
sys.path.append(os.path.join(REPO_ROOT, "sim/f110_sim/envs"))
sys.path.append(os.path.join(REPO_ROOT, "utilities"))

from sim.f110_sim.envs.car_model_jax import CarModelJAX
from utilities.car_files.vehicle_parameters import VehicleParameters
from utilities.imu_utilities import IMUUtilities
from utilities.map_scale import scale_map_metadata
from utilities.motor_sensor_utilities import MotorSensorUtilities
from utilities.recording_replay import (
    load_virtual_opponent_replay_poses,
    next_waypoints_from_recording_row,
    resolve_map_for_recording,
)
from utilities.state_utilities import STATE_INDICES, STATE_VARIABLES

STEERING_CONTROL_COLUMN = "angular_control_executed"
ACCELERATION_CONTROL_COLUMN = "translational_control_executed"
STEERING_CONTROL_ALIASES = (
    STEERING_CONTROL_COLUMN,
    "angular_control",
    "angular_control_calculated",
)
ACCELERATION_CONTROL_ALIASES = (
    ACCELERATION_CONTROL_COLUMN,
    "translational_control",
    "translational_control_calculated",
)

AVAILABLE_MODELS = {
    "pacejka": "Pure Pacejka Model",
    "ks_jax": "KS jax",
    "direct": "Direct Dynamics Neural Network",
    "residual": "Residual Dynamics Model",
}

@dataclass
class VisualizationSettings:
    csv_file_path: str = ""
    start_index: int = 0
    end_index: Optional[int] = None
    horizon_steps: int = 50
    steering_delay_steps: int = 0
    acceleration_delay_steps: int = 0
    enable_comparison: bool = True
    show_controls: bool = False
    show_delta_state: bool = False
    show_motor_sensors: bool = False
    show_all_comparisons: bool = False
    sync_scales: bool = False
    show_metrics: bool = True
    state_name: str = ""
    selected_other_data: List[str] = field(default_factory=list)
    comparison_start_index: int = 0
    default_car_model: str = "Pure Pacejka Model"
    default_car_parameters: str = "sim1_car_parameters.yml"
    theme: str = "dark"

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VisualizationSettings":
        known = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in known}
        if filtered.get("end_index") == "":
            filtered["end_index"] = None
        if filtered.get("theme") not in ("dark", "light"):
            filtered["theme"] = "dark"
        return cls(**filtered)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ComparisonJob:
    job_id: str
    status: str = "pending"
    current: int = 0
    total: int = 0
    message: str = ""
    error: Optional[str] = None


class VisualizationService:
    def __init__(self):
        self.data: Optional[pd.DataFrame] = None
        self.csv_file_path: Optional[str] = None
        self.time_column = "time"
        self.state_columns = list(STATE_VARIABLES)
        self.control_columns = [STEERING_CONTROL_COLUMN, ACCELERATION_CONTROL_COLUMN]
        self.state_indices = STATE_INDICES

        self.car_models = None
        self._current_start_index: Optional[int] = None
        self._car_params_cache: Dict[str, np.ndarray] = {}
        self._imu_sim_cache: Dict[str, Any] = {}
        self._plot_bundle_cache: Optional[Dict[str, Any]] = None
        self._plot_bundle_key: Optional[tuple] = None

        self.available_car_params: Dict[str, str] = {}
        car_files_dir = os.path.join(REPO_ROOT, "utilities", "car_files")
        if os.path.exists(car_files_dir):
            for filename in os.listdir(car_files_dir):
                if filename.endswith((".yml", ".yaml")):
                    self.available_car_params[filename] = filename

        self.reload_car_models()
        self.settings = VisualizationSettings()
        self.comparison_data_dict: Dict[int, Dict[str, np.ndarray]] = {}
        self._comparison_cache_key: Optional[tuple] = None
        self._jobs: Dict[str, ComparisonJob] = {}
        self._jobs_lock = threading.Lock()
        self._replay_map_meta: Optional[Dict[str, Any]] = None
        self._replay_map_image_path: Optional[str] = None
        self._replay_vo_poses: Optional[np.ndarray] = None
        self._replay_lidar_helper = None
        self._replay_lidar_cols = None
        self._replay_lidar_angles = None
        self._replay_ui_config_cache: Optional[Dict[str, Any]] = None
        os.makedirs(UPLOADS_DIR, exist_ok=True)
        self.load_config()
        self._try_load_config_csv()

    # ------------------------------------------------------------------ models
    def reload_car_models(self) -> None:
        for module_name in [
            "sim.f110_sim.envs.dynamic_model_pacejka_jax",
            "sim.f110_sim.envs.dynamic_model_ks_jax",
            "TrainingLite.dynamic_residual_jax.dynamics_model_residual",
            "TrainingLite.dynamic_residual_jax.predictor",
            "sim.f110_sim.envs.car_model_jax",
        ]:
            if module_name in sys.modules:
                importlib.reload(sys.modules[module_name])

        self.car_models = {
            "pacejka": CarModelJAX(model_type="pacejka", dt=0.04, intermediate_steps=4),
            "pacejka_custom": CarModelJAX(model_type="pacejka_custom", dt=0.04, intermediate_steps=4),
            "ks_jax": CarModelJAX(model_type="ks", dt=0.04, intermediate_steps=4),
            "residual": CarModelJAX(model_type="residual", dt=0.04, intermediate_steps=4),
        }

    def invalidate_car_parameters_cache(self, param_file: Optional[str] = None) -> None:
        """Drop cached car params and IMU simulators so the next load reads from disk."""
        if param_file is None:
            self._car_params_cache.clear()
            self._imu_sim_cache.clear()
        else:
            self._car_params_cache.pop(param_file, None)
            self._imu_sim_cache.pop(param_file, None)

    def load_car_parameters(self, param_file: str) -> Optional[np.ndarray]:
        if param_file in self._car_params_cache:
            return self._car_params_cache[param_file]
        try:
            vehicle_params = VehicleParameters(param_file)
            params_array = vehicle_params.to_np_array()
            if len(params_array) >= 15:
                mu = params_array[0]
                c_pf_b = params_array[7]
                i_z = params_array[5]
                print(f"Loaded parameters from {param_file}: mu={mu:.3f}, C_Pf_B={c_pf_b:.3f}, I_z={i_z:.4f}")
            self._car_params_cache[param_file] = params_array
            return params_array
        except Exception as exc:
            print(f"Error loading car parameters from {param_file}: {exc}")
            import traceback
            traceback.print_exc()
            return None

    def get_imu_simulator(self, param_file: str):
        if param_file not in self._imu_sim_cache:
            from utilities.imu_simulator import IMUSimulator

            self._imu_sim_cache[param_file] = IMUSimulator(car_parameter_file=param_file)
        return self._imu_sim_cache[param_file]

    def get_model_key(self, display_name: str) -> str:
        for key, name in AVAILABLE_MODELS.items():
            if name == display_name:
                return key
        return list(AVAILABLE_MODELS.keys())[0]

    def get_car_parameters_filename(self, display_name: str) -> str:
        for filename in self.available_car_params:
            if self.available_car_params[filename] == display_name:
                return filename
        return list(self.available_car_params.keys())[0]

    def _resolve_control_column(self, aliases: tuple) -> Optional[str]:
        if self.data is None:
            return None
        for col in aliases:
            if col in self.data.columns:
                return col
        return None

    def get_resolved_control_columns(self) -> List[str]:
        cols: List[str] = []
        steering = self._resolve_control_column(STEERING_CONTROL_ALIASES)
        if steering:
            cols.append(steering)
        acceleration = self._resolve_control_column(ACCELERATION_CONTROL_ALIASES)
        if acceleration:
            cols.append(acceleration)
        return cols

    def extract_initial_state_at_index(self, index: int) -> jnp.ndarray:
        if self.data is None or index >= len(self.data):
            return jnp.zeros(10, dtype=jnp.float32)

        initial_state = np.zeros(10, dtype=np.float32)
        for col_name, idx in self.state_indices.items():
            if col_name in self.data.columns:
                initial_state[idx] = self.data[col_name].iloc[index]
        return jnp.array(initial_state)

    def extract_control_sequence_at_index(
        self,
        start_index: int,
        horizon: int,
        steering_delay: int = 0,
        acceleration_delay: int = 0,
    ) -> jnp.ndarray:
        if self.data is None:
            return jnp.zeros((horizon, 2), dtype=jnp.float32)

        control_sequence = np.zeros((horizon, 2), dtype=np.float32)
        steering_col = self._resolve_control_column(STEERING_CONTROL_ALIASES)
        accel_col = self._resolve_control_column(ACCELERATION_CONTROL_ALIASES)

        steering_start = start_index - steering_delay
        steering_end = min(steering_start + horizon, len(self.data))
        if steering_start >= 0 and steering_start < len(self.data):
            actual_horizon = max(0, steering_end - steering_start)
            if actual_horizon > 0 and steering_col:
                control_sequence[:actual_horizon, 0] = (
                    self.data[steering_col].iloc[steering_start:steering_end].values
                )
        elif steering_col:
            available_start = max(0, steering_start)
            available_end = min(available_start + horizon, len(self.data))
            if available_end > available_start:
                first_control = self.data[steering_col].iloc[0]
                offset = max(0, -steering_start)
                actual_length = min(horizon - offset, available_end - available_start)
                if actual_length > 0:
                    control_sequence[offset : offset + actual_length, 0] = (
                        self.data[steering_col]
                        .iloc[available_start : available_start + actual_length]
                        .values
                    )
                if offset > 0:
                    control_sequence[:offset, 0] = first_control

        accel_start = start_index - acceleration_delay
        accel_end = min(accel_start + horizon, len(self.data))
        if accel_start >= 0 and accel_start < len(self.data):
            actual_horizon = max(0, accel_end - accel_start)
            if actual_horizon > 0 and accel_col:
                control_sequence[:actual_horizon, 1] = (
                    self.data[accel_col].iloc[accel_start:accel_end].values
                )
        elif accel_col:
            available_start = max(0, accel_start)
            available_end = min(available_start + horizon, len(self.data))
            if available_end > available_start:
                first_control = self.data[accel_col].iloc[0]
                offset = max(0, -accel_start)
                actual_length = min(horizon - offset, available_end - available_start)
                if actual_length > 0:
                    control_sequence[offset : offset + actual_length, 1] = (
                        self.data[accel_col]
                        .iloc[available_start : available_start + actual_length]
                        .values
                    )
                if offset > 0:
                    control_sequence[:offset, 1] = first_control

        return jnp.array(control_sequence)

    def get_timestep(self) -> float:
        if self.data is not None and self.time_column in self.data.columns and len(self.data) > 1:
            return float(self.data[self.time_column].iloc[1] - self.data[self.time_column].iloc[0])
        return 0.04

    def _residual_histories_for_index(self, car_model, start_idx: int):
        history_length = 10
        if self.data is not None and start_idx >= history_length:
            state_history = np.array(
                [
                    self.extract_initial_state_at_index(start_idx - history_length + i)
                    for i in range(history_length)
                ],
                dtype=np.float32,
            )
            control_history = np.array(
                [
                    self.extract_control_sequence_at_index(
                        start_idx - history_length + i, 1, 0, 0
                    )[0]
                    for i in range(history_length)
                ],
                dtype=np.float32,
            )
            return state_history, control_history
        return (
            np.array(car_model.state_history),
            np.array(car_model.control_history),
        )

    def run_model_rollout(
        self,
        model_name: str,
        initial_state: jnp.ndarray,
        control_sequence: jnp.ndarray,
        car_params: np.ndarray,
        dt: float,
        horizon: int,
        start_index: Optional[int] = None,
        car_parameter_file: Optional[str] = None,
        imu_sim=None,
    ) -> Optional[Dict[str, np.ndarray]]:
        """Dynamics + IMU rollout; returns all physics states and IMU channels."""
        if self.car_models is None:
            self.reload_car_models()

        try:
            if model_name not in self.car_models:
                print(f"Unknown model: {model_name}")
                return None

            car_model = self.car_models[model_name]
            if car_params is not None:
                car_model.car_params = jnp.array(car_params)

            state_history = None
            control_history = None
            if model_name == "residual" and start_index is not None:
                state_history, control_history = self._residual_histories_for_index(
                    car_model, start_index
                )

            control_seq = control_sequence[:horizon]
            predicted_states, imu_series = IMUUtilities.rollout_dynamics_with_imu(
                car_model,
                np.asarray(initial_state),
                control_seq,
                dt,
                state_history=state_history,
                control_history=control_history,
                car_parameter_file=car_parameter_file,
                imu_sim=imu_sim,
            )
            motor_series = MotorSensorUtilities.simulate_motor_arrays(
                predicted_states,
                np.asarray(control_seq),
                dt,
                prime_state=np.asarray(initial_state),
                car_parameter_file=car_parameter_file,
            )
            return self.convert_predictions_to_dict(
                predicted_states, imu_series, motor_series
            )
        except Exception as exc:
            print(f"Model prediction failed: {exc}")
            import traceback
            traceback.print_exc()
            return None

    def convert_predictions_to_dict(
        self,
        predicted_states: np.ndarray,
        imu_series: Optional[Dict[str, np.ndarray]] = None,
        motor_series: Optional[Dict[str, np.ndarray]] = None,
    ) -> Dict[str, np.ndarray]:
        comparison_data = {}
        for col_name, idx in self.state_indices.items():
            if col_name in self.state_columns:
                comparison_data[col_name] = predicted_states[:, idx]
        if imu_series:
            for key in IMUUtilities.IMU_COMPARE_KEYS:
                if key in imu_series:
                    comparison_data[key] = np.asarray(imu_series[key])
        if motor_series:
            for key in MotorSensorUtilities.MOTOR_COMPARE_KEYS:
                if key in motor_series:
                    comparison_data[key] = np.asarray(motor_series[key])
        return comparison_data

    def run_single_comparison_at_index(
        self,
        start_index: int,
        model_name: str,
        param_file: str,
        horizon: int,
        steering_delay: int = 0,
        acceleration_delay: int = 0,
        car_params: Optional[np.ndarray] = None,
        imu_sim=None,
    ) -> Optional[Dict[str, np.ndarray]]:
        try:
            if car_params is None:
                car_params = self.load_car_parameters(param_file)
            if car_params is None:
                return None
            if imu_sim is None and param_file is not None:
                imu_sim = self.get_imu_simulator(param_file)

            initial_state = self.extract_initial_state_at_index(start_index)
            control_sequence = self.extract_control_sequence_at_index(
                start_index, horizon, steering_delay, acceleration_delay
            )
            self._current_start_index = start_index
            dt = self.get_timestep()

            return self.run_model_rollout(
                model_name,
                initial_state,
                control_sequence,
                car_params,
                dt,
                horizon,
                start_index=start_index,
                car_parameter_file=param_file,
                imu_sim=imu_sim,
            )
        except Exception as exc:
            print(f"Single comparison failed for index {start_index}: {exc}")
            import traceback
            traceback.print_exc()
            return None

    # ------------------------------------------------------------------ config
    def load_config(self) -> VisualizationSettings:
        if os.path.exists(CONFIG_PATH):
            try:
                with open(CONFIG_PATH, "r") as f:
                    data = json.load(f)
                self.settings = VisualizationSettings.from_dict(data)
            except Exception as exc:
                print(f"Could not load config: {exc}")
        return self.settings

    def save_config(self) -> None:
        config_dir = os.path.dirname(CONFIG_PATH)
        if config_dir and not os.path.exists(config_dir):
            os.makedirs(config_dir, exist_ok=True)
        with open(CONFIG_PATH, "w") as f:
            json.dump(self.settings.to_dict(), f, indent=2)

    def update_settings(self, updates: Dict[str, Any]) -> VisualizationSettings:
        old_params_key = self._comparison_params_key() if self.data is not None else None
        current = self.settings.to_dict()
        for key, value in updates.items():
            if key in current:
                current[key] = value
        self.settings = VisualizationSettings.from_dict(current)
        if self.data is not None:
            self._normalize_range_indices()
            if old_params_key != self._comparison_params_key():
                self.clear_comparisons()
        self.save_config()
        return self.settings

    def _comparison_params_key(self) -> tuple:
        end = self.settings.end_index
        if self.data is not None and end is None:
            end = len(self.data)
        return (
            self.get_model_key(self.settings.default_car_model),
            self.get_param_filename(self.settings.default_car_parameters),
            int(self.settings.horizon_steps),
            int(self.settings.steering_delay_steps),
            int(self.settings.acceleration_delay_steps),
            int(self.settings.start_index),
            int(end) if end is not None else -1,
        )

    def _cached_comparison_states(self) -> List[str]:
        if not self.comparison_data_dict:
            return []
        sample = next(iter(self.comparison_data_dict.values()))
        return sorted(sample.keys())

    def _comparison_start_bounds(self) -> tuple:
        """Inclusive min/max comparison start indices for the active data range."""
        if self.data is None:
            return 0, -1
        horizon = self.settings.horizon_steps
        effective_start = self.settings.start_index
        effective_end = (
            self.settings.end_index if self.settings.end_index is not None else len(self.data)
        )
        last_start = effective_end - horizon
        if last_start < effective_start:
            return effective_start, effective_start - 1
        return effective_start, last_start

    def _expected_comparison_indices(self) -> List[int]:
        """Every valid comparison start index in the active data range."""
        min_start, last_start = self._comparison_start_bounds()
        if last_start < min_start:
            return []
        return list(range(min_start, last_start + 1))

    def is_comparison_cache_valid(self) -> bool:
        if not self.comparison_data_dict or self._comparison_cache_key is None:
            return False
        if self._comparison_cache_key != self._comparison_params_key():
            return False
        if self.data is None:
            return False
        expected = self._expected_comparison_indices()
        if not expected:
            return False
        if not set(expected).issubset(self.comparison_data_dict.keys()):
            return False
        available = set(self._physics_state_columns())
        required = available | set(IMUUtilities.IMU_COMPARE_KEYS) | set(
            MotorSensorUtilities.MOTOR_COMPARE_KEYS
        )
        cached_states = set(self._cached_comparison_states())
        return required.issubset(cached_states)

    def get_comparison_cache_info(self) -> Dict[str, Any]:
        expected = self._expected_comparison_indices()
        indices_complete = (
            bool(expected)
            and set(expected).issubset(self.comparison_data_dict.keys())
        )
        valid = self.is_comparison_cache_valid()
        return {
            "valid": valid,
            "states": self._cached_comparison_states() if self.comparison_data_dict else [],
            "indices_count": len(self.comparison_data_dict),
            "expected_count": len(expected),
            "indices_complete": indices_complete,
            "params_key": list(self._comparison_cache_key) if self._comparison_cache_key else None,
        }

    def _normalize_range_indices(self) -> None:
        if self.data is None:
            return
        n = len(self.data)
        start = max(0, min(int(self.settings.start_index), max(0, n - 1)))
        end_raw = self.settings.end_index
        if end_raw is None:
            end = n
        else:
            end = max(start + 1, min(int(end_raw), n))
        self.settings.start_index = start
        self.settings.end_index = end
        self.get_comparison_slider_range()

    # ------------------------------------------------------------------ CSV I/O
    def _resolve_safe_path(self, path: str) -> str:
        if not path:
            raise ValueError("Path is empty")
        raw = path.strip()
        abs_path = os.path.abspath(raw if os.path.isabs(raw) else os.path.join(REPO_ROOT, raw))
        try:
            inside = os.path.commonpath([abs_path, REPO_ROOT]) == os.path.abspath(REPO_ROOT)
        except ValueError:
            inside = False
        if not inside:
            raise ValueError("Path is outside repository root")
        return abs_path

    def browse_csv(self, rel_path: str = "") -> Dict[str, Any]:
        rel_path = (rel_path or "").strip()
        if rel_path and not os.path.isabs(rel_path):
            rel_path = rel_path.strip("/")
        target = self._resolve_safe_path(rel_path) if rel_path else REPO_ROOT
        if not os.path.isdir(target):
            raise ValueError(f"Not a directory: {rel_path or '.'}")

        directories = []
        files = []
        for name in os.listdir(target):
            if name.startswith("."):
                continue
            full = os.path.join(target, name)
            rel = os.path.relpath(full, REPO_ROOT)
            if os.path.isdir(full):
                directories.append({"name": name, "path": rel, "type": "dir"})
            elif name.lower().endswith(".csv"):
                files.append({"name": name, "path": rel, "type": "file"})
        directories.sort(key=lambda entry: entry["name"].lower())
        files.sort(key=lambda entry: entry["name"].lower())

        if os.path.abspath(target) == os.path.abspath(REPO_ROOT):
            current = ""
            parent = ""
        else:
            current = os.path.relpath(target, REPO_ROOT)
            parent = os.path.relpath(os.path.dirname(os.path.abspath(target)), REPO_ROOT)
            if parent in (".", "..") or parent.startswith(".." + os.sep):
                parent = ""
        return {
            "current_path": current,
            "parent_path": parent,
            "roots": BROWSE_ROOTS,
            "entries": directories + files,
        }

    def load_csv_path(self, path: str) -> Dict[str, Any]:
        abs_path = self._resolve_safe_path(path)
        if not os.path.isfile(abs_path):
            raise ValueError(f"File not found: {path}")
        return self._load_csv_from_file(abs_path)

    def load_csv_upload(self, filename: str, content: bytes) -> Dict[str, Any]:
        if len(content) > MAX_UPLOAD_BYTES:
            raise ValueError(f"Upload exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit")
        safe_name = os.path.basename(filename)
        if not safe_name.endswith(".csv"):
            raise ValueError("Only CSV files are supported")
        dest = os.path.join(UPLOADS_DIR, safe_name)
        with open(dest, "wb") as f:
            f.write(content)
        return self._load_csv_from_file(dest)

    def reload_csv(self) -> Dict[str, Any]:
        if not self.settings.csv_file_path or not os.path.isfile(self.settings.csv_file_path):
            raise ValueError("No CSV file loaded")
        return self._load_csv_from_file(self.settings.csv_file_path)

    def _load_csv_from_file(self, abs_path: str) -> Dict[str, Any]:
        self.data = pd.read_csv(abs_path, comment="#")
        self.csv_file_path = abs_path
        self.settings.csv_file_path = abs_path
        self._replay_map_meta = None
        self._replay_map_image_path = None
        self._replay_vo_poses = None
        self._replay_lidar_helper = None
        self._replay_lidar_cols = None
        self._replay_lidar_angles = None
        self._replay_ui_config_cache = None
        self.clear_comparisons()

        selectable = self._selectable_state_names()
        if selectable and self.settings.state_name not in ("", *selectable):
            self.settings.state_name = selectable[0]

        if self.settings.end_index is None:
            self.settings.end_index = len(self.data)

        self.save_config()
        return self.get_session_info()

    # ------------------------------------------------------------------ replay/map
    def _resolve_replay_map(self) -> None:
        if self.data is None:
            raise ValueError("No data loaded")
        if self._replay_map_meta is not None and self._replay_map_image_path is not None:
            return
        if not self.csv_file_path:
            raise ValueError("No CSV file loaded")

        map_render_path, _ = resolve_map_for_recording(self.csv_file_path)
        yaml_path = f"{map_render_path}.yaml"
        if not os.path.isfile(yaml_path):
            raise ValueError(f"Map yaml not found: {yaml_path}")

        with open(yaml_path, "r", encoding="utf-8") as f:
            raw_meta = yaml.safe_load(f) or {}
        if "image" not in raw_meta or "resolution" not in raw_meta or "origin" not in raw_meta:
            raise ValueError(f"Invalid map yaml: {yaml_path}")

        map_meta = scale_map_metadata(raw_meta)
        image_ref = str(raw_meta["image"])
        image_path = (
            image_ref
            if os.path.isabs(image_ref)
            else os.path.join(os.path.dirname(yaml_path), image_ref)
        )
        if not os.path.isfile(image_path):
            raise ValueError(f"Map image not found: {image_path}")

        from PIL import Image

        with Image.open(image_path) as img:
            width, height = img.size

        self._replay_map_meta = {
            "resolution": float(map_meta["resolution"]),
            "origin": [float(map_meta["origin"][0]), float(map_meta["origin"][1])],
            "width": int(width),
            "height": int(height),
        }
        self._replay_map_image_path = image_path

    def _load_replay_virtual_opponents(self) -> Optional[np.ndarray]:
        if self._replay_vo_poses is not None:
            return self._replay_vo_poses
        if not self.csv_file_path:
            return None
        try:
            self._replay_vo_poses = load_virtual_opponent_replay_poses(self.csv_file_path)
        except Exception:
            self._replay_vo_poses = None
        return self._replay_vo_poses

    def _replay_lidar_column_meta(self):
        if getattr(self, "_replay_lidar_cols", None) is not None:
            return self._replay_lidar_cols, self._replay_lidar_angles
        lidar_cols = sorted(
            [c for c in self.data.columns if str(c).startswith("LIDAR_")],
            key=lambda name: int(str(name).split("_", 1)[1]),
        )
        if not lidar_cols:
            self._replay_lidar_cols = []
            self._replay_lidar_angles = None
            return self._replay_lidar_cols, self._replay_lidar_angles
        from utilities.lidar_utils import LidarHelper

        if self._replay_lidar_helper is None:
            self._replay_lidar_helper = LidarHelper()
        indices = np.asarray(
            [int(str(c).split("_", 1)[1]) for c in lidar_cols], dtype=np.int64
        )
        self._replay_lidar_cols = lidar_cols
        self._replay_lidar_angles = self._replay_lidar_helper.all_angles_rad[indices]
        return self._replay_lidar_cols, self._replay_lidar_angles

    def _replay_lidar_points(
        self,
        row,
        pose: Dict[str, float],
        max_points: int = 160,
    ) -> List[List[float]]:
        lidar_cols, angles_all = self._replay_lidar_column_meta()
        if not lidar_cols:
            return []
        try:
            from utilities.lidar_utils import (
                get_points_from_ranges,
                transform_points_from_car_to_global,
            )

            ranges = np.asarray([float(row[c]) for c in lidar_cols], dtype=np.float64)
            valid = np.isfinite(ranges) & (ranges > 0.05) & (ranges < 30.0)
            if not np.any(valid):
                return []
            ranges = ranges[valid]
            angles = angles_all[valid]
            # Uniform decimation before transform keeps JSON/canvas cost bounded.
            if max_points > 0 and ranges.size > max_points:
                step = int(np.ceil(ranges.size / float(max_points)))
                ranges = ranges[::step]
                angles = angles[::step]
            relative = get_points_from_ranges(
                ranges.astype(np.float32), angles.astype(np.float32)
            )
            full_state = np.zeros(len(STATE_VARIABLES), dtype=np.float32)
            full_state[self.state_indices["pose_x"]] = pose["x"]
            full_state[self.state_indices["pose_y"]] = pose["y"]
            full_state[self.state_indices["pose_theta"]] = pose["theta"]
            full_state[self.state_indices["pose_theta_cos"]] = float(np.cos(pose["theta"]))
            full_state[self.state_indices["pose_theta_sin"]] = float(np.sin(pose["theta"]))
            world = transform_points_from_car_to_global(full_state, relative)
            return np.asarray(world, dtype=np.float64).tolist()
        except Exception:
            return []

    def _replay_overlay_for_index(self, idx: int, pose: Dict[str, float]) -> Dict[str, Any]:
        row = self.data.iloc[idx]
        overlay: Dict[str, Any] = {}

        next_waypoints = next_waypoints_from_recording_row(row)
        if next_waypoints is not None:
            overlay["next_waypoints"] = next_waypoints.tolist()

        vo_poses = self._load_replay_virtual_opponents()
        if vo_poses is not None and idx < len(vo_poses):
            vo_list = []
            for slot_idx in range(vo_poses.shape[1]):
                slot_pose = vo_poses[idx, slot_idx]
                if not np.isfinite(slot_pose[0]):
                    continue
                vo_list.append(
                    [
                        float(slot_pose[0]),
                        float(slot_pose[1]),
                        float(slot_pose[2]),
                    ]
                )
            if vo_list:
                overlay["virtual_opponents"] = vo_list
                try:
                    from utilities.virtual_opponents import get_virtual_opponent_dimensions

                    length_m, width_m = get_virtual_opponent_dimensions()
                    overlay["virtual_opponent_size"] = [float(width_m), float(length_m)]
                except Exception:
                    pass

        lidar_pts = self._replay_lidar_points(row, pose)
        if lidar_pts:
            overlay["lidar_border_points"] = lidar_pts

        return overlay

    def get_replay_ui_config(self) -> Dict[str, Any]:
        if self._replay_ui_config_cache is not None:
            return dict(self._replay_ui_config_cache)
        car_length = 0.58
        car_width = 0.31
        try:
            vehicle_params = VehicleParameters(self.settings.default_car_parameters)
            car_length = float(vehicle_params.length)
            car_width = float(vehicle_params.width)
        except Exception:
            pass
        self._replay_ui_config_cache = {
            "car_length": car_length,
            "car_width": car_width,
        }
        return dict(self._replay_ui_config_cache)

    def get_replay_track(self, columns: Optional[List[str]] = None) -> Dict[str, Any]:
        """Full scrubbable trajectory + selected series for client-side playback."""
        if self.data is None:
            raise ValueError("No data loaded")
        n = len(self.data)
        if n == 0:
            raise ValueError("Loaded CSV has no rows")

        if self.time_column in self.data.columns:
            times = self.data[self.time_column].to_numpy(dtype=np.float64).tolist()
        else:
            times = np.arange(n, dtype=np.float64).tolist()

        pose_x = (
            self.data["pose_x"].to_numpy(dtype=np.float64).tolist()
            if "pose_x" in self.data.columns
            else [0.0] * n
        )
        pose_y = (
            self.data["pose_y"].to_numpy(dtype=np.float64).tolist()
            if "pose_y" in self.data.columns
            else [0.0] * n
        )
        pose_theta = (
            self.data["pose_theta"].to_numpy(dtype=np.float64).tolist()
            if "pose_theta" in self.data.columns
            else [0.0] * n
        )

        series: Dict[str, List[float]] = {}
        preferred = [
            "pose_x",
            "pose_y",
            "pose_theta",
            "linear_vel_x",
            "angular_vel_z",
            "angular_control_executed",
            "translational_control_executed",
            "angular_control",
            "translational_control",
            getattr(self.settings, "state_name", None),
        ]
        for col in preferred:
            if col and col in self.data.columns and col not in series:
                series[col] = self.data[col].to_numpy(dtype=np.float64).tolist()
        # Keep payload bounded: don't dump all CSV columns.
        for col in list(self.settings.selected_other_data or []) + list(columns or []):
            if col in self.data.columns and col not in series:
                series[col] = self.data[col].to_numpy(dtype=np.float64).tolist()

        ui = self.get_replay_ui_config()
        return {
            "row_count": n,
            "timestep": self.get_timestep(),
            "time": times,
            "pose_x": pose_x,
            "pose_y": pose_y,
            "pose_theta": pose_theta,
            "series": series,
            "car_length": ui["car_length"],
            "car_width": ui["car_width"],
            "columns": list(self.data.columns),
        }

    def get_replay_frame(self, index: int, include_heavy: bool = True) -> Dict[str, Any]:
        """Lightweight per-index overlays for playback (lidar/waypoints/opponents)."""
        if self.data is None:
            raise ValueError("No data loaded")
        n = len(self.data)
        if n == 0:
            raise ValueError("Loaded CSV has no rows")
        idx = max(0, min(int(index), n - 1))

        if "pose_x" in self.data.columns:
            pose = {
                "x": float(self.data["pose_x"].iloc[idx]),
                "y": float(self.data["pose_y"].iloc[idx]) if "pose_y" in self.data.columns else 0.0,
                "theta": float(self.data["pose_theta"].iloc[idx])
                if "pose_theta" in self.data.columns
                else 0.0,
            }
        else:
            state = np.asarray(self.extract_initial_state_at_index(idx), dtype=np.float64)
            pose = {
                "x": float(state[self.state_indices["pose_x"]]),
                "y": float(state[self.state_indices["pose_y"]]),
                "theta": float(state[self.state_indices["pose_theta"]]),
            }

        overlay: Dict[str, Any] = {}
        if include_heavy:
            overlay = self._replay_overlay_for_index(idx, pose)
        else:
            row = self.data.iloc[idx]
            next_waypoints = next_waypoints_from_recording_row(row)
            if next_waypoints is not None:
                overlay["next_waypoints"] = next_waypoints.tolist()
            vo_poses = self._load_replay_virtual_opponents()
            if vo_poses is not None and idx < len(vo_poses):
                vo_list = []
                for slot_idx in range(vo_poses.shape[1]):
                    slot_pose = vo_poses[idx, slot_idx]
                    if not np.isfinite(slot_pose[0]):
                        continue
                    vo_list.append(
                        [float(slot_pose[0]), float(slot_pose[1]), float(slot_pose[2])]
                    )
                if vo_list:
                    overlay["virtual_opponents"] = vo_list

        selected_time = (
            float(self.data[self.time_column].iloc[idx])
            if self.time_column in self.data.columns
            else float(idx)
        )
        return {
            "index": idx,
            "selected_time": selected_time,
            "pose": pose,
            "web_overlay": overlay,
        }

    def get_replay_map_info(self) -> Dict[str, Any]:
        self._resolve_replay_map()
        return {
            **dict(self._replay_map_meta or {}),
            "has_map": self._replay_map_image_path is not None,
        }

    def get_replay_map_image_path(self) -> str:
        self._resolve_replay_map()
        if not self._replay_map_image_path:
            raise ValueError("Replay map image not available")
        return self._replay_map_image_path

    def get_replay_snapshot(
        self,
        index: int,
        half_window: int,
        columns: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        if self.data is None:
            raise ValueError("No data loaded")
        n = len(self.data)
        if n == 0:
            raise ValueError("Loaded CSV has no rows")

        idx = max(0, min(int(index), n - 1))
        half = max(5, min(int(half_window), 5000))
        start = max(0, idx - half)
        end = min(n, idx + half + 1)

        state = np.asarray(self.extract_initial_state_at_index(idx), dtype=np.float64)
        pose = {
            "x": float(state[self.state_indices["pose_x"]]),
            "y": float(state[self.state_indices["pose_y"]]),
            "theta": float(state[self.state_indices["pose_theta"]]),
        }

        selected_cols = columns or []
        if not selected_cols:
            selected_cols = ["pose_x", "pose_y"]
        valid_cols = [c for c in selected_cols if c in self.data.columns]
        if not valid_cols:
            raise ValueError("No valid replay columns selected")

        if self.time_column in self.data.columns:
            time_vals = (
                self.data[self.time_column].iloc[start:end].to_numpy(dtype=np.float64).tolist()
            )
            selected_time = float(self.data[self.time_column].iloc[idx])
        else:
            time_vals = np.arange(start, end, dtype=np.float64).tolist()
            selected_time = float(idx)

        series: Dict[str, List[float]] = {}
        for col in valid_cols:
            series[col] = self.data[col].iloc[start:end].to_numpy(dtype=np.float64).tolist()

        window_positions = []
        if "pose_x" in self.data.columns and "pose_y" in self.data.columns:
            px = self.data["pose_x"].iloc[start:end].to_numpy(dtype=np.float64)
            py = self.data["pose_y"].iloc[start:end].to_numpy(dtype=np.float64)
            window_positions = np.column_stack([px, py]).tolist()

        overlay = self._replay_overlay_for_index(idx, pose)
        ui = self.get_replay_ui_config()

        return {
            "index": idx,
            "row_count": n,
            "selected_time": selected_time,
            "pose": pose,
            "poses": [[pose["x"], pose["y"], pose["theta"]]],
            "ego_idx": 0,
            "web_overlay": overlay,
            "car_length": ui["car_length"],
            "car_width": ui["car_width"],
            "window": {
                "start_index": start,
                "end_index": end,
                "selected_offset": idx - start,
                "indices": list(range(start, end)),
                "time": time_vals,
                "series": series,
                "positions": window_positions,
            },
        }

    def get_session_info(self) -> Dict[str, Any]:
        data = self.data
        return {
            "csv_file_path": self.settings.csv_file_path,
            "filename": os.path.basename(self.settings.csv_file_path)
            if self.settings.csv_file_path
            else None,
            "row_count": len(data) if data is not None else 0,
            "columns": list(data.columns) if data is not None else [],
            "available_states": self._selectable_state_names() if data is not None else [],
            "settings": self.settings.to_dict(),
            "comparison_slider": self.get_comparison_slider_range(),
            "comparison_indices": sorted(self.comparison_data_dict.keys()),
            "comparison_cache": self.get_comparison_cache_info(),
            "timestep": self.get_timestep() if data is not None else 0.04,
        }

    def _try_load_config_csv(self) -> None:
        path = self.settings.csv_file_path
        if path and os.path.isfile(path):
            try:
                self._load_csv_from_file(path)
                print(f"Loaded CSV from config: {path}")
            except Exception as exc:
                print(f"Could not auto-load CSV from config: {exc}")

    # ------------------------------------------------------------------ options
    def get_options(self) -> Dict[str, Any]:
        return {
            "models": [{"key": k, "label": v} for k, v in AVAILABLE_MODELS.items()],
            "car_parameters": list(self.available_car_params.values()),
            "state_columns": list(self.state_columns),
            "control_columns": list(self.control_columns),
        }

    def get_param_filename(self, display_name: str) -> str:
        return self.get_car_parameters_filename(display_name)

    # ------------------------------------------------------------------ comparison
    def get_comparison_slider_range(self) -> Dict[str, int]:
        if self.data is None:
            return {"min": 0, "max": 0}
        min_start, last_start = self._comparison_start_bounds()
        if last_start < min_start:
            return {"min": min_start, "max": min_start}
        comp_idx = self.settings.comparison_start_index
        comp_idx = max(min_start, min(comp_idx, last_start))
        self.settings.comparison_start_index = comp_idx
        return {"min": min_start, "max": last_start}

    def _get_delays(self) -> tuple:
        return (
            max(0, int(self.settings.steering_delay_steps)),
            max(0, int(self.settings.acceleration_delay_steps)),
        )

    def run_single_comparison(self, start_index: Optional[int] = None) -> Dict[str, Any]:
        if self.data is None:
            raise ValueError("No data loaded")
        horizon = self.settings.horizon_steps
        if horizon <= 0:
            raise ValueError("Horizon must be positive")

        idx = start_index if start_index is not None else self.settings.comparison_start_index
        model_key = self.get_model_key(self.settings.default_car_model)
        param_file = self.get_param_filename(self.settings.default_car_parameters)
        steering_delay, acceleration_delay = self._get_delays()

        result = self.run_single_comparison_at_index(
            idx, model_key, param_file, horizon, steering_delay, acceleration_delay
        )
        if result is None:
            raise RuntimeError(f"Comparison failed at index {idx}")

        self.comparison_data_dict[idx] = result
        self._invalidate_plot_bundle_cache()
        return {"start_index": idx, "horizon": horizon, "states": list(result.keys())}

    def start_full_comparison(self, force: bool = False) -> str:
        if self.data is None:
            raise ValueError("No data loaded")

        if not force and self.is_comparison_cache_valid():
            job_id = str(uuid.uuid4())
            with self._jobs_lock:
                self._jobs[job_id] = ComparisonJob(
                    job_id=job_id,
                    status="completed",
                    total=1,
                    current=1,
                    message="Using cached comparisons (all states ready)",
                )
            return job_id

        start_indices = self._expected_comparison_indices()
        if not start_indices:
            raise ValueError("Horizon is larger than available data in current range")

        job_id = str(uuid.uuid4())
        job = ComparisonJob(job_id=job_id, status="running", total=len(start_indices))
        with self._jobs_lock:
            self._jobs[job_id] = job

        thread = threading.Thread(
            target=self._run_full_comparison_job,
            args=(job_id, start_indices),
            daemon=True,
        )
        thread.start()
        return job_id

    def _run_full_comparison_job(self, job_id: str, start_indices: List[int]) -> None:
        self.reload_car_models()
        self.comparison_data_dict = {}
        model_key = self.get_model_key(self.settings.default_car_model)
        param_file = self.get_param_filename(self.settings.default_car_parameters)
        self.invalidate_car_parameters_cache(param_file)
        horizon = self.settings.horizon_steps
        steering_delay, acceleration_delay = self._get_delays()

        car_params = self.load_car_parameters(param_file)
        if car_params is None:
            with self._jobs_lock:
                job = self._jobs.get(job_id)
                if job:
                    job.status = "failed"
                    job.error = f"Failed to load car parameters from {param_file}"
            return

        imu_sim = self.get_imu_simulator(param_file)
        if model_key in self.car_models:
            self.car_models[model_key].car_params = jnp.array(car_params)

        successful = 0
        for i, start_idx in enumerate(start_indices):
            with self._jobs_lock:
                job = self._jobs.get(job_id)
                if job:
                    job.current = i
                    job.message = (
                        f"Computing prediction {i + 1}/{len(start_indices)} (index {start_idx})"
                    )

            result = self.run_single_comparison_at_index(
                start_idx,
                model_key,
                param_file,
                horizon,
                steering_delay,
                acceleration_delay,
                car_params=car_params,
                imu_sim=imu_sim,
            )
            if result is not None:
                self.comparison_data_dict[start_idx] = result
                successful += 1

        slider = self.get_comparison_slider_range()
        if self.comparison_data_dict:
            valid = [
                idx for idx in self.comparison_data_dict if slider["min"] <= idx <= slider["max"]
            ]
            if valid:
                self.settings.comparison_start_index = min(valid)
            else:
                self.settings.comparison_start_index = slider["min"]
            self.settings.enable_comparison = True
            self.save_config()

        with self._jobs_lock:
            job = self._jobs.get(job_id)
            if job:
                if successful == 0:
                    job.status = "failed"
                    job.error = "No successful comparisons computed"
                else:
                    job.status = "completed"
                    job.current = job.total
                    job.message = f"Completed {successful}/{len(start_indices)} comparisons"
                    self._comparison_cache_key = self._comparison_params_key()
                    self._invalidate_plot_bundle_cache()

    def get_job_status(self, job_id: str) -> Dict[str, Any]:
        with self._jobs_lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise ValueError("Job not found")
            return {
                "job_id": job.job_id,
                "status": job.status,
                "current": job.current,
                "total": job.total,
                "message": job.message,
                "error": job.error,
                "comparison_indices": sorted(self.comparison_data_dict.keys()),
            }

    def clear_comparisons(self) -> None:
        self.comparison_data_dict = {}
        self._comparison_cache_key = None
        self._invalidate_plot_bundle_cache()

    def _invalidate_plot_bundle_cache(self) -> None:
        self._plot_bundle_cache = None
        self._plot_bundle_key = None

    def _plot_bundle_cache_key(self) -> tuple:
        end = self.settings.end_index
        if self.data is not None and end is None:
            end = len(self.data)
        return (
            int(self.settings.start_index),
            int(end) if end is not None else -1,
            bool(self.settings.show_controls),
            tuple(self.settings.selected_other_data),
            len(self.comparison_data_dict),
            self._comparison_cache_key,
        )

    # ------------------------------------------------------------------ plot data
    def _get_time_slice(self, start_idx: int, end_idx: int) -> np.ndarray:
        if self.time_column in self.data.columns:
            return self.data[self.time_column].iloc[start_idx:end_idx].to_numpy()
        return np.arange(start_idx, end_idx, dtype=float)

    def _get_comp_time(self, comp_start_idx: int, horizon: int) -> np.ndarray:
        if self.time_column in self.data.columns:
            if comp_start_idx + horizon <= len(self.data):
                return self.data[self.time_column].iloc[
                    comp_start_idx : comp_start_idx + horizon
                ].to_numpy()
            available = self.data[self.time_column].iloc[comp_start_idx:].to_numpy()
            dt = self.get_timestep()
            missing = horizon - len(available)
            if len(available) > 0 and missing > 0:
                extra = np.arange(1, missing + 1) * dt + available[-1]
                return np.concatenate([available, extra])
            if len(available) == 0:
                return np.arange(comp_start_idx, comp_start_idx + horizon) * dt
            return available
        dt = self.get_timestep()
        return np.arange(comp_start_idx, comp_start_idx + horizon) * dt

    def _compute_delta(self, values: np.ndarray, state_name: str) -> np.ndarray:
        if len(values) <= 1:
            return np.array([])
        if state_name == "pose_theta":
            delta_raw = np.diff(values)
            return np.arctan2(np.sin(delta_raw), np.cos(delta_raw))
        return np.diff(values)

    def _physics_state_columns(self) -> List[str]:
        if self.data is None:
            return []
        return [col for col in self.state_columns if col in self.data.columns]

    def _selectable_state_names(self) -> List[str]:
        """Physics states from CSV plus IMU channels (compared like other states)."""
        names = list(self._physics_state_columns())
        for imu_key in IMUUtilities.IMU_COMPARE_KEYS:
            if imu_key not in names:
                names.append(imu_key)
        for motor_key in MotorSensorUtilities.MOTOR_COMPARE_KEYS:
            if motor_key not in names:
                names.append(motor_key)
        return names

    def _states_matrix_from_dataframe(self, start_idx: int, end_idx: int) -> np.ndarray:
        n = end_idx - start_idx
        states = np.zeros((n, len(STATE_VARIABLES)), dtype=np.float64)
        for col_name, idx in self.state_indices.items():
            if col_name in self.data.columns:
                states[:, idx] = (
                    self.data[col_name].iloc[start_idx:end_idx].to_numpy(dtype=np.float64)
                )
        return states

    def _imu_ground_truth_from_states(self, start_idx: int, end_idx: int) -> Dict[str, List[float]]:
        dt = self.get_timestep()
        states = self._states_matrix_from_dataframe(start_idx, end_idx)
        prime_state = None
        if start_idx > 0:
            prime_state = self.extract_initial_state_at_index(start_idx - 1)
        param_file = self.get_param_filename(self.settings.default_car_parameters)
        return IMUUtilities.simulate_imu_series(
            states,
            dt,
            prime_state=prime_state,
            car_parameter_file=param_file,
            imu_sim=self.get_imu_simulator(param_file),
        )

    def _motor_ground_truth_from_states(self, start_idx: int, end_idx: int) -> Dict[str, List[float]]:
        dt = self.get_timestep()
        states = self._states_matrix_from_dataframe(start_idx, end_idx)
        controls = MotorSensorUtilities.control_sequence_from_dataframe(
            self.data, start_idx, end_idx - start_idx
        )
        prime_state = None
        if start_idx > 0:
            prime_state = self.extract_initial_state_at_index(start_idx - 1)
        param_file = self.get_param_filename(self.settings.default_car_parameters)
        return MotorSensorUtilities.simulate_motor_series(
            states,
            controls,
            dt,
            prime_state=prime_state,
            car_parameter_file=param_file,
        )

    def _ground_truth_series(self, column_name: str, start_idx: int, end_idx: int) -> np.ndarray:
        if IMUUtilities.is_imu_channel(column_name):
            simulated = self._imu_ground_truth_from_states(start_idx, end_idx)
            return IMUUtilities.ground_truth_imu_series(
                self.data, column_name, start_idx, end_idx, simulated=simulated
            )
        if MotorSensorUtilities.is_motor_channel(column_name):
            simulated = self._motor_ground_truth_from_states(start_idx, end_idx)
            return MotorSensorUtilities.ground_truth_motor_series(
                self.data, column_name, start_idx, end_idx, simulated=simulated
            )
        if column_name in self.data.columns:
            return self.data[column_name].iloc[start_idx:end_idx].to_numpy(dtype=np.float64)
        raise ValueError(f"Invalid state selection: {column_name}")

    def _plot_slice_context(self) -> tuple:
        if self.data is None:
            raise ValueError("No data loaded")
        start_idx = self.settings.start_index
        end_idx = (
            self.settings.end_index if self.settings.end_index is not None else len(self.data)
        )
        time_data = self._get_time_slice(start_idx, end_idx)
        state_cols = self._selectable_state_names()
        return start_idx, end_idx, time_data, state_cols

    def _plot_shared_columns(self, start_idx: int, end_idx: int) -> Dict[str, Any]:
        other_data: Dict[str, List[float]] = {}
        for col in self.settings.selected_other_data:
            if col in self.data.columns:
                other_data[col] = (
                    self.data[col].iloc[start_idx:end_idx].to_numpy().tolist()
                )

        controls: Dict[str, List[float]] = {}
        if self.settings.show_controls:
            for col in self.get_resolved_control_columns():
                controls[col] = (
                    self.data[col].iloc[start_idx:end_idx].to_numpy().tolist()
                )
        return {"other_data": other_data, "controls": controls}

    def _prediction_entries_for_state(
        self,
        state_name: str,
        start_idx: int,
        end_idx: int,
        include_delta: bool,
    ) -> List[Dict[str, Any]]:
        if not self.settings.enable_comparison or not self.comparison_data_dict:
            return []

        if self.settings.show_all_comparisons:
            comp_items = [
                (idx, data)
                for idx, data in self.comparison_data_dict.items()
                if start_idx <= idx < end_idx and state_name in data
            ]
        else:
            comp_idx = self.settings.comparison_start_index
            if (
                comp_idx in self.comparison_data_dict
                and state_name in self.comparison_data_dict[comp_idx]
            ):
                comp_items = [(comp_idx, self.comparison_data_dict[comp_idx])]
            else:
                comp_items = []

        entries: List[Dict[str, Any]] = []
        for comp_idx, comp_data in comp_items:
            pred = np.array(comp_data[state_name])
            comp_time = self._get_comp_time(comp_idx, len(pred))
            pred_entry: Dict[str, Any] = {
                "start_index": comp_idx,
                "time": comp_time.tolist(),
                "values": pred.tolist(),
            }
            if include_delta and len(pred) > 1:
                delta_pred = self._compute_delta(pred, state_name)
                pred_entry["delta"] = {
                    "time": comp_time[:-1].tolist(),
                    "values": delta_pred.tolist(),
                }
            entries.append(pred_entry)
        return entries

    def get_plot_bundle(self) -> Dict[str, Any]:
        """All states + cached predictions in one payload for client-side state switching."""
        cache_key = self._plot_bundle_cache_key()
        if self._plot_bundle_cache is not None and self._plot_bundle_key == cache_key:
            return self._plot_bundle_cache

        start_idx, end_idx, time_data, state_cols = self._plot_slice_context()
        shared = self._plot_shared_columns(start_idx, end_idx)

        imu_simulated = self._imu_ground_truth_from_states(start_idx, end_idx)
        motor_simulated = self._motor_ground_truth_from_states(start_idx, end_idx)
        ground_truth: Dict[str, List[float]] = {}
        for col in state_cols:
            if IMUUtilities.is_imu_channel(col):
                series = IMUUtilities.ground_truth_imu_series(
                    self.data, col, start_idx, end_idx, simulated=imu_simulated
                )
            elif MotorSensorUtilities.is_motor_channel(col):
                series = MotorSensorUtilities.ground_truth_motor_series(
                    self.data, col, start_idx, end_idx, simulated=motor_simulated
                )
            elif col in self.data.columns:
                series = self.data[col].iloc[start_idx:end_idx].to_numpy(dtype=np.float64)
            else:
                continue
            ground_truth[col] = series.tolist()

        predictions: List[Dict[str, Any]] = []
        if self.comparison_data_dict:
            for comp_idx, comp_data in self.comparison_data_dict.items():
                if comp_idx < start_idx or comp_idx >= end_idx:
                    continue
                states_out: Dict[str, List[float]] = {}
                for state_name in state_cols:
                    if state_name in comp_data:
                        states_out[state_name] = np.asarray(comp_data[state_name]).tolist()
                if not states_out:
                    continue
                horizon = len(next(iter(states_out.values())))
                comp_time = self._get_comp_time(comp_idx, horizon)
                predictions.append({
                    "start_index": comp_idx,
                    "time": comp_time.tolist(),
                    "states": states_out,
                })

        bundle = {
            "time": time_data.tolist(),
            "start_index": start_idx,
            "end_index": end_idx,
            "state_names": state_cols,
            "ground_truth": ground_truth,
            "predictions": predictions,
            **shared,
        }
        self._plot_bundle_cache = bundle
        self._plot_bundle_key = cache_key
        return bundle

    def get_plot_data(self) -> Dict[str, Any]:
        if self.data is None:
            raise ValueError("No data loaded")

        start_idx, end_idx, time_data, _ = self._plot_slice_context()
        shared = self._plot_shared_columns(start_idx, end_idx)
        state_name = self.settings.state_name

        if not state_name:
            return {
                "state_name": "",
                "time": time_data.tolist(),
                "ground_truth": [],
                "predictions": [],
                "other_data": shared["other_data"],
                "controls": shared["controls"],
                "delta": {},
            }

        if state_name not in self._selectable_state_names():
            raise ValueError("Invalid state selection")

        state_data = self._ground_truth_series(state_name, start_idx, end_idx)

        result: Dict[str, Any] = {
            "state_name": state_name,
            "time": time_data.tolist(),
            "ground_truth": state_data.tolist(),
            "predictions": self._prediction_entries_for_state(
                state_name, start_idx, end_idx, self.settings.show_delta_state
            ),
            "other_data": shared["other_data"],
            "controls": shared["controls"],
            "delta": {},
        }

        if self.settings.show_delta_state:
            delta_col = f"delta_state_{state_name}"
            if delta_col in self.data.columns:
                delta_gt = self.data[delta_col].iloc[start_idx : end_idx - 1].to_numpy()
            else:
                delta_gt = self._compute_delta(state_data, state_name)
            delta_time = time_data[:-1] if len(time_data) > 1 else np.array([])
            result["delta"]["ground_truth"] = {
                "time": delta_time.tolist(),
                "values": delta_gt.tolist(),
            }

        return result

    # ------------------------------------------------------------------ metrics
    def get_metrics(self) -> Optional[Dict[str, float]]:
        if not self.settings.show_metrics or self.data is None:
            return None

        state_name = self.settings.state_name
        if not state_name or state_name not in self._selectable_state_names():
            return None
        if not self.comparison_data_dict:
            return None

        start_idx = self.settings.start_index
        end_idx = (
            self.settings.end_index if self.settings.end_index is not None else len(self.data)
        )

        all_predictions: List[float] = []
        all_ground_truth: List[float] = []

        if self.settings.show_all_comparisons:
            comp_items = self.comparison_data_dict.items()
        else:
            comp_idx = self.settings.comparison_start_index
            if comp_idx in self.comparison_data_dict:
                comp_items = [(comp_idx, self.comparison_data_dict[comp_idx])]
            else:
                return None

        for comp_start_idx, comparison_data in comp_items:
            if self.settings.show_all_comparisons and (
                comp_start_idx < start_idx or comp_start_idx >= end_idx
            ):
                continue
            if state_name not in comparison_data:
                continue
            prediction = np.array(comparison_data[state_name])
            pred_end = min(comp_start_idx + len(prediction), end_idx)
            gt_slice = self._ground_truth_series(state_name, comp_start_idx, pred_end)
            min_len = min(len(prediction), len(gt_slice))
            all_predictions.extend(prediction[:min_len].tolist())
            all_ground_truth.extend(gt_slice[:min_len].tolist())

        if not all_predictions:
            return None

        pred_data = np.array(all_predictions)
        gt_data = np.array(all_ground_truth)
        error = pred_data - gt_data
        return {
            "mean_error": float(np.mean(np.abs(error))),
            "max_error": float(np.max(np.abs(error))),
            "error_std": float(np.std(error)),
            "rmse": float(np.sqrt(np.mean(error**2))),
        }
