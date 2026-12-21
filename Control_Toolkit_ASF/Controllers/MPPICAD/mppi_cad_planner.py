"""MPPI in C over Pacejka + a CAD residual trained live (CONTROLLER = 'mppi-cad').

The MPPI is mppi-lite-jax (MPPILite/mppi_lite_jax_planner.py: same sampling, cost function, weights, horizon, delay
handling and Pacejka model) in C (c/mppi.c, vectorized over 16 rollouts, OpenMP threads); check.py compares the
two. On top, the rollouts add a CAD (Convex Attention Dynamics) correction after every Pacejka step (c/cad.h), fitted
live on the car's observed transitions by a background thread (cad.py) and published to C after every fit. Before
the first fit the rollouts use Pacejka alone. Settings: MPPI_CAD_* in utilities/Settings.py.

The C library is compiled with gcc on first use (and again when a source file or the flags change).
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import time

import numpy as np

from Control_Toolkit_ASF.Controllers import template_planner
from Control_Toolkit_ASF.Controllers.MPPILite.mppi_lite_jax_planner import DEFAULT_COST_WEIGHTS
from utilities.car_files.vehicle_parameters import VehicleParameters
from utilities.render_utilities import RenderUtils
from utilities.Settings import Settings
from utilities.waypoint_utils import WaypointUtils

_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "c")
_SRCS = [os.path.join(_DIR, f) for f in ("mppi.c", "vecmath.h", "cad.h")]
_LIB = os.path.join(_DIR, "libmppicad.so")
CFLAGS = ["-O3", "-march=native", "-ffp-contract=fast", "-fno-math-errno", "-fno-trapping-math", "-fopenmp", "-fPIC", "-shared"]
STATE_DIM = 10
NWP = 30            # waypoints the C cost reads (Settings.LOOK_AHEAD_STEPS)
WEIGHT_ORDER = ("lateral", "heading", "speed", "speed_factor", "progress", "border", "border_margin", "wall",
                "wall_margin", "crash", "crash_margin", "angular_control", "translational_control",
                "angular_smoothness", "translational_smoothness", "terminal_lateral", "terminal_heading",
                "terminal_speed", "terminal_speed_factor", "terminal_heading_bound", "terminal_max_heading",
                "temperature")


def load_lib() -> ctypes.CDLL:
    stamp = _LIB + ".flags"
    flags = " ".join(CFLAGS)
    stale = (not os.path.exists(_LIB) or os.path.getmtime(_LIB) < max(os.path.getmtime(f) for f in _SRCS)
             or not os.path.exists(stamp) or open(stamp).read() != flags)
    if stale:
        tmp = _LIB + f".{os.getpid()}.tmp"
        subprocess.run(["gcc", *CFLAGS, "-o", tmp, _SRCS[0], "-lm", "-lpthread"], check=True)
        os.replace(tmp, _LIB)
        with open(stamp, "w") as f:
            f.write(flags)
    lib = ctypes.CDLL(_LIB)
    P, I, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    sig = {"mppi_create": ([P] * 5, P), "mppi_free": ([P], None), "mppi_reset": ([P], None),
           "mppi_step": ([P] * 5, None), "mppi_display": ([P], P), "mppi_optimal": ([P], P), "mppi_plan": ([P], P),
           "mppi_test_sync": ([P] * 3, None), "mppi_cad_init": ([P, I], None), "mppi_cad_enable": ([P, I], None),
           "mppi_cad_publish": ([P, P, F] + [P] * 11, I), "mppi_set_history": ([P] * 3, None),
           "mppi_model_step": ([P] * 4, None), "mppi_cad_predict": ([P, I, P, P], I), "mppi_test_rollout": ([P] * 5, None)}
    for name, (args, res) in sig.items():
        getattr(lib, name).argtypes = args
        getattr(lib, name).restype = res
    return lib


def ptr(a: np.ndarray):
    assert a.flags["C_CONTIGUOUS"], "arrays passed to C must be contiguous"
    return a.ctypes.data_as(ctypes.c_void_p)


class MPPICADPlanner(template_planner):
    def __init__(self, cad=None):
        super().__init__()
        print("Loading MPPI (C) + CAD planner")
        self.render_utils = RenderUtils()
        self.waypoint_utils = WaypointUtils()
        self.dt = Settings.TIMESTEP_CONTROL
        self.batch_size = int(Settings.MPPI_CAD_ROLLOUTS)
        self.horizon = 35
        self.intermediate_steps = 2
        self.noise_std = (0.1, 0.6)
        self.delay_steps = int(round(Settings.CONTROL_DELAY / self.dt))
        self.threads = int(Settings.MPPI_CAD_THREADS)
        cp = VehicleParameters(Settings.CONTROLLER_CAR_PARAMETER_FILE).to_np_array().astype(np.float32)
        if Settings.FRICTION_FOR_CONTROLLER is not None:
            cp[0] = Settings.FRICTION_FOR_CONTROLLER
        vp = VehicleParameters(Settings.CONTROLLER_CAR_PARAMETER_FILE)
        mu = float(cp[0])
        steering_limit = vp.s_max / vp.steering_multiplier
        accel_limit = min(vp.a_max, mu * vp.g) / vp.accel_multiplier
        brake_limit = max(vp.a_min, -mu * vp.g) / vp.brake_multiplier
        self.control_limits = np.array([[-steering_limit, brake_limit], [steering_limit, accel_limit]], np.float32)
        import jax
        from Control_Toolkit_ASF.Controllers.MPPILite.shared_cost_jax import load_wall_map
        wm = load_wall_map(vp.length, vp.width, jax.devices("cpu")[0])
        grid = np.ascontiguousarray(np.asarray(wm["distance"]), dtype=np.float32)
        corners = np.asarray(wm["corners"], np.float32)
        lim = self.control_limits
        flt = np.array([self.dt / self.intermediate_steps, self.noise_std[0], self.noise_std[1], lim[0, 0], lim[0, 1],
                        lim[1, 0], lim[1, 1], *np.asarray(wm["origin"]).tolist(), *np.asarray(wm["rotation"]).tolist(),
                        float(wm["resolution"]), *corners.reshape(-1).tolist()], np.float32)
        self.display_rollouts = 20
        ints = np.array([self.batch_size, self.horizon, self.delay_steps, self.intermediate_steps, self.threads,
                         grid.shape[1], grid.shape[0], self.display_rollouts, 0], np.int32)
        weights = np.array([DEFAULT_COST_WEIGHTS[k] for k in WEIGHT_ORDER], np.float32)
        self._keep = {"ints": ints, "flt": flt, "cp": np.ascontiguousarray(cp), "w": weights, "grid": grid}
        self._lib = load_lib()
        self._ctl = self._lib.mppi_create(*[ptr(self._keep[k]) for k in ("ints", "flt", "cp", "w", "grid")])
        f32 = ctypes.POINTER(ctypes.c_float)
        self._display = np.ctypeslib.as_array(ctypes.cast(self._lib.mppi_display(self._ctl), f32),
                                              shape=(self.display_rollouts, self.horizon, STATE_DIM))
        self._optimal = np.ctypeslib.as_array(ctypes.cast(self._lib.mppi_optimal(self._ctl), f32), shape=(self.horizon, STATE_DIM))
        self._plan = np.ctypeslib.as_array(ctypes.cast(self._lib.mppi_plan(self._ctl), f32), shape=(self.horizon, 2))
        self._command = np.zeros(2, np.float32)
        self.cad_on = Settings.MPPI_CAD_ENABLED if cad is None else cad
        self.trainer = None
        if self.cad_on:
            from Control_Toolkit_ASF.Controllers.MPPICAD.cad import LiveTrainer
            max_mem = int(Settings.MPPI_CAD_MAX_MEMORY)
            self._lib.mppi_cad_init(self._ctl, max_mem)
            self._lib.mppi_cad_enable(self._ctl, 1)
            mem = Settings.MPPI_CAD_MEMORY
            self.cad_memory = (self._calibrate_memory(float(Settings.MPPI_CAD_STEP_BUDGET_MS), max_mem) if str(mem) == "auto"
                               else min(int(mem), max_mem))
            print(f"[CAD] memory {self.cad_memory} transitions", flush=True)
            kw = dict(memory=self.cad_memory, min_transitions=Settings.MPPI_CAD_MIN_TRANSITIONS,
                      refit_every=Settings.MPPI_CAD_REFIT_EVERY, steps=Settings.MPPI_CAD_STEPS,
                      patience=Settings.MPPI_CAD_PATIENCE)
            if Settings.MPPI_CAD_TRAINER == "server":      # fitted on the training server, models streamed back
                from Control_Toolkit_ASF.Controllers.MPPICAD.remote import RemoteTrainer
                self.trainer = RemoteTrainer(self._publish, Settings.MPPI_CAD_SERVER_HOST, Settings.MPPI_CAD_SERVER_PORT,
                                             train_set=Settings.MPPI_CAD_SERVER_TRAIN_SET or self.cad_memory, **kw)
            else:                                          # fitted here, in a background thread
                self.trainer = LiveTrainer(self._publish, threads=Settings.MPPI_CAD_TRAIN_THREADS,
                                           device=Settings.MPPI_CAD_DEVICE, train_set=Settings.MPPI_CAD_TRAIN_SET, **kw)
        self.k = 0
        self.reset()

    # ------------------------------------------------------------------------------------------- CAD plumbing
    def _calibrate_memory(self, budget_ms, max_mem):
        """Largest memory whose control step (rollouts x horizon x memory, this machine and thread count) takes
        at most budget_ms: linear fit of the step time over two memory sizes, then checked."""
        rng = np.random.default_rng(0)
        wps = np.zeros((NWP, 10), np.float32)
        wps[:, 1] = np.arange(NWP) * 0.1
        wps[:, 5], wps[:, 8], wps[:, 9] = 3.0, 1.0, 1.0
        state = np.zeros(STATE_DIM, np.float32)
        state[1], state[4] = 3.0, 1.0
        cmd = np.zeros(2, np.float32)

        def timed(M):
            self._publish(dict(M=M, d=20, h=32, T=1.0, W1=rng.normal(0, 0.3, (32, 18)), b1=np.zeros(32),
                               W2=rng.normal(0, 0.3, (20, 32)), b2=np.zeros(20), xm=np.zeros(18), xs=np.ones(18),
                               ym=np.zeros(5), ys=np.ones(5), K=rng.normal(0, 1, (M, 20)), V=rng.normal(0, 1, (M, 5)),
                               dens=np.ones(M)))
            ts = []
            for _ in range(7):
                t0 = time.perf_counter()
                self._lib.mppi_step(self._ctl, ptr(state), ptr(wps), None, ptr(cmd))
                ts.append(time.perf_counter() - t0)
            return float(np.median(ts[2:])) * 1e3
        t1, t2 = timed(200), timed(1000)
        slope = max((t2 - t1) / 800, 1e-6)
        M = int(min(max_mem, max(50, (budget_ms - (t1 - 200 * slope)) / slope)))
        tm = timed(M)
        while tm > budget_ms and M > 50:
            M = int(M * 0.8)
            tm = timed(M)
        print(f"[CAD] calibration: step {t1:.1f} ms at memory 200, {t2:.1f} ms at 1000 -> memory {M} ({tm:.1f} ms, "
              f"budget {budget_ms:.0f} ms, {self.batch_size} rollouts, {self.threads} threads)", flush=True)
        self._lib.mppi_reset(self._ctl)
        self._lib.mppi_cad_enable(self._ctl, 0)            # the dummy model stays off until the first real fit
        self._cal_off = True
        return M

    def _publish(self, e):
        e = {k: (np.ascontiguousarray(v, dtype=np.float32) if isinstance(v, np.ndarray) else v) for k, v in e.items()}
        ints = np.array([e["M"], e["d"], e["h"]], np.int32)
        arrs = [e[k] for k in ("W1", "b1", "W2", "b2", "xm", "xs", "ym", "ys", "K", "V", "dens")]
        rc = self._lib.mppi_cad_publish(self._ctl, ptr(ints), ctypes.c_float(e["T"]), *[ptr(a) for a in arrs])
        assert rc == 0, "CAD model does not fit the C buffers"
        if getattr(self, "_cal_off", False):              # first real model after the calibration: CAD on
            self._cal_off = False
            self._lib.mppi_cad_enable(self._ctl, 1)

    def _applied(self, i):
        j = i - self.delay_steps
        return self.sent_log[j] if 0 <= j < len(self.sent_log) else np.zeros(2, np.float32)

    # ------------------------------------------------------------------------------------------- planner API
    def reset(self):
        super().reset()
        self._lib.mppi_reset(self._ctl)
        self.k += 1000                                     # index gap: no neighbour exclusion across a reset
        self.S, self.U, self.sent_log = [], [], []        # observed states, applied commands, returned commands

    def process_observation(self, controller_observation):
        from Control_Toolkit_ASF.Controllers.MPPICAD.cad import feature_row, residual_target
        s = np.ascontiguousarray(self.get_car_state(controller_observation), dtype=np.float32).reshape(-1).copy()
        wps = np.ascontiguousarray(np.asarray(controller_observation["next_waypoints"], np.float32)[:NWP, :10])
        assert wps.shape == (NWP, 10), "mppi-cad needs Settings.LOOK_AHEAD_STEPS >= 30"
        i = len(self.S)
        self.S.append(s)
        self.U.append(np.asarray(self._applied(i), np.float32))
        if self.trainer is not None:
            if i >= 3:                                     # transition i-1 -> i, inputs i-3 .. i-1
                prev, u = self.S[i - 1], self.U[i - 1]
                pred = np.zeros(STATE_DIM, np.float32)
                self._lib.mppi_model_step(self._ctl, ptr(prev), ptr(np.ascontiguousarray(u)), ptr(pred))
                y = residual_target(s, pred, float(prev[3]))
                x = feature_row(self.S[i - 3:i], self.U[i - 3:i])
                ok = (np.isfinite(x).all() and np.isfinite(y).all()
                      and min(abs(prev[1]), abs(s[1])) >= Settings.MPPI_CAD_MIN_SPEED
                      and np.hypot(y[3], y[4]) <= Settings.MPPI_CAD_MAX_POSITION_RESIDUAL)
                if ok:
                    self.trainer.add(x, y, self.k)
            hs = np.ascontiguousarray(np.stack([self.S[max(i - 2, 0)], self.S[max(i - 1, 0)]]), dtype=np.float32)
            hu = np.ascontiguousarray(np.stack([self.U[max(i - 2, 0)], self.U[max(i - 1, 0)]]), dtype=np.float32)
            self._lib.mppi_set_history(self._ctl, ptr(hs), ptr(hu))
        self._lib.mppi_step(self._ctl, ptr(s), ptr(wps), None, ptr(self._command))
        steer, accel = float(self._command[0]), float(self._command[1])
        self.sent_log.append(np.array([steer, accel], np.float32))
        self.k += 1
        if len(self.S) > 10000:                            # keep the logs short (the trainer keeps its own copy)
            self.S, self.U, self.sent_log = self.S[5000:], self.U[5000:], self.sent_log[5000:]
        self.rollout_trajectories = self._display.copy()
        self.optimal_trajectory = self._optimal.copy()
        self.render_utils.update_mpc(rollout_trajectory=self.rollout_trajectories,
                                     optimal_trajectory=self.optimal_trajectory[None])
        self.angular_control, self.translational_control = steer, accel
        return steer, accel

    def __del__(self):
        if getattr(self, "trainer", None) is not None:
            self.trainer.close()
        if getattr(self, "_ctl", None):
            self._lib.mppi_free(self._ctl)
            self._ctl = None
