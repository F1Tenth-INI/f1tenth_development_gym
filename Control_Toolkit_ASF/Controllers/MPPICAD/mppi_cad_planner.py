"""MPPI in C over Pacejka + a residual (CAD or MLP) trained live (CONTROLLER = 'mppi-cad').

The MPPI is mppi-lite-jax (MPPILite/mppi_lite_jax_planner.py: same sampling, cost function, weights, horizon, delay
handling and Pacejka model) in C (c/mppi.c, vectorized over 16 rollouts, OpenMP threads); check.py compares the
two. On top, the rollouts start from the state corrected by the offset network and add the learned correction after
every Pacejka step (c/residual.h). The model is trained live on what the car drives (live_trainer.py, in a background
thread or on a server, remote.py) and published to C once per second. Until `driving.use_after_s` seconds have been
driven the rollouts use Pacejka alone.
Settings: MPPI_CAD_* in utilities/Settings.py; model and training: config/live_residual.yaml.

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
_SRCS = [os.path.join(_DIR, f) for f in ("mppi.c", "vecmath.h", "residual.h")]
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
    P, I = ctypes.c_void_p, ctypes.c_int
    sig = {"mppi_create": ([P] * 5, P), "mppi_free": ([P], None), "mppi_reset": ([P], None),
           "mppi_step": ([P] * 5, None), "mppi_display": ([P], P), "mppi_optimal": ([P], P), "mppi_plan": ([P], P),
           "mppi_test_sync": ([P] * 3, None), "mppi_res_init": ([P, I], None), "mppi_res_enable": ([P, I], None),
           "mppi_res_publish": ([P] * 8, I), "mppi_set_history": ([P] * 3, None),
           "mppi_model_step": ([P] * 4, None), "mppi_res_predict": ([P, I, P, P], I), "mppi_test_rollout": ([P] * 5, None)}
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
        self.trainer, self.driven, self.fits = None, 0, 0
        self.model_on = False                              # do the rollouts use the residual?
        if Settings.MPPI_CAD_ENABLED if cad is None else cad:
            from Control_Toolkit_ASF.Controllers.MPPICAD.live_trainer import load_config
            self.cfg = cfg = load_config(Settings.MPPI_CAD_CONFIG)
            memory = int(cfg["cad"]["memory"])
            self._lib.mppi_res_init(self._ctl, memory)
            if cfg["model"] == "cad":
                memory = self._fit_memory(float(cfg["driving"]["step_budget_ms"]), memory)
                print(f"[residual] CAD memory: {memory} transitions", flush=True)
            self.use_after = 0.0 if cfg["files"]["load"] and Settings.MPPI_CAD_TRAINER == "local" else float(cfg["driving"]["use_after_s"])
            kw = dict(cfg=cfg, car_params=[float(v) for v in cp], dt=self.dt, substeps=self.intermediate_steps, memory=memory)
            if Settings.MPPI_CAD_TRAINER == "server":      # trained on the training server, models streamed back
                from Control_Toolkit_ASF.Controllers.MPPICAD.remote import RemoteTrainer
                self.trainer = RemoteTrainer(self._publish, Settings.MPPI_CAD_SERVER_HOST, Settings.MPPI_CAD_SERVER_PORT, **kw)
            else:                                          # trained here, in a background thread
                from Control_Toolkit_ASF.Controllers.MPPICAD.live_trainer import LiveTrainer
                self.trainer = LiveTrainer(self._publish, threads=Settings.MPPI_CAD_TRAIN_THREADS, device=Settings.MPPI_CAD_DEVICE, **kw)
        self.k = 0
        self.reset()

    # ------------------------------------------------------------------------------------------- residual plumbing
    def _fit_memory(self, budget_ms, wanted):
        """The wanted memory, or less if a control step (rollouts x horizon x memory on this computer) took longer than budget_ms."""
        rng = np.random.default_rng(0)
        wps = np.zeros((NWP, 10), np.float32)
        wps[:, 1] = np.arange(NWP) * 0.1
        wps[:, 5], wps[:, 8], wps[:, 9] = 3.0, 1.0, 1.0
        state = np.zeros(STATE_DIM, np.float32)
        state[1], state[4] = 3.0, 1.0
        cmd = np.zeros(2, np.float32)
        h, f = int(self.cfg["cad"]["hidden"]), np.float32

        def timed(M):
            self._publish(dict(kind="cad", T=1.0, sizes=[18, h, 20], W0=rng.normal(0, 0.3, (h, 18)), b0=np.zeros(h), W1=rng.normal(0, 0.3, (20, h)),
                               b1=np.zeros(20), xm=np.zeros(18), xs=np.ones(18), ys=np.full(6, 1e-3), K=rng.normal(0, 1, (M, 20)).astype(f),
                               V=rng.normal(0, 1, (M, 6)).astype(f), dens=np.ones(M, f)))
            ts = []
            for _ in range(9):
                t0 = time.perf_counter()
                self._lib.mppi_step(self._ctl, ptr(state), ptr(wps), None, ptr(cmd))
                ts.append(time.perf_counter() - t0)
            return float(np.median(ts[2:])) * 1e3
        self._lib.mppi_res_enable(self._ctl, 1)
        M, ms = wanted, timed(wanted)
        print(f"[residual] control step with {M} transitions: {ms:.1f} ms ({self.batch_size} rollouts, {self.threads} threads)", flush=True)
        while ms > budget_ms and M > 100:
            M = int(M * max(0.3, min(0.9, budget_ms / ms)))
            ms = timed(M)
            print(f"[residual] over the budget of {budget_ms:.0f} ms, {M} transitions: {ms:.1f} ms", flush=True)
        self._lib.mppi_reset(self._ctl)
        self._lib.mppi_res_enable(self._ctl, 0)            # the random model stays off; a trained one replaces it
        self.fits = 0
        return M

    def _publish(self, e):
        """a trained model (ResidualModel.export) for the C rollouts, from any thread; used from the next control step on"""
        f = lambda *a: np.concatenate([np.asarray(v, np.float32).reshape(-1) for v in a])   # noqa: E731
        n = len(e["sizes"]) - 1
        net = f(*[e[k + str(i)] for i in range(n) for k in ("W", "b")])
        has = "oW0" in e
        off = f(e["oW0"], e["ob0"], e["oW1"], e["ob1"]) if has else np.zeros(1, np.float32)
        osz = [18, len(e["ob0"]), 6] if has else []
        cad = e["kind"] == "cad"
        mem = [np.ascontiguousarray(e[k], np.float32) for k in ("K", "V", "dens")] if cad else [np.zeros(1, np.float32)] * 3
        ints = np.array([cad, len(mem[2]) if cad else 0, n, 2 if has else 0, *e["sizes"], *osz], np.int32)
        scales = f([e.get("T", 1.0), e.get("max_offset", 1.0)], e.get("noise", np.zeros(6)), e["xm"], e["xs"], e["ys"])
        rc = self._lib.mppi_res_publish(self._ctl, ptr(ints), ptr(scales), ptr(net), ptr(off), *[ptr(a) for a in mem])
        assert rc == 0, "the model does not fit the C buffers (c/residual.h: RES_WMAX, RES_LMAX, CAD_D)"
        self.fits += 1

    def _applied(self, i):
        j = i - self.delay_steps
        return self.sent_log[j] if 0 <= j < len(self.sent_log) else np.zeros(2, np.float32)

    # ------------------------------------------------------------------------------------------- planner API
    def reset(self):
        super().reset()
        self._lib.mppi_reset(self._ctl)
        self.k += 1000                                     # index gap: no transition or rollout across a reset
        self.S, self.U, self.sent_log = [], [], []        # states, applied commands, returned commands

    def process_observation(self, controller_observation):
        s = np.ascontiguousarray(self.get_car_state(controller_observation), dtype=np.float32).reshape(-1).copy()
        wps = np.ascontiguousarray(np.asarray(controller_observation["next_waypoints"], np.float32)[:NWP, :10])
        assert wps.shape == (NWP, 10), "mppi-cad needs Settings.LOOK_AHEAD_STEPS >= 30"
        i = len(self.S)
        if self.trainer is not None:
            if self.cfg["data"]["steering_angle"] == "model" and i > 0:      # steering angle from the applied command, servo model
                pred = np.zeros(STATE_DIM, np.float32)
                self._lib.mppi_model_step(self._ctl, ptr(self.S[-1]), ptr(np.ascontiguousarray(self.U[-1])), ptr(pred))
                s[9] = pred[9]
            self.S.append(s)
            self.U.append(np.asarray(self._applied(i), np.float32))
            self.trainer.add(self.k, s, self.U[i])
            hs = np.ascontiguousarray(np.stack([self.S[max(i - 2, 0)], self.S[max(i - 1, 0)]]), dtype=np.float32)
            hu = np.ascontiguousarray(np.stack([self.U[max(i - 2, 0)], self.U[max(i - 1, 0)]]), dtype=np.float32)
            self._lib.mppi_set_history(self._ctl, ptr(hs), ptr(hu))
            self.driven += abs(s[1]) >= float(self.cfg["data"]["min_speed"])
            if not self.model_on and self.fits > 0 and self.driven * self.dt >= self.use_after:
                self.model_on = True
                self._lib.mppi_res_enable(self._ctl, 1)
                print(f"[residual] the MPPI rollouts use the {self.cfg['model'].upper()} residual from now on ({self.driven * self.dt:.0f} s driven)", flush=True)
        self._lib.mppi_step(self._ctl, ptr(s), ptr(wps), None, ptr(self._command))
        steer, accel = float(self._command[0]), float(self._command[1])
        self.sent_log.append(np.array([steer, accel], np.float32))
        self.k += 1
        if len(self.sent_log) > 10000 and self.trainer is not None:      # keep the logs short (the trainer has its own copy)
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
