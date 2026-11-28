"""GP opponent predictor (Zhu et al., arXiv 2204.12533, Algorithm 1), interchangeable with PurePursuitPredictor.

Loads a GPyTorch checkpoint (.pt, run/train_gp_predictor.py) or its closed form (.npz, run/compute_gp_closed_form.py).
Opponent and ego are mapped to the raceline's curvilinear frame (as in training), M trajectories are rolled out with
the one-step GP at the model's time step Ts (dz ~ N(mu, var); mode="mean" uses dz = mu), interpolated to the
planner's time step dt, mapped back to the map frame and averaged.
"""
import numpy as np

from utilities.Settings import Settings
from utilities.gp_dataset import Raceline, apply_step, make_features, wrap_angle, wrap_progress
from utilities.gp_model import GPModel
from utilities.closed_gp_model import ClosedGPModel
from utilities.state_utilities import (
    ANGULAR_VEL_Z_IDX,
    LINEAR_VEL_X_IDX,
    LINEAR_VEL_Y_IDX,
    POSE_THETA_COS_IDX,
    POSE_THETA_IDX,
    POSE_THETA_SIN_IDX,
    POSE_X_IDX,
    POSE_Y_IDX,
)


class GPOpponentPredictor:

    def __init__(self, waypoint_utils=None, horizon_steps=40, model_path=None, num_samples=10,
                 mode="sample", include_noise=False, dt=None, map_name=None, reverse=None, seed=0):
        """
        Args:
            waypoint_utils: unused, kept so the constructor matches PurePursuitPredictor. The raceline is loaded
                from the map files so it matches the training data.
            horizon_steps: planner steps to predict (use the planner's horizon).
            model_path: .pt or .npz model; default Settings.GP_MODEL_PATH.
            num_samples: sample trajectories M (paper: 10); ignored for mode="mean".
            mode: "sample" (Algorithm 1) or "mean" (deterministic rollout of the GP mean; cheaper).
            include_noise: sample with latent + observation-noise variance (paper: latent only).
            dt: planner time step [s]; default Settings.TIMESTEP_CONTROL.
        """
        model_path = model_path or Settings.GP_MODEL_PATH
        if model_path is None:
            raise ValueError("No GP model given (model_path or Settings.GP_MODEL_PATH).")
        elif str(model_path).endswith(".npz"):
            self.model = ClosedGPModel(model_path)
        elif str(model_path).endswith(".pt"):
            self.model = GPModel(model_path)
        else:
            raise ValueError(f"{model_path}: expected a GPyTorch checkpoint (.pt) or its closed form (.npz)")
        meta = self.model.meta
        self.Ts = float(meta["Ts"])
        self.V, self.delta, self.track_width = int(meta["V"]), float(meta["delta"]), bool(meta["track_width"])

        self.dt = float(dt if dt is not None else Settings.TIMESTEP_CONTROL)
        self.horizon_steps = int(horizon_steps)
        self.n_gp_steps = int(np.ceil(self.horizon_steps * self.dt / self.Ts - 1e-9))
        self.mode = mode
        self.num_samples = 1 if mode == "mean" else int(num_samples)
        self.include_noise = include_noise
        self.rng = np.random.default_rng(seed)

        self.raceline = Raceline(map_name or Settings.MAP_NAME,
                                 Settings.REVERSE_DIRECTION if reverse is None else reverse)

        self.last_cov_xy = None          # (H+1, 2, 2) position covariance of the last call

    # ------------------------------------------------------------------ ego
    def _ego_curvilinear(self, ego_state, ego_plan):
        """Ego curvilinear states at the GP time steps t = 0, Ts, ..., (N-1) Ts -> (N, 6)."""
        times = np.arange(self.n_gp_steps) * self.Ts
        plan = None if ego_plan is None else np.asarray(ego_plan, dtype=np.float64)
        usable = (
            plan is not None and plan.ndim == 2 and len(plan) > 1 and np.any(plan[:, POSE_X_IDX] != 0.0)
            and np.hypot(plan[0, POSE_X_IDX] - ego_state[POSE_X_IDX], plan[0, POSE_Y_IDX] - ego_state[POSE_Y_IDX]) < 1.0
        )
        if usable:
            # plan[k] = ego state at t + k*dt; beyond the plan: constant velocity from its last state
            cp = self.raceline.curvilinear_states(plan)                       # (K, 6)
            cp[:, 0] = cp[0, 0] + np.concatenate([[0.0], np.cumsum(wrap_progress(np.diff(cp[:, 0]), self.raceline.length))])
            t_plan = np.arange(len(cp)) * self.dt
            out = np.empty((len(times), 6))
            for j in range(6):
                out[:, j] = np.interp(times, t_plan, cp[:, j])
            beyond = times > t_plan[-1]
            if np.any(beyond):
                last = cp[-1]
                out[beyond] = last
                out[beyond, 0] = last[0] + last[3] * np.cos(last[2]) * (times[beyond] - t_plan[-1])
            out[:, 0] = np.mod(out[:, 0], self.raceline.length)
            return out

        c0 = self.raceline.curvilinear_states(np.asarray(ego_state, dtype=np.float64))
        out = np.repeat(c0[None], len(times), axis=0)
        out[:, 0] = np.mod(c0[0] + c0[3] * np.cos(c0[2]) * times, self.raceline.length)
        return out

    # ------------------------------------------------------------------ main
    def predict(self, state, pending_controls=None, vel_factor=None, ego_state=None, ego_plan=None):
        """Mean predicted opponent trajectory (horizon_steps + 1, n_state): row k = state at t + k*dt, row 0 = input.

        Args:
            state: current opponent state (n_state,), map frame.
            pending_controls, vel_factor: ignored (the GP learned the opponent's delay and speed); kept so the
                call matches PurePursuitPredictor.predict.
            ego_state: current ego state (n_state,); required.
            ego_plan: optional ego plan (K, n_state), ego_plan[k] = ego state at t + k*dt (e.g. the planner's
                previous optimal trajectory). Without it the ego keeps its speed along the raceline.

        Side effect: sets last_cov_xy, the (horizon_steps + 1, 2, 2) position covariance of the samples [m^2].
        """
        state = np.asarray(state, dtype=np.float64)
        if ego_state is None:
            raise ValueError("GPOpponentPredictor needs ego_state (the model is conditioned on the ego).")
        ego_state = np.asarray(ego_state, dtype=np.float64)
        L = self.raceline.length
        M, N = self.num_samples, self.n_gp_steps

        c_ego = self._ego_curvilinear(ego_state, ego_plan)                    # (N, 6)
        c = np.repeat(self.raceline.curvilinear_states(state)[None], M, axis=0)  # (M, 6)
        traj = np.empty((N + 1, M, 6))
        traj[0] = c
        s_unwrapped = np.empty((N + 1, M))
        s_unwrapped[0] = c[:, 0]

        for t in range(N):
            x = make_features(np.broadcast_to(c_ego[t], c.shape), c, self.raceline,
                              self.V, self.delta, self.track_width)
            mean, var = self.model.predict(x, include_noise=self.include_noise)
            dz = mean if self.mode == "mean" else mean + np.sqrt(var) * self.rng.standard_normal(mean.shape)
            s_unwrapped[t + 1] = s_unwrapped[t] + dz[:, 0]
            c = apply_step(c, dz, self.raceline)
            traj[t + 1] = c
        traj[:, :, 0] = s_unwrapped                                           # interpolate without wrap jumps

        # GP grid (Ts) -> MPC grid (dt)
        f = np.minimum(np.arange(self.horizon_steps + 1) * self.dt / self.Ts, N)
        i0 = np.minimum(np.floor(f).astype(int), N - 1)
        w = (f - i0)[:, None, None]
        grid = (1.0 - w) * traj[i0] + w * traj[i0 + 1]                         # (H+1, M, 6)
        grid[..., 2] = traj[i0, :, 2] + w[..., 0] * wrap_angle(traj[i0 + 1, :, 2] - traj[i0, :, 2])

        x, y, phi = self.raceline.to_global(np.mod(grid[..., 0], L), grid[..., 1], grid[..., 2])
        xy = np.stack([x, y], axis=-1)                                        # (H+1, M, 2)
        mean_xy = xy.mean(axis=1)
        dev = xy - mean_xy[:, None, :]
        self.last_cov_xy = np.einsum("hmi,hmj->hij", dev, dev) / max(M - 1, 1)

        out = np.repeat(state[None], self.horizon_steps + 1, axis=0)
        mean_phi = np.arctan2(np.sin(phi).mean(axis=1), np.cos(phi).mean(axis=1))
        out[:, POSE_X_IDX] = mean_xy[:, 0]
        out[:, POSE_Y_IDX] = mean_xy[:, 1]
        out[:, POSE_THETA_IDX] = mean_phi
        out[:, POSE_THETA_COS_IDX] = np.cos(mean_phi)
        out[:, POSE_THETA_SIN_IDX] = np.sin(mean_phi)
        out[:, LINEAR_VEL_X_IDX] = grid[..., 3].mean(axis=1)
        out[:, LINEAR_VEL_Y_IDX] = grid[..., 4].mean(axis=1)
        out[:, ANGULAR_VEL_Z_IDX] = grid[..., 5].mean(axis=1)
        out[0] = state                                                        # row 0 is the measured state
        return out