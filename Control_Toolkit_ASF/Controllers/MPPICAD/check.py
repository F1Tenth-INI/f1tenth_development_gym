"""Equivalence and timing check of mppi-cad (run from the repository root):

    JAX_PLATFORMS=cpu python -m Control_Toolkit_ASF.Controllers.MPPICAD.check [steps]

1. MPPI in C (CAD off) against mppi-lite-jax, lockstep: every step both get the same state, waypoints, sampling
   noise (the JAX normals) and warm start / delay queue (resync); compared: the weighted plan and the command.
   The car is driven by the JAX planner on a plant with 30 % more friction than the controller's model (so the
   CAD below has something to learn).
2. CAD inference in C against the torch reference (cad.CADModel.predict), fitted on the transitions of 1: on the
   stored transitions, perturbed ones and far out-of-distribution inputs.
3. C rollouts with CAD (Pacejka + correction every step) against a step-by-step reference (C Pacejka step + torch
   correction), full horizon, random control sequences.
4. Step time with CAD against the memory size.
"""
import os
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from Control_Toolkit_ASF.Controllers.MPPICAD.cad import CADModel, feature_row, residual_target  # noqa: E402
from Control_Toolkit_ASF.Controllers.MPPICAD.mppi_cad_planner import MPPICADPlanner, NWP, ptr  # noqa: E402
from Control_Toolkit_ASF.Controllers.MPPILite.mppi_lite_jax_planner import MPPILitePlanner, process_observation_jax  # noqa: E402
from sim.f110_sim.envs.car_model_jax import car_steps_sequential_jax  # noqa: E402
from utilities.Settings import Settings  # noqa: E402
from utilities.waypoint_utils import WaypointUtils  # noqa: E402


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    Settings.MPPI_CAD_MEMORY, Settings.MPPI_CAD_MAX_MEMORY = 2000, 2000
    jp = MPPILitePlanner()
    cp = MPPICADPlanner(cad=False)
    lib, c = cp._lib, cp._ctl
    wu = WaypointUtils()
    wp0 = wu.waypoints[0]
    state = np.zeros(10, np.float32)
    state[1], state[3] = 1.0, wp0[3]
    state[4], state[5], state[6], state[7] = np.cos(wp0[3]), np.sin(wp0[3]), wp0[1], wp0[2]
    plant_params = jnp.array(np.asarray(jp.car_params_jax) * np.r_[1.3, np.ones(31)].astype(np.float32))
    plan_d, cmd_d, S, U = [], [], [], []
    applied = np.zeros(2, np.float32)
    for k in range(steps):
        wu.update_next_waypoints(state)
        wps = np.ascontiguousarray(np.asarray(wu.next_waypoints, np.float32)[:NWP, :10])
        jp.key, sub = jax.random.split(jp.key)
        Q, _, _, _ = process_observation_jax(jnp.array(state), jnp.array(jp.last_Q_sq), jnp.array(jp.sent_controls),
                                             jp.batch_size, jp.horizon, jp.car_params_jax, jnp.array(wps), sub,
                                             jp.cost_weights, jp.wall_map, jp.control_limits, jp.delay_steps, jp.dt,
                                             jp.intermediate_steps, jp.noise_std, jp.plan_filter_window)
        k1, k2 = jax.random.split(sub)
        noise = np.ascontiguousarray(np.stack([np.asarray(jax.random.normal(k1, (jp.batch_size, jp.horizon))),
                                               np.asarray(jax.random.normal(k2, (jp.batch_size, jp.horizon)))], -1), np.float32)
        lib.mppi_test_sync(c, ptr(np.ascontiguousarray(jp.last_Q_sq, np.float32)),
                           ptr(np.ascontiguousarray(jp.sent_controls, np.float32)))
        cmd = np.zeros(2, np.float32)
        lib.mppi_step(c, ptr(state), ptr(wps), ptr(noise), ptr(cmd))
        Q = np.asarray(Q)
        plan_d.append(np.abs(cp._plan - Q).max())
        cmd_d.append(np.abs(cmd - Q[jp.delay_steps]).max())
        # the JAX planner drives
        S.append(state.copy()); U.append(np.asarray(Q[0], np.float32))
        if jp.delay_steps > 0:
            jp.sent_controls = np.concatenate([jp.sent_controls[1:], Q[jp.delay_steps][None]], 0)
        jp.last_Q_sq = Q
        state = np.asarray(car_steps_sequential_jax(jnp.array(state), jnp.array(Q[:1]), plant_params, jp.dt, 1,
                                                    model_type="pacejka", intermediate_steps=4)[0], np.float32)
    plan_d, cmd_d = np.array(plan_d), np.array(cmd_d)
    print(f"\n1. MPPI C vs mppi-lite-jax, {steps} lockstep steps: plan max |diff| {plan_d.max():.2e} (median {np.median(plan_d):.2e}), "
          f"command max |diff| {cmd_d.max():.2e}; steps with command diff > 1e-3: {(cmd_d > 1e-3).sum()}")

    # 2. CAD on the transitions of the drive
    X, Y, T = [], [], []
    for i in range(3, len(S)):
        pred = np.zeros(10, np.float32)
        lib.mppi_model_step(c, ptr(S[i - 1]), ptr(np.ascontiguousarray(U[i - 1])), ptr(pred))
        X.append(feature_row(S[i - 3:i], U[i - 3:i])); Y.append(residual_target(S[i], pred, float(S[i - 1][3]))); T.append(i)
    X, Y, T = np.array(X), np.array(Y), np.array(T)
    m = CADModel().fit(X, Y, T, steps=2000, patience=20)
    lib.mppi_cad_init(c, 2000)
    lib.mppi_cad_enable(c, 1)
    cp._publish(m.export())

    def c_predict(Xs):
        Xs = np.ascontiguousarray(Xs, np.float32)
        out = np.zeros((len(Xs), 5), np.float32)
        assert lib.mppi_cad_predict(c, len(Xs), ptr(Xs), ptr(out)) == 0
        return out
    rng = np.random.default_rng(0)
    print(f"\n2. CAD C vs torch ({len(X)} transitions, residual std {np.round(Y.std(0), 4)}):")
    worst = 0.0
    for name, Xs in {"stored transitions": X, "perturbed (+-0.5 std)": X + 0.5 * X.std(0) * rng.standard_normal(X.shape),
                     "far out of distribution (x10)": X * 10.0}.items():
        a, b = c_predict(Xs), m.predict(np.float32(Xs))
        rel = (np.abs(a - b).max(0) / (np.abs(b).max(0) + 1e-12)).max()
        worst = max(worst, rel)
        print(f"   {name:30s} max |C - torch| {np.abs(a - b).max():.2e}, relative to the largest correction {rel:.2e}")

    # 3. rollouts
    B, H = cp.batch_size, cp.horizon
    st = S[-1]
    wu.update_next_waypoints(st)
    wps = np.ascontiguousarray(np.asarray(wu.next_waypoints, np.float32)[:NWP, :10])
    hs, hu = np.ascontiguousarray(np.stack(S[-3:-1]), np.float32), np.ascontiguousarray(np.stack(U[-3:-1]), np.float32)
    lib.mppi_set_history(c, ptr(hs), ptr(hu))
    lim = cp.control_limits
    q = np.ascontiguousarray(rng.uniform(lim[0], lim[1], size=(B, H, 2)).astype(np.float32) * 0.5)
    out = np.zeros((B, H, 10), np.float32)
    lib.mppi_test_rollout(c, ptr(st), ptr(wps), ptr(q), ptr(out))
    ref = np.zeros_like(out)
    for b in range(B):
        Ss, Us = [hs[0], hs[1], st.copy()], [hu[0], hu[1]]
        for t in range(H):
            u = q[b, t]
            corr = m.predict(feature_row(Ss[-3:], Us[-2:] + [u])[None])[0]
            nxt = np.zeros(10, np.float32)
            lib.mppi_model_step(c, ptr(np.ascontiguousarray(Ss[-1])), ptr(np.ascontiguousarray(u)), ptr(nxt))
            th0 = Ss[-1][3]
            nxt[0] += corr[0]; nxt[1] += corr[1]
            th = np.float32(np.arctan2(np.sin(nxt[3] + corr[2]), np.cos(nxt[3] + corr[2])))
            nxt[3], nxt[4], nxt[5] = th, np.cos(th), np.sin(th)
            nxt[6] += np.cos(th0) * corr[3] - np.sin(th0) * corr[4]
            nxt[7] += np.sin(th0) * corr[3] + np.cos(th0) * corr[4]
            ref[b, t] = nxt
            Ss.append(nxt); Us.append(u)
    d = np.abs(out - ref)
    print(f"\n3. rollouts {B} x {H} (Pacejka + CAD): max |C - reference| position {d[..., 6:8].max():.2e} m, "
          f"yaw rate {d[..., 0].max():.2e}, v_x {d[..., 1].max():.2e}, heading {d[..., 3].max():.2e}")

    # 4. timing
    print(f"\n4. step time with CAD ({B} rollouts, {cp.threads} threads, this machine):")
    e = m.export()
    cmd = np.zeros(2, np.float32)
    for M in (250, 500, 1000, 2000):
        r = int(np.ceil(M / e["M"]))
        cp._publish(dict(e, M=M, K=np.tile(e["K"], (r, 1))[:M], V=np.tile(e["V"], (r, 1))[:M], dens=np.tile(e["dens"], r)[:M]))
        lib.mppi_step(c, ptr(st), ptr(wps), None, ptr(cmd))
        t1 = time.perf_counter()
        for _ in range(20):
            lib.mppi_step(c, ptr(st), ptr(wps), None, ptr(cmd))
        print(f"   memory {M:5d}: {(time.perf_counter() - t1) / 20 * 1e3:6.2f} ms")
    ok = plan_d.max() < 1e-3 and worst < 1e-4 and d[..., 6:8].max() < 1e-4
    print("\nPASS" if ok else "\nCHECK FAILED")


if __name__ == "__main__":
    main()
