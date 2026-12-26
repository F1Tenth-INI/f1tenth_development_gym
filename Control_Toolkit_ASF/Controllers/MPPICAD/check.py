"""Equivalence and timing check of mppi-cad (run from the repository root):

    JAX_PLATFORMS=cpu python -m Control_Toolkit_ASF.Controllers.MPPICAD.check [steps]

1. MPPI in C (residual off) against mppi-lite-jax, lockstep: every step both get the same state, waypoints, sampling
   noise (the JAX normals) and warm start / delay queue (resync); compared: the weighted plan and the command.
   The car is driven by the JAX planner on a plant with 30 % more friction than the controller's model (so the
   residual below has something to learn).
Then for CAD and MLP, trained by live_trainer.LiveTrainer on that drive:
2. corrections in C against torch: on the driven transitions, perturbed ones and far out-of-distribution inputs.
3. rollouts in C (offset network, Pacejka, correction every step) against the torch rollouts the training uses, full
   horizon, random control sequences.
4. step time (CAD: against the memory size).
That the trainer is the one of the thesis is checked by thesis_figure_scripts/cad_model_figures/run.sh check.
"""
import os
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import torch  # noqa: E402

from Control_Toolkit_ASF.Controllers.MPPICAD.live_trainer import LiveTrainer, load_config  # noqa: E402
from Control_Toolkit_ASF.Controllers.MPPICAD.mppi_cad_planner import MPPICADPlanner, NWP, ptr  # noqa: E402
from Control_Toolkit_ASF.Controllers.MPPILite.mppi_lite_jax_planner import MPPILitePlanner, process_observation_jax  # noqa: E402
from sim.f110_sim.envs.car_model_jax import car_steps_sequential_jax  # noqa: E402
from utilities.Settings import Settings  # noqa: E402
from utilities.waypoint_utils import WaypointUtils  # noqa: E402


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 600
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

    ok = plan_d.max() < 1e-3
    lib.mppi_res_init(c, 3000)
    lib.mppi_res_enable(c, 1)
    rng = np.random.default_rng(0)
    lim, B, H = cp.control_limits, cp.batch_size, cp.horizon
    st = S[-1]
    wu.update_next_waypoints(st)
    wps = np.ascontiguousarray(np.asarray(wu.next_waypoints, np.float32)[:NWP, :10])
    for kind in ("cad", "mlp"):
        cfg = load_config()
        cfg["model"] = kind
        tr = LiveTrainer(lambda e: None, cfg, cp._keep["cp"], cp.dt, cp.intermediate_steps, background=False)
        for i in range(0, len(S), 25):
            tr.advance([(k, S[k], U[k]) for k in range(i, min(i + 25, len(S)))])
        m, rec = tr.learner.model, tr.rec
        cp._publish(m.export())

        def c_predict(Xs):
            Xs = np.ascontiguousarray(Xs, np.float32)
            out = np.zeros((len(Xs), 6), np.float32)
            assert lib.mppi_res_predict(c, len(Xs), ptr(Xs), ptr(out)) == 0
            return out
        X, Y = rec.X.numpy(), rec.Y.numpy()
        print(f"\n2. {kind.upper()} in C vs torch ({len(X)} transitions, residual std {np.round(Y.std(0), 4)}):")
        for name, Xs in {"driven transitions": X, "perturbed (+-0.5 std)": X + 0.5 * X.std(0) * rng.standard_normal(X.shape),
                         "far out of distribution (x10)": X * 10.0}.items():
            with torch.no_grad():
                b = m.correction((torch.from_numpy(np.float32(Xs)) - m.xm) / m.xs).numpy()
            a = c_predict(Xs)
            rel = (np.abs(a - b).max(0) / (np.abs(b).max(0) + 1e-12)).max()
            ok &= bool(rel < 1e-3)
            print(f"   {name:30s} max |C - torch| {np.abs(a - b).max():.2e}, relative to the largest correction {rel:.2e}")

        hs, hu = np.ascontiguousarray(np.stack(S[-3:-1]), np.float32), np.ascontiguousarray(np.stack(U[-3:-1]), np.float32)
        lib.mppi_set_history(c, ptr(hs), ptr(hu))
        q = np.ascontiguousarray(rng.uniform(lim[0], lim[1], size=(B, H, 2)).astype(np.float32) * 0.5)
        q[:, 0] = q[0, 0]                                  # the command acting now is the same in every rollout
        out = np.zeros((B, H, 10), np.float32)
        lib.mppi_test_rollout(c, ptr(st), ptr(wps), ptr(q), ptr(out))
        t = lambda a: torch.from_numpy(np.array(a, np.float32))   # noqa: E731
        hist = [t(h).expand(B, 10) for h in (hs[0], hs[1], st)]
        with torch.no_grad():
            ref, pen = m.rollout(rec.pacejka, hist, torch.cat([t(hu).expand(B, 2, 2), t(q)], 1), H)
        d = np.abs(out - ref[:, 1:].numpy())
        d[..., 3] = np.abs(np.arctan2(np.sin(d[..., 3]), np.cos(d[..., 3])))
        pos = d[..., 6:8].max((1, 2))
        ok &= bool(np.median(pos) < 1e-3 and pos.max() < 2e-2)
        print(f"3. rollouts {B} x {H}, start offset {float(pen[0]) ** 0.5:.2f} noise levels: |C - torch| position max {pos.max():.2e} m, median "
              f"{np.median(pos):.2e} m; yaw rate {d[..., 0].max():.2e}, v_x {d[..., 1].max():.2e}, v_y {d[..., 2].max():.2e}, heading {d[..., 3].max():.2e}")

        e, cmd = m.export(), np.zeros(2, np.float32)
        for M in (500, 1000, 2000, 3000) if kind == "cad" else (0,):
            if M:
                ix = np.arange(M) % len(e["dens"])
                cp._publish(dict(e, K=e["K"][ix], V=e["V"][ix], dens=e["dens"][ix]))
            lib.mppi_step(c, ptr(st), ptr(wps), None, ptr(cmd))
            t1 = time.perf_counter()
            for _ in range(20):
                lib.mppi_step(c, ptr(st), ptr(wps), None, ptr(cmd))
            print(f"4. control step, {B} rollouts, {cp.threads} threads" + (f", memory {M}" if M else "") + f": {(time.perf_counter() - t1) / 20 * 1e3:.2f} ms")
    print("\nPASS" if ok else "\nCHECK FAILED")


if __name__ == "__main__":
    main()
