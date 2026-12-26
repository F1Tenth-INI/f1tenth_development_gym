"""Simulates many randomly disturbed cars at once and saves what they really did and what their state estimate reported.

    python -m RandomizedSimulator.vehicle_model.simulate --n 64 --seconds 10 --out episodes.npz --plot episodes.png

Every episode draws one car from config/disturbances.yaml and one state estimate from config/observation.yaml (other files: --disturbances,
--observation). All of them get the same commands: a slowly varying random steering and acceleration, or --commands FILE.npy with
one row [steering angle in rad, acceleration in m/s^2] per 0.04 s. `simulate` is the function to use from other code.

Output (npz): true (n, T + 1, 10) and observed (n, T, 10) car states [yaw rate, v_x, v_y, heading, cos, sin, x, y, slip, steering angle] at
the control steps, commands (T, 2), and every drawn parameter as car_<name> (n,) and obs_<name> (n,).
"""
import argparse

import jax
import jax.numpy as jnp
import numpy as np

from RandomizedSimulator.vehicle_model import disturbances as D
from RandomizedSimulator.vehicle_model import model as M
from RandomizedSimulator.vehicle_model import observation as O


def _episode(ep, op, commands, s0, key):
    """one car over all commands (T, 2)"""
    os = O.init(op, s0)

    def control_step(c, u):
        s, os, last_steer, key = c
        key, k1, k2, k3 = jax.random.split(key, 4)
        obs, os = O.observe(op, os, last_steer, k1)
        n = O.substeps(op, k2)                             # the control period varies: number of 10 ms steps

        def sub(c, x):
            i, k = x
            s, os = c
            s1, _ = M.step(ep, s, u, k)
            os1 = O.push(os, s1["car"])
            return jax.tree.map(lambda a, b: jnp.where(i < n, a, b), (s1, os1), (s, os)), None
        (s, os), _ = jax.lax.scan(sub, (s, os), (jnp.arange(O.MAX_SUB), jax.random.split(k3, O.MAX_SUB)))
        return (s, os, u[0], key), (obs, s["car"])
    c = (M.init_state(s0, ep), os, jnp.float32(0.0), key)
    _, (obs, true) = jax.lax.scan(control_step, c, commands)
    return obs, jnp.concatenate([s0[None], true])


def simulate(commands, n, seed=0, car="yokomo1_sysid_car_parameters.yml", disturbances=D.DEFAULT_SPEC, observation=O.DEFAULT_SPEC, start_speed=2.0):
    """commands (T, 2) -> dict(true, observed, commands, car_..., obs_...)"""
    rng = np.random.default_rng(seed)
    eps, _ = D.sample_batch(D.load_car(car), D.load_spec(disturbances), rng, n)
    ospec = O.load_spec(observation)
    ops = O.stack([O.sample(ospec, rng) for _ in range(n)])
    s0 = np.zeros(10, np.float32)
    s0[1], s0[4] = start_speed, 1.0
    keys = jax.random.split(jax.random.PRNGKey(seed), n)
    obs, true = jax.jit(jax.vmap(_episode, in_axes=(0, 0, None, None, 0)))(eps, ops, jnp.asarray(commands, jnp.float32), jnp.asarray(s0), keys)
    out = dict(true=np.asarray(true), observed=np.asarray(obs), commands=np.asarray(commands))
    out.update({"car_" + k: np.asarray(v) for k, v in eps.items()}, **{"obs_" + k: np.asarray(v) for k, v in ops.items()})
    return out


def random_commands(seconds, seed=0):
    T, rng = int(round(seconds / 0.04)), np.random.default_rng(seed)
    t = np.arange(T) * 0.04
    knots = np.arange(0, seconds + 1.0, 0.8)
    steer = np.interp(t, knots, rng.uniform(-0.2, 0.2, len(knots)))
    acc = np.interp(t, knots, rng.uniform(0.0, 3.0, len(knots)))
    return np.stack([steer, acc], 1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--car", default="yokomo1_sysid_car_parameters.yml")
    ap.add_argument("--disturbances", default=str(D.DEFAULT_SPEC))
    ap.add_argument("--observation", default=str(O.DEFAULT_SPEC))
    ap.add_argument("--commands")
    ap.add_argument("--out", default="episodes.npz")
    ap.add_argument("--plot")
    a = ap.parse_args()
    u = np.load(a.commands) if a.commands else random_commands(a.seconds, a.seed)
    r = simulate(u, a.n, a.seed, a.car, a.disturbances, a.observation)
    np.savez_compressed(a.out, **r)
    end = r["true"][:, -1, 6:8]
    print(f"{a.n} episodes of {len(u) * 0.04:.1f} s -> {a.out}; standard deviation of the final position {end.std(0).round(2)} m, "
          f"observed minus true v_x {np.std(r['observed'][..., 1] - r['true'][:, :-1, 1]):.3f} m/s")
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
        for i in range(a.n):
            ax[0].plot(*r["true"][i, :, 6:8].T, color="#2a78b5", lw=0.7, alpha=0.5)
        ax[0].set(title="true paths, same commands", xlabel="x (m)", ylabel="y (m)", aspect="equal")
        t = np.arange(len(u)) * 0.04
        ax[1].plot(t, r["true"][0, :-1, 1], color="#111111", lw=1.4, label="true")
        ax[1].plot(t, r["observed"][0, :, 1], color="#d1495b", lw=0.8, label="observed")
        ax[1].set(title="speed of the first episode", xlabel="time (s)", ylabel="v_x (m/s)")
        ax[1].legend(frameon=False)
        fig.savefig(a.plot, dpi=150)


if __name__ == "__main__":
    main()
