"""Lidar simulator (JAX): 2D scan of the car's laser by sphere tracing on the map's wall distance field, with the
noise model fitted to the 2026-11-16 IPZ53 bag (recordings_2026-11-17/lidar/: analyse.py, analyse2.py,
lidar_noise*.json). Parameters per episode from the `lidar` group of observation.yaml (vehicle_model/observation.py).

Real sensor (bag): 1081 beams over 270 deg (0.25 deg), 40 Hz, 25 ms scan, 18.8 ms sweep, range 0.02-30 m, mounted
0.27 m ahead of base_link (0.135 m ahead of the CoG). Against the SLAM map at the Cartographer pose:
  core residual 4.2 cm (< 0.5 m) growing to 11 cm at 3-8 m, strongly correlated over neighbouring beams (0.65 at 8 deg:
  mostly the scan-level pose error, which the simulator gets from casting at the TRUE pose while T sees the observed
  pose), bias +3.4..4.5 cm (partly the map cells), mount yaw 0.5 deg, no time offset vs the pose;
  outliers: 4.3 % long (through gaps / beyond thin walls), 1.7 % short in clusters (76 % of short outliers have a
  short neighbour: objects, people), dropouts 0.25 % (2.5 % at 5-8 m);
  self-hits: beams beyond |112 deg| read the car body (0.10 m) in 51 % of the scans.

Simulated: N_BEAMS beams evenly over the field of view (the real 1081 are 4.2 per simulated beam), then min-pooled
to the sectors T sees. Noise per beam: white (std + std_range * r, Student-t tails), per-scan correlated yaw
jitter, bias, motion distortion over the sweep, dropouts (read max range), long outliers (ray passes the wall),
short-outlier clusters (objects at a fraction of the true range), self-hit sector.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

FOV = np.radians(270.0)
N_BEAMS = 256
N_SECTORS = 64
MAX_RANGE = 10.0          # [m] what T sees (the sensor reads 30 m; farther walls carry little for driving)
MARCH = 48                # sphere-tracing iterations
ANGLES = jnp.asarray(-0.5 * FOV + FOV * (np.arange(N_BEAMS) + 0.5) / N_BEAMS, jnp.float32)

NEUTRAL = {"lidar_mount_x": 0.135, "lidar_mount_yaw": 0.0, "lidar_latency": 0.0, "lidar_sweep": 0.0,
           "lidar_std": 0.0, "lidar_std_range": 0.0, "lidar_bias": 0.0, "lidar_yaw_jitter": 0.0,
           "lidar_dropout": 0.0, "lidar_dropout_far": 0.0, "lidar_long": 0.0, "lidar_blobs": 0.0,
           "lidar_self_angle": float(np.pi), "lidar_self_prob": 0.0, "lidar_self_range": 0.1}


def cast_first(dist_fn, ox, oy, th, rmax=MAX_RANGE, march=MARCH, res=0.05):
    """First-hit ranges of rays from (ox, oy) in directions th (arbitrary broadcastable shape, e.g. (N_pl, 80))
    on wall distance field dist_fn(xy). Skips second-wall pass-through march for fast exact map queries."""
    dx, dy = jnp.cos(th), jnp.sin(th)
    ox, oy = jnp.broadcast_to(ox, th.shape), jnp.broadcast_to(oy, th.shape)

    def body(c, _):
        r, hit = c
        d = dist_fn(jnp.stack([ox + r * dx, oy + r * dy], -1))
        hit = hit | (d < 0.5 * res)
        r = jnp.where(hit, r, jnp.minimum(r + jnp.maximum(d - 0.5 * res, 0.25 * res), rmax))
        return (r, hit), None
    (r, hit), _ = jax.lax.scan(body, (jnp.zeros_like(th), jnp.zeros_like(th, bool)), None, length=march)
    return jnp.where(hit, r, rmax)


def cast(dist_fn, ox, oy, th, rmax=MAX_RANGE, march=MARCH, res=0.05):
    """Ranges of rays from (ox, oy) (scalars or (B,)) in directions th (B,) on a wall distance field dist_fn(xy).
    Returns (first hit, second hit) [m], the second = the next wall behind the first (for pass-through outliers)."""
    dx, dy = jnp.cos(th), jnp.sin(th)

    def march_from(r0):
        def body(c, _):
            r, hit = c
            d = dist_fn(jnp.stack([ox + r * dx, oy + r * dy], -1))
            hit = hit | (d < 0.5 * res)
            r = jnp.where(hit, r, jnp.minimum(r + jnp.maximum(d - 0.5 * res, 0.25 * res), rmax))
            return (r, hit), None
        (r, hit), _ = jax.lax.scan(body, (r0, jnp.zeros_like(r0, bool)), None, length=march)
        return jnp.where(hit, r, rmax)
    r1 = march_from(jnp.zeros_like(th))
    r2 = march_from(jnp.minimum(r1 + 0.15, rmax))     # step through the wall (walls are 1-3 cells)
    return r1, r2


def scan(dist_fn, pose, vel, op, key):
    """One scan. pose (3,) true pose of the simulator's reference point at the scan time (latency handled by the
    caller), vel (3,) [vx_world, vy_world, yaw_rate] for the sweep distortion. Returns beam ranges (N_BEAMS,)."""
    k = jax.random.split(key, 8)
    mx, myaw = op["lidar_mount_x"], op["lidar_mount_yaw"]
    # beam j is measured at -sweep * (1 - j / N) relative to the scan stamp (sweep runs from the first beam on)
    tb = -op["lidar_sweep"] * (1.0 - jnp.arange(N_BEAMS) / N_BEAMS)
    th0 = pose[2] + vel[2] * tb
    ox = pose[0] + vel[0] * tb + mx * jnp.cos(th0)
    oy = pose[1] + vel[1] * tb + mx * jnp.sin(th0)
    jit = op["lidar_yaw_jitter"] * jax.random.normal(k[0])
    th = th0 + myaw + jit + ANGLES
    r1, r2 = cast(dist_fn, ox, oy, th)
    # white noise (Student-t, 5 dof like the pose noise) growing with range, bias
    t = jax.random.t(k[1], 5.0, (N_BEAMS,)) * np.sqrt(3.0 / 5.0)
    r = r1 + op["lidar_bias"] + (op["lidar_std"] + op["lidar_std_range"] * r1) * t
    # long outliers: the ray passes the first wall (thin walls, gaps, glass)
    long_ = jax.random.uniform(k[2], (N_BEAMS,)) < op["lidar_long"]
    r = jnp.where(long_, r2, r)
    # short-outlier clusters: Poisson(blobs) objects per scan, 1-6 deg wide, at 25-90 % of the true range
    nb = 3
    centre = jax.random.uniform(k[3], (nb,), minval=-0.5 * FOV, maxval=0.5 * FOV)
    width = jnp.radians(jax.random.uniform(k[4], (nb,), minval=1.0, maxval=6.0))
    frac = jax.random.uniform(k[5], (nb,), minval=0.25, maxval=0.9)
    present = jnp.arange(nb) < jax.random.poisson(k[6], op["lidar_blobs"], ())
    inblob = present[:, None] & (jnp.abs(ANGLES[None] - centre[:, None]) < 0.5 * width[:, None])
    r = jnp.where(inblob.any(0), jnp.minimum(r, (frac[:, None] * r1[None]).max(0, where=inblob, initial=0.0)), r)
    # dropouts read max range (more of them far away)
    kd, ks, ks2 = jax.random.split(k[7], 3)
    p_drop = op["lidar_dropout"] + op["lidar_dropout_far"] * jnp.maximum(r1 - 4.0, 0.0) / 4.0
    r = jnp.where(jax.random.uniform(kd, (N_BEAMS,)) < p_drop, MAX_RANGE, r)
    # self-hit sector: beams beyond |self_angle| read the car body in a share of the scans
    body = (jnp.abs(ANGLES) > op["lidar_self_angle"]) & (jax.random.uniform(ks, ()) < op["lidar_self_prob"])
    r = jnp.where(body, op["lidar_self_range"] + 0.01 * jax.random.normal(ks2, (N_BEAMS,)), r)
    return jnp.clip(r, 0.02, MAX_RANGE)


def sectors(r):
    """(..., N_BEAMS) -> (..., N_SECTORS) min-pooled, scaled to [0, 1] by MAX_RANGE."""
    return r.reshape(r.shape[:-1] + (N_SECTORS, -1)).min(-1) / MAX_RANGE
