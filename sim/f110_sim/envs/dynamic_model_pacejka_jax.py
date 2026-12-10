"""JAX Pacejka car dynamics aligned with SI_Toolkit_ASF/car_model.py (ODE_TF reference).

Matches ODE:pacejka, ODE:ks, and ODE:ks_pacejka from car_model when used with the same
servo PID, acceleration constraints, and control interpretation as base_classes.ODE_TF.
"""
import jax
import jax.numpy as jnp
from functools import partial
from utilities.Settings import Settings


def _wrap_angle_rad(angle):
    """Wrap heading to [-pi, pi]."""
    return jnp.arctan2(jnp.sin(angle), jnp.cos(angle))


def _steering_constraints(delta, delta_dot, s_min, s_max, sv_min, sv_max):
    at_min = jnp.logical_and(delta <= s_min, delta_dot <= 0.0)
    at_max = jnp.logical_and(delta >= s_max, delta_dot >= 0.0)
    allowed = jnp.logical_not(jnp.logical_or(at_min, at_max))
    delta_dot = delta_dot * allowed.astype(delta_dot.dtype)
    return jnp.clip(delta_dot, sv_min, sv_max)


def _accl_constraints(v_x, accl, a_min, a_max, v_min, v_max, v_switch, mu, g_):
    vel = jnp.where(v_x == 0.0, 1.0e-4, v_x)
    pos_limit = jnp.where(
        vel > v_switch,
        a_max * v_switch / vel,
        a_max,
    )
    v_too_low = jnp.logical_and(v_x < v_min, accl < 0.0)
    v_too_high = jnp.logical_and(v_x > v_max, accl > 0.0)
    accl = jnp.where(jnp.logical_or(v_too_low, v_too_high), 0.0, accl)
    accl = jnp.clip(accl, a_min, pos_limit)
    max_a_friction = mu * g_
    return jnp.clip(accl, -max_a_friction, max_a_friction)


def _servo_proportional(desired_steering_angle, delta, servo_p, steering_diff_low, sv_min, sv_max):
    steering_angle_difference = desired_steering_angle - delta
    active = jnp.abs(steering_angle_difference) > steering_diff_low
    delta_dot = active.astype(jnp.float32) * (steering_angle_difference * servo_p)
    return jnp.clip(delta_dot, sv_min, sv_max)


def _smooth_sign_vx(v_x, v_dead):
    """Smooth sign for longitudinal resistance (avoids reversing at rest)."""
    return v_x / jnp.sqrt(v_x * v_x + v_dead * v_dead)


def _apply_longitudinal_multipliers(v_x_dot, brake_multiplier, accel_multiplier):
    """Differentiable brake/accel scaling (tanh form; stable for large |v_x_dot|)."""
    tanh_term = jnp.tanh(25.0 * v_x_dot)
    sig_neg = 0.5 * (1.0 - tanh_term)
    sig_pos = 0.5 * (1.0 + tanh_term)
    neutral = jnp.maximum(0.0, 1.0 - sig_neg - sig_pos)
    scale = sig_neg * brake_multiplier + sig_pos * accel_multiplier + neutral
    return v_x_dot * scale


def _apply_steering_multiplier(desired_steering_angle, steering_multiplier):
    """Scale commanded steering angle (recorded control input)."""
    return desired_steering_angle * steering_multiplier


def _rolling_resistance_accel(v_x, c_rr, g_, v_dead):
    return -c_rr * g_ * _smooth_sign_vx(v_x, v_dead)


def _cornering_resistance_accel(v_x, F_yf, F_yr, m, curve_resistance_factor, v_dead):
    lateral_force_magnitude = jnp.sqrt(F_yf * F_yf + F_yr * F_yr)
    return -curve_resistance_factor * lateral_force_magnitude / m * _smooth_sign_vx(v_x, v_dead)


def _pacejka_lateral_forces(v_x, v_y, psi_dot, delta, v_x_dot,
                            lf, lr, h_cg, m, g_, B_f, C_f, D_f, E_f, B_r, C_r, D_r, E_r, mu):
    # |v_x| and sign(v_x) * delta keep the slip angles valid when driving in reverse.
    v_x_safe = jnp.maximum(jnp.abs(v_x), 1.0e-3)
    alpha_f = -jnp.arctan((v_y + psi_dot * lf) / v_x_safe) + jnp.sign(v_x) * delta
    alpha_r = -jnp.arctan((v_y - psi_dot * lr) / v_x_safe)

    F_zf = m * (-v_x_dot * h_cg + g_ * lr) / (lr + lf)
    F_zr = m * (v_x_dot * h_cg + g_ * lf) / (lr + lf)

    F_yf = mu * F_zf * D_f * jnp.sin(
        C_f * jnp.arctan(B_f * alpha_f - E_f * (B_f * alpha_f - jnp.arctan(B_f * alpha_f))))
    F_yr = mu * F_zr * D_r * jnp.sin(
        C_r * jnp.arctan(B_r * alpha_r - E_r * (B_r * alpha_r - jnp.arctan(B_r * alpha_r))))

    # Friction ellipse: drive/brake force uses part of the tyre grip, the rest is left for
    # cornering. 4WD with load-proportional force split -> same derating on both axles.
    lat_scale = jnp.sqrt(jnp.maximum(1.0 - (v_x_dot / (mu * g_)) ** 2, 1.0e-4))
    return F_yf * lat_scale, F_yr * lat_scale


def _pacejka_step(s_x, s_y, delta, v_x, v_y, psi, psi_dot, delta_dot, v_x_dot,
                  lf, lr, h_cg, m, I_z, g_, B_f, C_f, D_f, E_f, B_r, C_r, D_r, E_r,
                  mu, s_min, s_max, dt_sub, curve_resistance_factor=0.0, v_dead=0.05):
    F_yf, F_yr = _pacejka_lateral_forces(
        v_x, v_y, psi_dot, delta, v_x_dot, lf, lr, h_cg, m, g_, B_f, C_f, D_f, E_f, B_r, C_r, D_r, E_r, mu)
    v_x_dot = v_x_dot + jax.lax.stop_gradient(
        _cornering_resistance_accel(v_x, F_yf, F_yr, m, curve_resistance_factor, v_dead))
    max_a_friction = mu * g_
    v_x_dot = jnp.clip(v_x_dot, -max_a_friction, max_a_friction)

    d_s_x = v_x * jnp.cos(psi) - v_y * jnp.sin(psi)
    d_s_y = v_x * jnp.sin(psi) + v_y * jnp.cos(psi)
    d_psi = psi_dot
    # Single-track model in the body frame: front lateral force acts perpendicular to the
    # steered wheel, and v_y * psi_dot / -v_x * psi_dot rotate the velocity vector without
    # adding energy.
    d_v_x = v_x_dot - F_yf * jnp.sin(delta) / m + v_y * psi_dot
    d_v_y = (F_yr + F_yf * jnp.cos(delta)) / m - v_x * psi_dot
    d_psi_dot = (-lr * F_yr + lf * F_yf * jnp.cos(delta)) / I_z

    s_x = s_x + dt_sub * d_s_x
    s_y = s_y + dt_sub * d_s_y
    delta = jnp.clip(delta + dt_sub * delta_dot, s_min, s_max)
    v_x = v_x + dt_sub * d_v_x
    v_y = v_y + dt_sub * d_v_y
    psi = _wrap_angle_rad(psi + dt_sub * d_psi)
    psi_dot = psi_dot + dt_sub * d_psi_dot
    return s_x, s_y, delta, v_x, v_y, psi, psi_dot


def _ks_step(s_x, s_y, delta, v_x, v_y, psi, delta_dot, v_x_dot,
             lr, l_wb, s_min, s_max, dt_sub):
    # Kinematic bicycle referenced at the CoG (like the Pacejka model): the state is the
    # speed v, the steering only sets its direction beta, so steering does not change |v|.
    v = jnp.where(v_x < 0.0, -1.0, 1.0) * jnp.sqrt(v_x * v_x + v_y * v_y)
    beta = jnp.arctan(jnp.tan(delta) * lr / l_wb)
    s_x_dot = v * jnp.cos(psi + beta)
    s_y_dot = v * jnp.sin(psi + beta)
    psi_dot = v * jnp.cos(beta) * jnp.tan(delta) / l_wb

    s_x = s_x + dt_sub * s_x_dot
    s_y = s_y + dt_sub * s_y_dot
    delta = jnp.clip(delta + dt_sub * delta_dot, s_min, s_max)
    v = v + dt_sub * v_x_dot
    psi = _wrap_angle_rad(psi + dt_sub * psi_dot)
    # v_x, v_y and yaw rate are algebraic in the kinematic model (no stale yaw rate at low speed).
    beta = jnp.arctan(jnp.tan(delta) * lr / l_wb)
    v_x = v * jnp.cos(beta)
    v_y = v * jnp.sin(beta)
    angular_vel_z = v_x * jnp.tan(delta) / l_wb
    return s_x, s_y, delta, v_x, v_y, psi, angular_vel_z


def _next_step_output(psi_dot, v_x, v_y, psi, s_x, s_y, delta):
    v_x_safe = jnp.where(v_x < 1.0e-3, 1.0e-3, v_x)
    slip_angle = jnp.arctan(v_y / v_x_safe)
    return jnp.array([
        psi_dot, v_x, v_y, psi, jnp.cos(psi), jnp.sin(psi),
        s_x, s_y, slip_angle, delta,
    ], dtype=jnp.float32)


def _blend_states_circular_yaw(s_ks, s_pacejka, weight):
    """Linear blend for dynamic states; circular blend for yaw (avoids pi-wrap artifacts)."""
    w = weight
    blended = (1.0 - w) * s_ks + w * s_pacejka
    sin_yaw = (1.0 - w) * jnp.sin(s_ks[3]) + w * jnp.sin(s_pacejka[3])
    cos_yaw = (1.0 - w) * jnp.cos(s_ks[3]) + w * jnp.cos(s_pacejka[3])
    psi = jnp.arctan2(sin_yaw, cos_yaw)
    blended = blended.at[3].set(psi)
    blended = blended.at[4].set(jnp.cos(psi))
    blended = blended.at[5].set(jnp.sin(psi))
    return blended


@partial(jax.jit, static_argnames=['intermediate_steps', 'ode_model'])
def car_dynamics_pacejka_jax(state, control, car_params, dt, intermediate_steps=1,
                             ode_model='ODE:ks_pacejka'):
    """Advance car dynamics (ODE_TF-equivalent).

    Args:
        state: [psi_dot, v_x, v_y, psi, cos, sin, s_x, s_y, slip, delta]
        control: [desired_steering_angle, translational_control]
                 translational_control is acceleration unless MOTOR_PID_IN_CAR_MODEL.
        car_params: VehicleParameters.to_np_array()
        dt: integration timestep
        intermediate_steps: substeps per call (matches car_model.intermediate_steps)
        ode_model: 'ODE:pacejka', 'ODE:ks', or 'ODE:ks_pacejka' (Settings.ODE_MODEL_OF_CAR_DYNAMICS)
    """
    mu, lf, lr, h_cg, m, I_z, g_, B_f, C_f, D_f, E_f, B_r, C_r, D_r, E_r, \
        servo_p, s_min, s_max, sv_min, sv_max, a_min, a_max, v_min, v_max, v_switch = car_params[:25]
    steering_diff_low = car_params[25] if car_params.shape[0] > 25 else jnp.float32(0.0)
    c_rr = car_params[26] if car_params.shape[0] > 26 else jnp.float32(0.0)
    v_dead = car_params[27] if car_params.shape[0] > 27 else jnp.float32(0.05)
    curve_resistance_factor = car_params[28] if car_params.shape[0] > 28 else jnp.float32(0.0)
    brake_multiplier = car_params[29] if car_params.shape[0] > 29 else jnp.float32(1.0)
    accel_multiplier = car_params[30] if car_params.shape[0] > 30 else jnp.float32(1.0)
    steering_multiplier = car_params[31] if car_params.shape[0] > 31 else jnp.float32(1.0)
    l_wb = lf + lr
    dt_sub = dt / intermediate_steps
    use_speed_pi = Settings.MOTOR_PID_IN_CAR_MODEL
    use_ks = ode_model in ('ODE:ks', 'ODE:ks_pacejka')
    use_pacejka = ode_model in ('ODE:pacejka', 'ODE:ks_pacejka')
    use_blend = ode_model == 'ODE:ks_pacejka'

    def single_step(carry, _):
        state_in, speed_error_integral = carry
        psi_dot, v_x, v_y, psi, _, _, s_x, s_y, _, delta = state_in
        desired_steering_angle, translational_control = control
        desired_steering_angle = _apply_steering_multiplier(
            desired_steering_angle, steering_multiplier)

        delta_dot = _servo_proportional(
            desired_steering_angle, delta, servo_p, steering_diff_low, sv_min, sv_max)
        delta_dot = _steering_constraints(delta, delta_dot, s_min, s_max, sv_min, sv_max)

        if use_speed_pi:
            speed_kp = 10.0 * a_max / jnp.maximum(v_max, 1e-3)
            speed_ki = 0.5 * speed_kp
            speed_error = translational_control - v_x
            speed_error_integral = jnp.clip(
                speed_error_integral + speed_error * dt_sub, -5.0, 5.0)
            v_x_dot = speed_kp * speed_error + speed_ki * speed_error_integral
        else:
            v_x_dot = translational_control
            speed_error_integral = speed_error_integral

        v_x_dot = _apply_longitudinal_multipliers(v_x_dot, brake_multiplier, accel_multiplier)
        v_x_dot = _accl_constraints(v_x, v_x_dot, a_min, a_max, v_min, v_max, v_switch, mu, g_)
        v_x_dot = v_x_dot + jax.lax.stop_gradient(
            _rolling_resistance_accel(v_x, c_rr, g_, v_dead))
        max_a_friction = mu * g_
        v_x_dot = jnp.clip(v_x_dot, -max_a_friction, max_a_friction)

        if use_pacejka:
            p_s_x, p_s_y, p_delta, p_v_x, p_v_y, p_psi, p_psi_dot = _pacejka_step(
                s_x, s_y, delta, v_x, v_y, psi, psi_dot, delta_dot, v_x_dot,
                lf, lr, h_cg, m, I_z, g_, B_f, C_f, D_f, E_f, B_r, C_r, D_r, E_r,
                mu, s_min, s_max, dt_sub, curve_resistance_factor, v_dead)
            s_pacejka = _next_step_output(p_psi_dot, p_v_x, p_v_y, p_psi, p_s_x, p_s_y, p_delta)
        else:
            s_pacejka = state_in

        if use_ks:
            k_s_x, k_s_y, k_delta, k_v_x, k_v_y, k_psi, k_angular_vel_z = _ks_step(
                s_x, s_y, delta, v_x, v_y, psi, delta_dot, v_x_dot,
                lr, l_wb, s_min, s_max, dt_sub)
            s_ks = _next_step_output(k_angular_vel_z, k_v_x, k_v_y, k_psi, k_s_x, k_s_y, k_delta)
        else:
            s_ks = state_in

        if use_blend:
            # Kinematic model only when slow AND not sliding: it assumes zero lateral wheel
            # velocity, so a slide (> ~0.5 m/s at an axle) stays in the dynamic model instead
            # of being stopped in one step. Sliding > 0.5 m/s implies a speed at which the
            # explicit Euler step of the dynamic model is stable (>~ 0.25 m/s).
            speed = jnp.sqrt(v_x * v_x + v_y * v_y)
            slide_f = (v_y + lf * psi_dot) * jnp.cos(delta) - v_x * jnp.sin(delta)
            slide_r = v_y - lr * psi_dot
            slide = jnp.maximum(jnp.abs(slide_f), jnp.abs(slide_r))
            w_speed = 1.0 / (1.0 + jnp.exp(-4.8 * (speed - 1.75)))
            w_slide = 1.0 / (1.0 + jnp.exp(-10.0 * (slide - 0.5)))
            weight = 1.0 - (1.0 - w_speed) * (1.0 - w_slide)
            next_state = _blend_states_circular_yaw(s_ks, s_pacejka, weight)
        elif use_pacejka:
            next_state = s_pacejka
        else:
            next_state = s_ks

        return (next_state, speed_error_integral), None

    init_carry = (state, jnp.array(0.0, dtype=jnp.float32))
    final_carry, _ = jax.lax.scan(single_step, init_carry, None, length=intermediate_steps)
    return final_carry[0]


# Standstill hold (static friction / parking brake). The slip angles are singular at v = 0, so the
# discretised tyre model creeps instead of resting. Below these limits the car is set to exact rest.
HOLD_SPEED = 0.05      # [m/s]
HOLD_YAW_RATE = 0.3    # [rad/s]
HOLD_ACCEL = 0.3       # [m/s^2] after the ESC multipliers; a larger command releases the hold


@partial(jax.jit, static_argnames=['ode_model'])
def car_dynamics_with_standstill_hold(state, control, car_params, dt, ode_model='ODE:ks_pacejka'):
    """One simulator step: ``car_dynamics_pacejka_jax`` plus the standstill hold.

    At rest with a command below ``HOLD_ACCEL`` the pose does not change, so rest is an exactly
    invariant set. Not part of ``car_dynamics_pacejka_jax``: gradient-based planners
    differentiate that function, and the hold has zero gradient at rest.
    """
    next_state = car_dynamics_pacejka_jax(state, control, car_params, dt, intermediate_steps=1, ode_model=ode_model)
    if Settings.MOTOR_PID_IN_CAR_MODEL:  # the command is a speed, not an acceleration
        return next_state
    brake_multiplier = car_params[29] if car_params.shape[0] > 29 else 1.0
    accel_multiplier = car_params[30] if car_params.shape[0] > 30 else 1.0
    accel = _apply_longitudinal_multipliers(control[1], brake_multiplier, accel_multiplier)
    hold = ((jnp.hypot(state[1], state[2]) < HOLD_SPEED) & (jnp.abs(state[0]) < HOLD_YAW_RATE)
            & (jnp.abs(accel) < HOLD_ACCEL))
    held = jnp.asarray(state, next_state.dtype).at[jnp.array([0, 1, 2, 8])].set(0.0).at[9].set(next_state[9])
    return jnp.where(hold, held, next_state)


def car_dynamics_pacejka_jax_from_settings(state, control, car_params, dt, intermediate_steps=1):
    """Simulator step for Settings.ODE_MODEL_OF_CAR_DYNAMICS, including the standstill hold."""
    for _ in range(intermediate_steps):
        state = car_dynamics_with_standstill_hold(
            state, control, car_params, dt / intermediate_steps,
            ode_model=Settings.ODE_MODEL_OF_CAR_DYNAMICS)
    return state
