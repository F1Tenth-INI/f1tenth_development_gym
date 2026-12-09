// Car model: port of sim/f110_sim/envs/dynamic_model_pacejka_jax.car_dynamics_pacejka_jax with
// ode_model='ODE:pacejka' (the model the JAX MPPI planner uses), for one car.
#pragma once

#include "math.hpp"

namespace mppi {

// State layout (utilities/state_utilities.py, alphabetical)
enum StateIndex {
    ANGULAR_VEL_Z = 0,
    LINEAR_VEL_X = 1,
    LINEAR_VEL_Y = 2,
    POSE_THETA = 3,
    POSE_THETA_COS = 4,
    POSE_THETA_SIN = 5,
    POSE_X = 6,
    POSE_Y = 7,
    SLIP_ANGLE = 8,
    STEERING_ANGLE = 9,
};
constexpr int NX = 10;  // state size
constexpr int NU = 2;   // [desired steering angle, acceleration (or desired speed with motor_pid)]

// Same order as VehicleParameters.to_np_array() (32 floats)
struct CarParams {
    float mu, lf, lr, h_cg, m, I_z, g;
    float B_f, C_f, D_f, E_f, B_r, C_r, D_r, E_r;
    float servo_p, s_min, s_max, sv_min, sv_max;
    float a_min, a_max, v_min, v_max, v_switch;
    float steering_diff_low, c_rr, v_dead, curve_resistance_factor;
    float brake_multiplier, accel_multiplier, steering_multiplier;
};
static_assert(sizeof(CarParams) == 32 * sizeof(float), "CarParams must match VehicleParameters.to_np_array()");

// Advances s (NX) by dt with control u (NU), in `substeps` explicit Euler steps.
template <typename T>
inline void car_step(T* s, const T* u, const CarParams& p, float dt, int substeps, bool motor_pid) {
    using std::atan; using std::cos; using std::fabs; using std::sin; using std::sqrt; using std::tanh;

    T psi_dot = s[ANGULAR_VEL_Z], v_x = s[LINEAR_VEL_X], v_y = s[LINEAR_VEL_Y], psi = s[POSE_THETA];
    T s_x = s[POSE_X], s_y = s[POSE_Y], delta = s[STEERING_ANGLE];
    const T desired_steering_angle = u[0] * p.steering_multiplier;
    const T translational_control = u[1];
    const float dt_sub = dt / substeps;
    const float max_a_friction = p.mu * p.g;
    const float l = p.lf + p.lr;
    T speed_error_integral = T(0);

    for (int k = 0; k < substeps; ++k) {
        // Servo (proportional) and steering constraints
        const T steering_difference = desired_steering_angle - delta;
        T delta_dot = fabs(steering_difference) > T(p.steering_diff_low) ? steering_difference * p.servo_p : T(0);
        delta_dot = clip(delta_dot, p.sv_min, p.sv_max);
        const bool at_limit = (delta <= T(p.s_min) && delta_dot <= T(0)) || (delta >= T(p.s_max) && delta_dot >= T(0));
        if (at_limit) delta_dot = T(0);
        delta_dot = clip(delta_dot, p.sv_min, p.sv_max);

        T v_x_dot;
        if (motor_pid) {
            const float speed_kp = 10.0f * p.a_max / (p.v_max > 1e-3f ? p.v_max : 1e-3f);
            const float speed_ki = 0.5f * speed_kp;
            const T speed_error = translational_control - v_x;
            speed_error_integral = clip(speed_error_integral + speed_error * dt_sub, -5.0f, 5.0f);
            v_x_dot = speed_kp * speed_error + speed_ki * speed_error_integral;
        } else {
            v_x_dot = translational_control;
        }

        // Brake / accel multipliers (tanh form)
        const T tanh_term = tanh(T(25.0f) * v_x_dot);
        const T sig_neg = T(0.5f) * (T(1) - tanh_term);
        const T sig_pos = T(0.5f) * (T(1) + tanh_term);
        const T neutral = relu(T(1) - sig_neg - sig_pos);
        v_x_dot = v_x_dot * (sig_neg * p.brake_multiplier + sig_pos * p.accel_multiplier + neutral);

        // Acceleration constraints
        const T vel = v_x == T(0) ? T(1.0e-4f) : v_x;
        const T pos_limit = vel > T(p.v_switch) ? T(p.a_max * p.v_switch) / vel : T(p.a_max);
        if ((v_x < T(p.v_min) && v_x_dot < T(0)) || (v_x > T(p.v_max) && v_x_dot > T(0))) v_x_dot = T(0);
        v_x_dot = clip(v_x_dot, p.a_min, pos_limit);
        v_x_dot = clip(v_x_dot, -max_a_friction, max_a_friction);

        // Rolling resistance (no gradient, stop_gradient in the JAX model)
        const T smooth_sign = v_x / sqrt(v_x * v_x + p.v_dead * p.v_dead);
        v_x_dot = clip(v_x_dot + detach(-p.c_rr * p.g * smooth_sign), -max_a_friction, max_a_friction);

        // Pacejka lateral forces
        const T v_x_safe = fabs(v_x) > T(1.0e-3f) ? fabs(v_x) : T(1.0e-3f);
        const T sign_v_x = v_x > T(0) ? T(1) : (v_x < T(0) ? T(-1) : T(0));
        const T alpha_f = -atan((v_y + psi_dot * p.lf) / v_x_safe) + sign_v_x * delta;
        const T alpha_r = -atan((v_y - psi_dot * p.lr) / v_x_safe);
        const T F_zf = p.m * (-v_x_dot * p.h_cg + p.g * p.lr) / l;
        const T F_zr = p.m * (v_x_dot * p.h_cg + p.g * p.lf) / l;
        const T bf = p.B_f * alpha_f, br = p.B_r * alpha_r;
        T F_yf = p.mu * F_zf * p.D_f * sin(p.C_f * atan(bf - p.E_f * (bf - atan(bf))));
        T F_yr = p.mu * F_zr * p.D_r * sin(p.C_r * atan(br - p.E_r * (br - atan(br))));
        // Friction ellipse
        const T a_ratio = v_x_dot / max_a_friction;
        const T lat_arg = T(1) - a_ratio * a_ratio;
        const T lat_scale = sqrt(lat_arg > T(1.0e-4f) ? lat_arg : T(1.0e-4f));
        F_yf = F_yf * lat_scale;
        F_yr = F_yr * lat_scale;

        // Cornering resistance (no gradient, stop_gradient in the JAX model)
        const T cornering = detach(-p.curve_resistance_factor * sqrt(F_yf * F_yf + F_yr * F_yr) / p.m * smooth_sign);
        const T v_x_dot_p = clip(v_x_dot + cornering, -max_a_friction, max_a_friction);

        const T cos_delta = cos(delta), sin_delta = sin(delta);
        const T cos_psi = cos(psi), sin_psi = sin(psi);
        const T d_s_x = v_x * cos_psi - v_y * sin_psi;
        const T d_s_y = v_x * sin_psi + v_y * cos_psi;
        const T d_v_x = v_x_dot_p - F_yf * sin_delta / p.m + v_y * psi_dot;
        const T d_v_y = (F_yr + F_yf * cos_delta) / p.m - v_x * psi_dot;
        const T d_psi_dot = (-p.lr * F_yr + p.lf * F_yf * cos_delta) / p.I_z;

        s_x = s_x + dt_sub * d_s_x;
        s_y = s_y + dt_sub * d_s_y;
        delta = clip(delta + dt_sub * delta_dot, p.s_min, p.s_max);
        psi = wrap_angle(psi + dt_sub * psi_dot);
        psi_dot = psi_dot + dt_sub * d_psi_dot;
        v_x = v_x + dt_sub * d_v_x;
        v_y = v_y + dt_sub * d_v_y;
    }

    s[ANGULAR_VEL_Z] = psi_dot;
    s[LINEAR_VEL_X] = v_x;
    s[LINEAR_VEL_Y] = v_y;
    s[POSE_THETA] = psi;
    s[POSE_THETA_COS] = cos(psi);
    s[POSE_THETA_SIN] = sin(psi);
    s[POSE_X] = s_x;
    s[POSE_Y] = s_y;
    s[SLIP_ANGLE] = atan(v_y / (v_x < T(1.0e-3f) ? T(1.0e-3f) : v_x));
    s[STEERING_ANGLE] = delta;
}

}  // namespace mppi
