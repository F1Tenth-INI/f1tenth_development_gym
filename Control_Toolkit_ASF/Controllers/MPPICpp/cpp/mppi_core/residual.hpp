// MLP residual over the car model, trained live on the car's transitions (residual_learner.py):
//   next state = car_step(state, control) + net(features of the last 3 states and controls)
// Features per step: [yaw rate, v_x, v_y, steering angle, steering command, acceleration command], oldest step first.
// Outputs: [yaw rate, v_x, heading, dx, dy (frame of the car before the step), v_y].
#pragma once

#include <cmath>

#include "car_model.hpp"

namespace mppi {

constexpr int RES_NF = 6;             // features per step
constexpr int RES_NIN = 3 * RES_NF;
constexpr int RES_NOUT = 6;
constexpr int RES_NH = 64;            // two hidden layers of this size, ReLU

struct ResidualNet {
    // Weights by input: column j holds what input j adds to every unit, so the inner loops vectorize without fast-math
    float A1[RES_NIN][RES_NH], a1[RES_NH], A2[RES_NH][RES_NH], a2[RES_NH], A3[RES_NH][RES_NOUT], a3[RES_NOUT];
    float xm[RES_NIN], xs[RES_NIN], ym[RES_NOUT], ys[RES_NOUT];  // normalization
    float R[RES_NH + 1][RES_NH + 1];  // uncertainty = |sum_j phi_j R[j]|, phi: second hidden layer and 1 (residual_learner.py)
    float lo[RES_NOUT], hi[RES_NOUT];  // range of the normalized residuals seen in training: the net extrapolates without bound

    // uncertainty (may be null): 1 is the 90 % quantile over the training data, larger is less familiar
    void operator()(const float* x, float* y, float* uncertainty) const {
        float h1[RES_NH], h2[RES_NH], o[RES_NOUT];
        for (int i = 0; i < RES_NH; ++i) h1[i] = a1[i];
        for (int j = 0; j < RES_NIN; ++j) {
            const float v = (x[j] - xm[j]) / xs[j];
            for (int i = 0; i < RES_NH; ++i) h1[i] += v * A1[j][i];
        }
        for (int i = 0; i < RES_NH; ++i) h2[i] = a2[i];
        for (int j = 0; j < RES_NH; ++j) {
            if (h1[j] <= 0.f) continue;
            for (int i = 0; i < RES_NH; ++i) h2[i] += h1[j] * A2[j][i];
        }
        for (int i = 0; i < RES_NOUT; ++i) o[i] = a3[i];
        for (int j = 0; j < RES_NH; ++j) {
            if (h2[j] <= 0.f) continue;
            for (int i = 0; i < RES_NOUT; ++i) o[i] += h2[j] * A3[j][i];
        }
        for (int i = 0; i < RES_NOUT; ++i) y[i] = clip(o[i], lo[i], hi[i]) * ys[i] + ym[i];
        if (!uncertainty) return;
        float r[RES_NH + 1], sum = 0.f;
        for (int i = 0; i <= RES_NH; ++i) r[i] = R[RES_NH][i];
        for (int j = 0; j < RES_NH; ++j) {
            if (h2[j] <= 0.f) continue;
            for (int i = 0; i <= RES_NH; ++i) r[i] += h2[j] * R[j][i];
        }
        for (int i = 0; i <= RES_NH; ++i) sum += r[i] * r[i];
        *uncertainty = std::sqrt(sum);
    }
};

// car_step plus the residual (net may be null: car_step alone). window: features of the last 3 steps, the two before
// this one must be in window[RES_NF ...]; it is shifted by one step here.
// excess (may be null): how far the uncertainty of the correction is above that of the training data, 0 within.
inline void residual_car_step(float* s, const float* u, float* window, const ResidualNet* net, const CarParams& p,
                              float dt, int substeps, bool motor_pid, float* excess = nullptr) {
    if (excess) *excess = 0.f;
    if (!net) {
        car_step(s, u, p, dt, substeps, motor_pid);
        return;
    }
    for (int i = 0; i < 2 * RES_NF; ++i) window[i] = window[i + RES_NF];
    float* f = window + 2 * RES_NF;
    f[0] = s[ANGULAR_VEL_Z];
    f[1] = s[LINEAR_VEL_X];
    f[2] = s[LINEAR_VEL_Y];
    f[3] = s[STEERING_ANGLE];
    f[4] = u[0];
    f[5] = u[1];
    float y[RES_NOUT], uncertainty = 0.f;
    (*net)(window, y, excess ? &uncertainty : nullptr);
    const float c = s[POSE_THETA_COS], sn = s[POSE_THETA_SIN];
    car_step(s, u, p, dt, substeps, motor_pid);
    // Slower than 0.5 m/s nothing is learned (residual_learner.py), so the correction fades out from 1 to 0.5 m/s
    const float g = clip((std::fabs(s[LINEAR_VEL_X]) - 0.5f) / 0.5f, 0.f, 1.f);
    // Not faded out: standing still is unfamiliar too. Were it free, the car would rather not pull away
    if (excess && uncertainty > 1.f) *excess = uncertainty - 1.f;
    s[ANGULAR_VEL_Z] += g * y[0];
    s[LINEAR_VEL_X] += g * y[1];
    s[LINEAR_VEL_Y] += g * y[5];
    s[POSE_THETA] = wrap_angle(s[POSE_THETA] + g * y[2]);
    s[POSE_THETA_COS] = std::cos(s[POSE_THETA]);
    s[POSE_THETA_SIN] = std::sin(s[POSE_THETA]);
    s[POSE_X] += g * (c * y[3] - sn * y[4]);
    s[POSE_Y] += g * (sn * y[3] + c * y[4]);
    s[SLIP_ANGLE] = std::atan(s[LINEAR_VEL_Y] / (s[LINEAR_VEL_X] < 1.0e-3f ? 1.0e-3f : s[LINEAR_VEL_X]));
}

}  // namespace mppi
