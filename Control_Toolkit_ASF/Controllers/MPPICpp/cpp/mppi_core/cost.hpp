// Costs: port of Control_Toolkit_ASF/Controllers/MPPILite/shared_cost_jax.py for one state.
#pragma once

#include "car_model.hpp"

namespace mppi {

// Waypoint row layout (utilities/waypoint_utils.py)
constexpr int NWP = 10;
enum WaypointIndex { WP_X = 1, WP_Y = 2, WP_PSI = 3, WP_VX = 5, WP_D_RIGHT = 8, WP_D_LEFT = 9 };

// Same order as COST_WEIGHT_NAMES in mppi_sycl_planner.py
struct CostWeights {
    float lateral, heading, speed, speed_factor, progress;
    float border, border_margin, wall, wall_margin, crash, crash_margin;
    float angular_control, translational_control, angular_smoothness, translational_smoothness;
    float terminal_lateral, terminal_heading, terminal_speed, terminal_speed_factor;
    float terminal_heading_bound, terminal_max_heading;
    float temperature;
};
constexpr int N_COST_WEIGHTS = sizeof(CostWeights) / sizeof(float);
static_assert(N_COST_WEIGHTS == 22, "update COST_WEIGHT_NAMES in mppi_sycl_planner.py");

// Wall distance grid (row 0 = lowest y) and the car's body corners, see shared_cost_jax.load_wall_map
struct WallMap {
    const float* distance;
    int height, width;
    float origin_x, origin_y, rot_cos, rot_sin, resolution;
    float corners[4][2];  // rl, rr, fr, fl in the car frame
};

// Distance from the closest body corner to a wall. Points outside the map count as in the wall.
template <typename T>
inline T wall_distance(const T* s, const WallMap& wm) {
    using std::cos; using std::floor; using std::sin;
    const T c = cos(s[POSE_THETA]), sn = sin(s[POSE_THETA]);
    T result = T(0);
    for (int k = 0; k < 4; ++k) {
        const float cx = wm.corners[k][0], cy = wm.corners[k][1];
        const T x = s[POSE_X] + c * cx - sn * cy - wm.origin_x;
        const T y = s[POSE_Y] + sn * cx + c * cy - wm.origin_y;
        // Bilinear between cell centres
        const T u = (x * wm.rot_cos + y * wm.rot_sin) / wm.resolution - 0.5f;
        const T v = (-x * wm.rot_sin + y * wm.rot_cos) / wm.resolution - 0.5f;
        const float uf = value(u), vf = value(v);
        T d = T(0);
        if (uf >= -0.5f && uf < wm.width - 0.5f && vf >= -0.5f && vf < wm.height - 0.5f) {
            const int col = static_cast<int>(floor(uf)), row = static_cast<int>(floor(vf));
            const T fu = u - float(col), fv = v - float(row);
            auto at = [&](int r, int cc) {
                r = r < 0 ? 0 : (r > wm.height - 1 ? wm.height - 1 : r);
                cc = cc < 0 ? 0 : (cc > wm.width - 1 ? wm.width - 1 : cc);
                return wm.distance[r * wm.width + cc];
            };
            d = (T(1) - fv) * ((T(1) - fu) * at(row, col) + fu * at(row, col + 1))
                + fv * ((T(1) - fu) * at(row + 1, col) + fu * at(row + 1, col + 1));
        }
        if (k == 0 || d < result) result = d;
    }
    return result;
}

// Nearest waypoint, signed lateral offset (left positive) and heading error to the raceline
template <typename T>
inline const float* raceline_errors(const T* s, const float* waypoints, int n_waypoints, T& lateral, T& heading_error) {
    using std::cos; using std::sin;
    // The search is discrete (no gradient), so it runs on plain floats
    const float x = value(s[POSE_X]), y = value(s[POSE_Y]);
    int best = 0;
    float best_d = 0.f;
    for (int i = 0; i < n_waypoints; ++i) {
        const float dx = x - waypoints[i * NWP + WP_X];
        const float dy = y - waypoints[i * NWP + WP_Y];
        const float d = dx * dx + dy * dy;
        if (i == 0 || d < best_d) { best_d = d; best = i; }  // first minimum, like argmin
    }
    const float* wp = waypoints + best * NWP;
    const float psi = wp[WP_PSI];
    const T dx = s[POSE_X] - wp[WP_X];
    const T dy = s[POSE_Y] - wp[WP_Y];
    lateral = -std::sin(psi) * dx + std::cos(psi) * dy;
    heading_error = wrap_angle(s[POSE_THETA] - psi);
    return wp;
}

template <typename T>
inline T stage_cost(const T* s, const T* u, const float* waypoints, int n_waypoints, const CostWeights& w,
                    const WallMap& wm) {
    using std::cos; using std::fabs;
    T lateral, heading_error;
    const float* wp = raceline_errors(s, waypoints, n_waypoints, lateral, heading_error);

    const T left = wp[WP_D_LEFT] - lateral, right = wp[WP_D_RIGHT] + lateral;
    const T edge_distance = left < right ? left : right;
    const T border_cost = w.border * sq(relu(w.border_margin - edge_distance));

    const T wall_d = wall_distance(s, wm);
    const T wall_cost = w.wall * sq(relu(w.wall_margin - wall_d));
    const T crash_cost = wall_d < T(w.crash_margin) ? T(w.crash) : T(0);

    const T v = s[LINEAR_VEL_X];
    const T speed_cost = w.speed * sq(v - w.speed_factor * wp[WP_VX]);
    const T progress_cost = -w.progress * v * cos(heading_error);

    const T tracking_cost = w.lateral * sq(lateral) + w.heading * sq(heading_error);
    const T control_cost = w.angular_control * fabs(u[0]) + w.translational_control * fabs(u[1]);
    return tracking_cost + speed_cost + progress_cost + border_cost + wall_cost + crash_cost + control_cost;
}

// Soft terminal set: near the raceline, heading within terminal_max_heading, not faster than the waypoint speed
template <typename T>
inline T terminal_cost(const T* s, const float* waypoints, int n_waypoints, const CostWeights& w) {
    using std::fabs;
    T lateral, heading_error;
    const float* wp = raceline_errors(s, waypoints, n_waypoints, lateral, heading_error);
    const T tracking_cost = w.terminal_lateral * sq(lateral) + w.terminal_heading * sq(heading_error);
    const T heading_bound_cost = w.terminal_heading_bound * sq(relu(fabs(heading_error) - w.terminal_max_heading));
    const T speed_cost = w.terminal_speed * sq(relu(s[LINEAR_VEL_X] - w.terminal_speed_factor * wp[WP_VX]));
    return tracking_cost + heading_bound_cost + speed_cost;
}

// Penalizes control changes within the horizon (added to the cost of step t for t >= 1)
template <typename T>
inline T smoothness_cost(const T* u, const T* u_prev, const CostWeights& w) {
    return w.angular_smoothness * sq(u[0] - u_prev[0]) + w.translational_smoothness * sq(u[1] - u_prev[1]);
}

}  // namespace mppi
