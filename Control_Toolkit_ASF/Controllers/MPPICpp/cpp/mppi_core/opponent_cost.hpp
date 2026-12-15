// Opponent cost: port of Control_Toolkit_ASF/Controllers/MPPILite/opponent_cost_jax.py for one state.
// Parameters: MPPILite/opponent_cost_params.py (opponent_params_array, same field order as OpponentParams).
#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>

#include "car_model.hpp"

namespace mppi {

// Columns of an opponent prediction: x, y, heading[, follow, sigma_s, sigma_d] (the last three: lookup table only)
enum OpponentColumn { OPP_X = 0, OPP_Y = 1, OPP_PSI = 2, OPP_FOLLOW = 3, OPP_SIGMA_S = 4, OPP_SIGMA_D = 5 };
constexpr int MAX_OPPONENT_COLUMNS = 6;

// Same order as OPPONENT_PARAM_NAMES in opponent_cost_params.py
struct OpponentParams {
    float longitudinal_contact, lateral_contact;  // half the summed car lengths / widths
    float proximity_weight, proximity_radius;
    float gap, crash_weight, lateral_sigma_margin;
    float trailing_gap, trailing_headway_s, trailing_weight, trailing_lateral_gate;
};
constexpr int N_OPPONENT_PARAMS = sizeof(OpponentParams) / sizeof(float);
static_assert(N_OPPONENT_PARAMS == 11, "update OPPONENT_PARAM_NAMES in opponent_cost_params.py");

// Predicted opponents of one control step: n (n, horizon, columns), entry t is the time after the ego's control t
struct Opponents {
    const float* data = nullptr;
    int n = 0, horizon = 0, columns = 0;
    OpponentParams params{};
};

// Host side: throws std::invalid_argument unless 0 <= n_opponents <= max_opponents and, with opponents, 3 to 6 columns
inline void check_opponents(int n_opponents, int columns, int max_opponents, const float* opponents) {
    if (n_opponents < 0 || n_opponents > max_opponents)
        throw std::invalid_argument("plan: " + std::to_string(n_opponents) + " opponents, at most "
                                    + std::to_string(max_opponents) + " (max_opponents)");
    if (n_opponents > 0 && (columns < OPP_PSI + 1 || columns > MAX_OPPONENT_COLUMNS || !opponents))
        throw std::invalid_argument("plan: opponent predictions need 3 to 6 columns");
}

// Cost of ego state s at horizon step t (after the control of step t), summed over the opponents
template <typename T>
inline T opponent_cost(const T* s, const Opponents& o, int t) {
    using std::cos; using std::exp; using std::fabs; using std::sin; using std::sqrt;
    const OpponentParams& p = o.params;
    const bool lookup_columns = o.columns > OPP_SIGMA_D;
    T total = T(0);
    for (int k = 0; k < o.n; ++k) {
        const float* opp = o.data + (size_t(k) * o.horizon + t) * o.columns;
        const T dx = s[POSE_X] - opp[OPP_X], dy = s[POSE_Y] - opp[OPP_Y];
        total += p.proximity_weight * exp(-(dx * dx + dy * dy) / p.proximity_radius);

        // Ego position in the opponent's frame
        const float c = std::cos(opp[OPP_PSI]), sn = std::sin(opp[OPP_PSI]);
        const T d_long = c * dx + sn * dy;  // > 0: ego ahead of the opponent
        const T d_lat = -sn * dx + c * dy;

        // Signed distance to the opponent's rectangle, widened by its lateral spread (1e-12: no NaN gradients)
        const float sigma_d = lookup_columns ? opp[OPP_SIGMA_D] : 0.f;
        const T gap_long = fabs(d_long) - p.longitudinal_contact;
        const T gap_lat = fabs(d_lat) - (p.lateral_contact + p.lateral_sigma_margin * sigma_d);
        const T outside = sqrt(sq(relu(gap_long)) + sq(relu(gap_lat)) + T(1e-12f));
        const T larger = gap_long > gap_lat ? gap_long : gap_lat;
        const T inside = larger < T(0) ? larger : T(0);
        total += p.crash_weight * relu(T(p.gap) - (outside + inside));

        // Following (lookup table): stay behind, with a speed-dependent gap, when the table says there is no room
        if (lookup_columns) {
            const T same_direction = sigmoid(cos(s[POSE_THETA] - opp[OPP_PSI]) / 0.2f);
            const T gap = p.trailing_gap + p.trailing_headway_s * relu(s[LINEAR_VEL_X]);
            const T follow = opp[OPP_FOLLOW] * sigmoid((p.trailing_lateral_gate - fabs(d_lat)) / 0.1f);
            total += p.trailing_weight * follow * same_direction * sq(relu(d_long + gap));
        }
    }
    return total;
}

}  // namespace mppi
