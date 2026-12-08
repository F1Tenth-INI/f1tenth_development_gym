// Small math helpers shared by the car model and the costs.
//
// Everything in mppi_core is plain C++ (no SYCL), templated on the scalar type T, so the same code runs in
// SYCL kernels, in host-side tests and later with dual numbers (to check the RPGD adjoint).
// Unqualified calls (sin, atan, ...) after `using std::...` let a dual-number type supply its own overloads.
#pragma once

#include <cmath>

namespace mppi {

// Value of a scalar for discrete decisions (branches, array indices). Dual-number types overload this.
inline float value(float x) { return x; }

// jnp.clip semantics: min(max(x, lo), hi)
template <typename T, typename L, typename H>
inline T clip(T x, L lo, H hi) {
    T y = x > T(lo) ? x : T(lo);
    return y < T(hi) ? y : T(hi);
}

template <typename T>
inline T relu(T x) { return x > T(0) ? x : T(0); }

template <typename T>
inline T sq(T x) { return x * x; }

template <typename T>
inline T wrap_angle(T a) {
    using std::atan2; using std::sin; using std::cos;
    return atan2(sin(a), cos(a));
}

}  // namespace mppi
