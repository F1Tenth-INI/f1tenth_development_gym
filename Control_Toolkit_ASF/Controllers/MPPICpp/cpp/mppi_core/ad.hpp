// Reverse-mode automatic differentiation for the templated mppi_core code (car model, costs), used by RPGD.
//
// A Var is a float plus its node on a tape. Every operation on Vars appends one node (at most two parents with
// their partial derivatives); Tape::backward then walks the tape once from the output to the inputs. Constants
// (plain floats converted to Var) have no tape and add no nodes.
//
// Gradient conventions follow JAX, so the gradients match jax.grad of the JAX planner:
//   - comparisons and branches use the values; the gradient flows through the branch taken (like jnp.where)
//   - min / max / clip at a tie: half of the gradient to each side (jnp.minimum, jnp.maximum, jnp.clip)
//   - |x| at 0: slope 1
//   - detach(x): no gradient (jax.lax.stop_gradient)
// The tape is not thread safe: one tape per thread (each RPGD sample uses its own).
#pragma once

#include <cmath>
#include <vector>

namespace mppi {

namespace ad {

struct Node {
    int a, b;    // parent nodes, -1: none
    float da, db;  // d(this) / d(parent)
};

struct Tape {
    std::vector<Node> nodes;
    std::vector<float> adjoint;

    void clear() { nodes.clear(); }
    int push(int a, float da, int b, float db) {
        nodes.push_back({a, b, da, db});
        return int(nodes.size()) - 1;
    }
    // d(output) / d(node) for every node, in adjoint
    void backward(int output) {
        adjoint.assign(nodes.size(), 0.f);
        if (output < 0) return;
        adjoint[output] = 1.f;
        for (int i = output; i >= 0; --i) {
            const float g = adjoint[i];
            if (g == 0.f) continue;
            const Node& n = nodes[i];
            if (n.a >= 0) adjoint[n.a] += g * n.da;
            if (n.b >= 0) adjoint[n.b] += g * n.db;
        }
    }
};

}  // namespace ad

struct Var {
    float v = 0.f;
    int i = -1;               // node on the tape, -1: constant
    ad::Tape* tape = nullptr;

    Var() = default;
    Var(float x) : v(x) {}  // NOLINT: implicit, so float and Var mix in the templated code
    Var(float x, int index, ad::Tape* t) : v(x), i(index), tape(t) {}

    // A new input variable on the tape
    static Var input(float x, ad::Tape& t) { return Var(x, t.push(-1, 0.f, -1, 0.f), &t); }

    Var& operator+=(const Var& o);
    Var& operator-=(const Var& o);
    Var& operator*=(const Var& o);
};

namespace ad {

inline Var unary(const Var& x, float y, float d) {
    if (!x.tape) return Var(y);
    return Var(y, x.tape->push(x.i, d, -1, 0.f), x.tape);
}

inline Var binary(const Var& a, const Var& b, float y, float da, float db) {
    Tape* t = a.tape ? a.tape : b.tape;
    if (!t) return Var(y);
    return Var(y, t->push(a.tape ? a.i : -1, da, b.tape ? b.i : -1, db), t);
}

}  // namespace ad

inline float value(const Var& x) { return x.v; }
inline Var detach(const Var& x) { return Var(x.v); }

inline Var operator+(const Var& a, const Var& b) { return ad::binary(a, b, a.v + b.v, 1.f, 1.f); }
inline Var operator-(const Var& a, const Var& b) { return ad::binary(a, b, a.v - b.v, 1.f, -1.f); }
inline Var operator*(const Var& a, const Var& b) { return ad::binary(a, b, a.v * b.v, b.v, a.v); }
inline Var operator/(const Var& a, const Var& b) {
    const float inv = 1.f / b.v;
    return ad::binary(a, b, a.v / b.v, inv, -a.v * inv * inv);
}
inline Var operator-(const Var& x) { return ad::unary(x, -x.v, -1.f); }

inline Var& Var::operator+=(const Var& o) { return *this = *this + o; }
inline Var& Var::operator-=(const Var& o) { return *this = *this - o; }
inline Var& Var::operator*=(const Var& o) { return *this = *this * o; }

inline bool operator<(const Var& a, const Var& b) { return a.v < b.v; }
inline bool operator>(const Var& a, const Var& b) { return a.v > b.v; }
inline bool operator<=(const Var& a, const Var& b) { return a.v <= b.v; }
inline bool operator>=(const Var& a, const Var& b) { return a.v >= b.v; }
inline bool operator==(const Var& a, const Var& b) { return a.v == b.v; }
inline bool operator!=(const Var& a, const Var& b) { return a.v != b.v; }

inline Var sin(const Var& x) { return ad::unary(x, std::sin(x.v), std::cos(x.v)); }
inline Var cos(const Var& x) { return ad::unary(x, std::cos(x.v), -std::sin(x.v)); }
inline Var exp(const Var& x) {
    const float y = std::exp(x.v);
    return ad::unary(x, y, y);
}
inline Var atan(const Var& x) { return ad::unary(x, std::atan(x.v), 1.f / (1.f + x.v * x.v)); }
inline Var tanh(const Var& x) {
    const float y = std::tanh(x.v);
    return ad::unary(x, y, 1.f - y * y);
}
inline Var sqrt(const Var& x) {
    const float y = std::sqrt(x.v);
    return ad::unary(x, y, 0.5f / y);
}
inline Var fabs(const Var& x) { return ad::unary(x, std::fabs(x.v), x.v >= 0.f ? 1.f : -1.f); }
inline Var atan2(const Var& y, const Var& x) {
    const float r = x.v * x.v + y.v * y.v;
    return ad::binary(y, x, std::atan2(y.v, x.v), x.v / r, -y.v / r);
}

// jnp.maximum / jnp.minimum: the gradient goes to the larger (smaller) argument, half to each at a tie
inline Var max(const Var& a, const Var& b) {
    const float da = a.v > b.v ? 1.f : (a.v < b.v ? 0.f : 0.5f);
    return ad::binary(a, b, a.v >= b.v ? a.v : b.v, da, 1.f - da);
}
inline Var min(const Var& a, const Var& b) {
    const float da = a.v < b.v ? 1.f : (a.v > b.v ? 0.f : 0.5f);
    return ad::binary(a, b, a.v <= b.v ? a.v : b.v, da, 1.f - da);
}

// jnp.clip = minimum(maximum(x, lo), hi). More specialized than the generic clip in math.hpp, so Vars use this one.
template <typename L, typename H>
inline Var clip(Var x, L lo, H hi) {
    return min(max(x, Var(lo)), Var(hi));
}

}  // namespace mppi
