// Counter-based random numbers (Philox4x32-10): every (sample, step) draws its own numbers without state,
// so each GPU work-item generates its sampling noise itself.
#pragma once

#include <cmath>
#include <cstdint>

namespace mppi {

inline void philox4x32_10(uint32_t ctr[4], uint32_t key0, uint32_t key1) {
    constexpr uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u, W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
    for (int round = 0; round < 10; ++round) {
        const uint64_t p0 = uint64_t(M0) * ctr[0];
        const uint64_t p1 = uint64_t(M1) * ctr[2];
        const uint32_t hi0 = uint32_t(p0 >> 32), lo0 = uint32_t(p0);
        const uint32_t hi1 = uint32_t(p1 >> 32), lo1 = uint32_t(p1);
        const uint32_t c0 = hi1 ^ ctr[1] ^ key0, c2 = hi0 ^ ctr[3] ^ key1;
        ctr[0] = c0; ctr[1] = lo1; ctr[2] = c2; ctr[3] = lo0;
        key0 += W0; key1 += W1;
    }
}

// Two standard normal numbers for (a, b) with the given 64-bit key (Box-Muller)
inline void normal2(uint32_t a, uint32_t b, uint64_t key, float& z0, float& z1) {
    uint32_t ctr[4] = {a, b, 0u, 0u};
    philox4x32_10(ctr, uint32_t(key), uint32_t(key >> 32));
    const float u1 = float((ctr[0] >> 8) + 1u) * (1.0f / 16777216.0f);  // (0, 1]
    const float u2 = float(ctr[1] >> 8) * (1.0f / 16777216.0f);         // [0, 1)
    const float r = std::sqrt(-2.0f * std::log(u1));
    const float phi = 6.28318530717958647692f * u2;
    z0 = r * std::cos(phi);
    z1 = r * std::sin(phi);
}

}  // namespace mppi
