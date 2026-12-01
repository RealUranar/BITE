// Hermite Coulomb integrals of one primitive pair against many points, scaled and in box layout (internal header;
// used by drivers/point_potential.cpp).
//
//   R[box_index(L,t,u,v)*ldr + i] = scale * R_tuv(alpha, P - r_i),   r_i = (rx[i], ry[i], rz[i]),  i < n
//
// The Boys values of the whole batch are evaluated together, and scale is folded into the seeds.
// omega > 0 attenuates alpha and scale, and omega < 0 uses the direct short-range Boys function.
// Inputs rx, ry, rz must be readable and finite up to hermite_lanes_padded(n); R rows need ldr >= that, and lanes
// up to n rounded up to the SIMD width are written. Thread-safe, no allocation.
#pragma once

#include <cstddef>

#include "md/hermite.hpp"
#include "md/hermite_scaled_batch.hpp"

namespace bite::md {

/// Scratch doubles for hermite_r_point_box(L, n, ...).
constexpr std::size_t hermite_r_point_box_scratch(int L, std::size_t n, double omega) noexcept {
  return hermite_r_batch_scaled_scratch(L, n) + (omega < 0.0 ? 2 * hermite_lanes_padded(n) : 0);
}

/// See header. 0 <= L <= 40, alpha > 0.
void hermite_r_point_box(int L, std::size_t n, double alpha, double scale, double omega, const double* P, const double* rx,
                         const double* ry, const double* rz, double* R, std::size_t ldr, double* scratch) noexcept;

}  // namespace bite::md
