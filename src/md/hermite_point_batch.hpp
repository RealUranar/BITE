// Hermite Coulomb integrals of one primitive pair against many points, scaled and in box layout (internal header;
// used by drivers/point_potential.cpp).
//
//   R[box_index(L,t,u,v)*ldr + i] = scale * R_tuv(alpha, P - r_i),   r_i = (rx[i], ry[i], rz[i]),  i < n
//
// Plain Coulomb operator only (omega = 0). Arithmetic per lane is that of md::hermite_r_batch_scaled with constant
// alpha and scale (Boys values of the whole batch from one math::boys_batch_simd call, scale folded into the seeds,
// recursion unrolled for L <= 8), so the values equal it bit for bit; only the row order (box instead of herm_index)
// and the inputs (points and P instead of P - C) differ. md::hermite_r_batch_common_alpha agrees to the Boys accuracy
// (bit-identical Boys values for L < 6; the scale is applied before instead of after the recursion: a few ulp).
// Inputs rx, ry, rz must be readable and finite up to hermite_lanes_padded(n); R rows need ldr >= that, and lanes
// up to n rounded up to the SIMD width are written. Thread-safe, no allocation.
#pragma once

#include <cstddef>

#include "md/hermite.hpp"
#include "md/hermite_scaled_batch.hpp"

namespace bite::md {

/// Scratch doubles for hermite_r_point_box(L, n, ...).
constexpr std::size_t hermite_r_point_box_scratch(int L, std::size_t n) noexcept {
  return hermite_r_batch_scaled_scratch(L, n);
}

/// See header. 0 <= L <= 40, alpha > 0.
void hermite_r_point_box(int L, std::size_t n, double alpha, double scale, const double* P, const double* rx,
                         const double* ry, const double* rz, double* R, std::size_t ldr, double* scratch) noexcept;

}  // namespace bite::md
