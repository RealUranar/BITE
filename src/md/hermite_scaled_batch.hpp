// Batched, prescaled Hermite Coulomb integrals for the batched 3c / 4c kernels (internal header).
//
//   R[h*ldr + i] = scale[i] * R_h(alpha[i], (PCx[i], PCy[i], PCz[i])),   h = herm_index(t,u,v) < nherm(L)
//
// Plain Coulomb operator only (omega = 0; the range-separated kernels use md::hermite_r_batch).
// Differences to md::hermite_r_batch (same recursion, same notation):
//   * the scale is folded into the seeds (s_n = scale (-2 alpha)^n F_n): no extra pass over R;
//   * the Boys values of the WHOLE batch come from one math::boys_batch_simd call (the fast variant,
//     identical to the exact one for L < 6, within the Boys accuracy above), not one call per block;
//   * inputs must be readable and padded up to r8(n) = n rounded up to a multiple of 8 (padding
//     lanes: alpha > 0 finite, PC finite, scale 0); R rows need ldr >= r8(n). Lanes are processed in
//     blocks of 8 (the last block: as few SIMD vectors as needed), so padding lanes of R up to n rounded
//     up to the SIMD width are written (zeros), the rest of the padding is left untouched.
// Per lane the arithmetic does not depend on the other lanes (results are independent of the batch
// composition). Thread-safe, no allocation.
#pragma once

#include <cstddef>

#include "md/hermite.hpp"

namespace bite::md {

/// n rounded up to a multiple of 8 (lane padding of hermite_r_batch_scaled).
constexpr std::size_t hermite_lanes_padded(std::size_t n) noexcept { return (n + 7) & ~std::size_t{7}; }

/// Scratch doubles for hermite_r_batch_scaled(L, n, ...).
constexpr std::size_t hermite_r_batch_scaled_scratch(int L, std::size_t n) noexcept {
  return static_cast<std::size_t>(L + 2) * hermite_lanes_padded(n) + 2 * 8 * static_cast<std::size_t>(nherm(L));
}

/// See header. 0 <= L <= 40.
void hermite_r_batch_scaled(int L, std::size_t n, const double* alpha, const double* PCx, const double* PCy,
                            const double* PCz, const double* scale, double* R, std::size_t ldr,
                            double* scratch) noexcept;

/// Scratch doubles for hermite_r_batch_scaled_sorted(L, n, ...).
constexpr std::size_t hermite_r_batch_scaled_sorted_scratch(int L, std::size_t n) noexcept {
  return hermite_r_batch_scaled_scratch(L, n) + static_cast<std::size_t>(L + 3) * hermite_lanes_padded(n);
}

/// As hermite_r_batch_scaled (bit-identical R), but when the lanes mix the two Boys branches (T below / above
/// math::boys_switch_T(L)) in many vector groups, the Boys values are computed on the lanes reordered so that the
/// grid-branch lanes come first: boys_batch_simd evaluates both branches for every group that mixes them, which
/// for lanes of one bra pair against many auxiliary centres (J-engine) is nearly every group. Every lane's Boys value
/// is the same in any order (lane-wise arithmetic); the recursion reads them through the inverse permutation.
void hermite_r_batch_scaled_sorted(int L, std::size_t n, const double* alpha, const double* PCx, const double* PCy,
                                   const double* PCz, const double* scale, double* R, std::size_t ldr,
                                   double* scratch) noexcept;

/// Stage m0 of the recursion: R[h*ldr + i] = scale[i] R^{(m0)}_h(alpha[i], PC[i]), h < nherm(L), i.e. the table of
/// hermite_r_batch_scaled_sorted for L built from the seeds s_n = scale (-2 alpha)^(m0+n) F_(m0+n) (the derivatives of
/// (-2 alpha)^m0 F_m0(alpha |PC|^2)); only the Boys orders m0..m0+L are evaluated (math::boys_batch_simd_range: the
/// values of boys_batch_simd(m0 + L)). m0 = 0 is hermite_r_batch_scaled_sorted. Scratch: as for L + m0.
void hermite_r_batch_scaled_sorted_m0(int L, int m0, std::size_t n, const double* alpha, const double* PCx,
                                      const double* PCy, const double* PCz, const double* scale, double* R,
                                      std::size_t ldr, double* scratch) noexcept;

}  // namespace bite::md
