// Batched Hermite Coulomb integrals R_{tuv} (SIMD across the batch). Internal header.
// Scalar reference and notation: md/hermite.hpp (hermite_r, hermite_r_seeds, hermite_r_from_seeds).
//
// ============================================================================================
// Layouts
// ============================================================================================
//  Inputs are structure-of-arrays: PCx[i], PCy[i], PCz[i] (and alpha[i] for the per-pair form),
//  i < n; no alignment or padding requirement.
//  Output R[h*ldr + i] = R_{tuv}(alpha_i, PC_i),  h = herm_index(t,u,v) < nherm(L)  (exactly the
//  scalar indexing), i < n, ldr >= n. Only entries i < n of each row are written. For speed use
//  a 64-byte aligned R and ldr % 8 == 0 (e.g. math::boys_simd_padded(n)).
//  Omega semantics as hermite_r: 0 -> 1/r, > 0 -> erf(omega r)/r, < 0 -> erfc(|omega| r)/r.
//  Constraints: 0 <= L <= 40 (math::boys_max_m), alpha > 0.
//
//  Scratch: caller-provided, hermite_r_batch_scratch_size(L) doubles, no alignment requirement
//  (64-byte alignment recommended), not aliasing any input/output. No heap allocation.
//  Thread-safe (no shared mutable state).
//
// ============================================================================================
// Implementation
// ============================================================================================
//  The batch is processed in blocks of hermite_batch_lanes (8) lanes = 8/W vectors (a final
//  partial block uses as few vectors as needed). Per block: T and the Boys values for all lanes
//  (math::boys_batch_simd_exact), seeds, then the stage recursion of hermite_r_from_seeds with
//  every R^m_{tuv} held as 8 lanes. Within a level N of a stage the recursion is a few
//  contiguous runs (entry k of level N with t >= 1 uses entry k of levels N-1 and N-2), so the
//  inner loops are index-free streams of mul/mul/add over whole vectors.
//  Arithmetic per lane is operation-for-operation that of the scalar code (no contraction, same
//  rounding sequence, Boys values from the bit-compatible exact SIMD variant), so the results
//  equal md::hermite_r bit for bit: measured on 3.8 million values (L <= 24, all three omega
//  kinds, T from 0 to 1e9) 100 % identical, in the W = 4, 2 and 1 builds
//  (tests/unit/test_hermite_batch.cpp). The only possible source of a difference is a 1-ulp
//  disagreement of the vector exp with std::exp changing a rounding in the large-T Boys branch.
//  Throughput (W = 4, per (alpha, PC) pair, scalar hermite_r loop -> batch): L=0 30 -> 7 ns,
//  L=4 150 -> 27 ns, L=8 700 -> 100 ns, L=12 2100 -> 340 ns, L=20 9000 -> 2100 ns.
#pragma once

#include <cstddef>

#include "md/hermite.hpp"

namespace gtoint::md {

/// Lanes per internal block.
inline constexpr int hermite_batch_lanes = 8;

/// Scratch doubles needed by every hermite_r_batch* routine for total angular momentum L
/// (independent of n): two stage buffers and one accumulator of nherm(L) x 8 lanes.
constexpr std::size_t hermite_r_batch_scratch_size(int L) noexcept {
  return 3 * static_cast<std::size_t>(hermite_batch_lanes) * static_cast<std::size_t>(nherm(L));
}

/// Per-pair exponents: R[h*ldr + i] = R_h(alpha[i], (PCx[i], PCy[i], PCz[i])).
void hermite_r_batch(int L, std::size_t n, const double* alpha, const double* PCx, const double* PCy,
                     const double* PCz, double omega, double* R, std::size_t ldr, double* scratch) noexcept;

/// Common exponent (e.g. one primitive pair against many point charges):
/// R[h*ldr + i] = R_h(alpha, (PCx[i], PCy[i], PCz[i])).
void hermite_r_batch_common_alpha(int L, std::size_t n, double alpha, const double* PCx, const double* PCy,
                                  const double* PCz, double omega, double* R, std::size_t ldr,
                                  double* scratch) noexcept;

/// Weighted sum over points (nuclear attraction / external charges):
///   Rsum[h] = sum_{i<n} w[i] R_h(alpha, P - C_i),  C_i = (Cx[i], Cy[i], Cz[i]),
/// h < nherm(L); OVERWRITES Rsum (zeros for n = 0). The individual R tables are never stored:
/// the weights are applied in the last recursion stage.
void hermite_r_batch_sum(int L, double alpha, const double* P, std::size_t n, const double* Cx, const double* Cy,
                         const double* Cz, const double* w, double omega, double* Rsum, double* scratch) noexcept;

}  // namespace gtoint::md
