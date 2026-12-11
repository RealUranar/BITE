// Vectorised (SIMD across arguments) Boys function F_m(T), m = 0..mmax, for many T at once.
// Internal header; scalar reference: math/boys.hpp (same table, same accuracy class).
//
// ============================================================================================
// Layout / padding / alignment
// ============================================================================================
//  Input : T[0..n), any finite T >= 0 (small, switch-region and huge values may be mixed freely
//          in one batch). No alignment or padding requirement on T.
//  Output: structure of arrays, F[m*ldf + i] = F_m(T[i]), m = 0..mmax, i < n.
//          * 4-argument form: ldf = boys_simd_padded(n) = n rounded up to a multiple of 8
//            (8 doubles = one 64-byte cache line = 1, 2 or 4 vectors of every supported width),
//            so F must hold (mmax+1) * boys_simd_padded(n) doubles.
//          * 5-argument form: any ldf >= n.
//          Only the entries i < n of each row are written (padding entries are left untouched).
//          F needs no particular alignment; for speed use a 64-byte aligned F and ldf % 8 == 0
//          (then every row starts on a cache line and full vectors are stored aligned).
//  The batch is processed in vectors of simd::width lanes; a final partial vector is padded
//  internally (T = 0) and only its valid lanes are copied out.
//  Constraints: 0 <= mmax <= boys_max_m (40). No heap allocation; thread-safe.
//
// ============================================================================================
// Algorithm (per vector of W lanes; lanes in different branches are handled with masks)
// ============================================================================================
//  * Grid branch, T < T_sw(mmax) (same table and formulation as the scalar boys()):
//    nearest grid point T0 = i/8 of the shared double-double table, 10-term Taylor series
//    F_m(T0 + d) = sum_k F_{m+k}(T0) (-d)^k/k!. The W table rows are read with 16-byte loads
//    (2 columns per lane) + an in-register transpose -- no gather instruction, so NEON (which has
//    none) runs the same code. Measured on AVX2 (Raptor Lake): ~20 % faster than
//    vgatherqpd, and 2-column blocks beat 4x4 transposes.
//      - boys_batch_simd        : mmax >= 6: Taylor only at "anchor" orders m = mmax and every
//                                 8th order below (0, 8, 16, ...), the orders in between by the
//                                 stable downward recursion F_m = (2T F_{m+1} + e^-T) / (2m+1)
//                                 (vector exp; <= 7 steps between anchors, so errors cannot
//                                 accumulate): 2-3x fewer flops than Taylor at every order.
//                                 mmax < 6: identical to the exact variant (fastest there).
//      - boys_batch_simd_exact  : Taylor at every order in the scalar operation sequence --
//                                 bit-for-bit identical to boys() (used by the Hermite batch
//                                 routines, which therefore reproduce md::hermite_r exactly).
//  * Large-T branch, T >= T_sw(mmax): F_0 = sqrt(pi/(4T)), upward recursion
//    F_{m+1} = ((2m+1) F_m - e^-T)/(2T) with a double-double reciprocal (as the scalar code);
//    e^-T from a vectorised exp (Cody-Waite + degree-13 polynomial, ~1 ulp; for T > 700 the stand-in
//    DBL_MIN or 0 as in the scalar code -- only its being non-zero decides exact ties in the recursion).
//  * Lanes are processed 4 vectors at a time (independent dependency chains interleaved);
//    a group whose lanes are all in one branch evaluates only that branch, a mixed group
//    evaluates both and blends per lane.
//  Accuracy (tests/unit/test_boys_simd.cpp, 30-digit reference, T in [0, 1e4] shuffled so that
//  every vector mixes branches, every m <= mmax <= 40): max relative error 1.43e-15 for both
//  variants (= the scalar routine); exact variant bit-identical to boys() in all tested cases.
//  Throughput (W = 4, Raptor Lake, ns per T, scalar boys_batch -> boys_batch_simd):
//    random T in [0,50] (mixed branches): mmax 0: 5.9 -> 2.4 | 4: 13 -> 5.5 | 8: 19 -> 6.9 |
//                                          16: 37 -> 10 | 24: 51 -> 13.6
//    T in [0,30] (grid only):              mmax 0: 3.1x | 4: 3.9x | 8: 5.4x | 16: 6.6x | 24: 6.1x
//    T in [70,1000] (large-T only):        mmax 4..24: 8-10x (no subnormal arithmetic)
//  Mixed vectors evaluate both branches, which costs most at small mmax.
#pragma once

#include <cstddef>

namespace bite::math {

/// Row stride of the 4-argument form: n rounded up to a multiple of 8.
constexpr std::size_t boys_simd_padded(std::size_t n) noexcept { return (n + 7) & ~std::size_t{7}; }

/// Compiled SIMD width (doubles per vector): 4 (AVX2), 2 (SSE2/NEON) or 1 (scalar build).
int boys_simd_width() noexcept;

/// F[m*boys_simd_padded(n) + i] = F_m(T[i]).
void boys_batch_simd(int mmax, const double* T, std::size_t n, double* F) noexcept;
/// F[m*ldf + i] = F_m(T[i]), ldf >= n.
void boys_batch_simd(int mmax, const double* T, std::size_t n, double* F, std::size_t ldf) noexcept;

/// F[(m - mmin)*ldf + i] = F_m(T[i]), mmin <= m <= mmax: the orders mmin..mmax of boys_batch_simd(mmax, ...), bit
/// for bit (same branch switch T_sw(mmax), same Taylor anchors; the orders below mmin are not evaluated on the grid).
void boys_batch_simd_range(int mmin, int mmax, const double* T, std::size_t n, double* F, std::size_t ldf) noexcept;

/// As boys_batch_simd, Taylor series at every order: bit-identical to boys() for T < T_sw(mmax);
/// above, identical except where the vector exp differs from std::exp by an ulp AND that changes
/// a rounding in the upward recursion (not observed in the tests; the effect is <= 1 ulp).
void boys_batch_simd_exact(int mmax, const double* T, std::size_t n, double* F, std::size_t ldf) noexcept;

}  // namespace bite::math
